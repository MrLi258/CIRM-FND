"""Reconcile runtime records on the completed training terminal and seal local postprocessing inputs."""
import argparse
import hashlib
import subprocess
import time
from pathlib import Path

import psutil

from cirm_attempts.assets import now, read_json, sha
from issue6.recovery_identity import PLAN_SHA256, recovery_runtime, verified_sources
from issue6.resources import Storage, ownership
from issue6.status_io import write_json
from .guard import LOCK, OUT, REPORT, ROOTS, TRAIN_PLAN

CONTRACT_REF = "4ece8b6068bd1d6127cfbae1edca2c8b34f8fba4"
INTAKE = REPORT / "training_acceptance.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOTS.code)


def match_process(row):
    try:
        p = psutil.Process(row["pid"])
        return abs(p.create_time() - row["created_unix"]) < .01 and p.cmdline() == row["cmdline"]
    except psutil.NoSuchProcess:
        return False


def verify_training():
    start = time.time()
    plan = read_json(TRAIN_PLAN)
    marker = ROOTS.run / "TRAINING_COMPLETE"
    done = read_json(marker)
    ledger = read_json(ROOTS.run / "gpu_ledger.json")
    require(sha(TRAIN_PLAN) == done["plan_sha256"] == PLAN_SHA256, "Training plan hash drift")
    require(done == read_json(ROOTS.run / "queue_state.json") and done["status"] == "TRAINING_COMPLETE"
            and done["active_run"] is None, "Training state mismatch")
    require(not any((ROOTS.run / f).exists() for f in ("FAILED", "BUDGET_STOPPED", "PARTIAL")), "Conflicting training markers")
    require(not ledger["active"] and abs(ledger["preflight_seconds"] + sum(x["seconds"] for x in ledger["phases"])
            - done["charged_gpu_seconds"]) < .001 and done["charged_gpu_seconds"] == ledger["charged_seconds"],
            "Unreconciled training time")
    require(ledger["charged_seconds"] < 44*3600 and
            all(not match_process(done[k]) for k in ("owner", "worker", "worker_launcher")), "Training owner still active or budget exceeded")
    require(done["completed"] == [j["id"] for j in plan["jobs"] if j["action"] == "train"], "Incomplete training sequence")
    verified_sources(ROOTS, plan, recovery_runtime(ROOTS, plan))
    reuse = read_json(ROOTS.reports / "reuse_identity.json")["rows"][0]
    files = [TRAIN_PLAN, ROOTS.reports/"task_contract.md", ROOTS.reports/"probe_protocol.json",
             ROOTS.reports/"reuse_identity.json", ROOTS.reports/"kernel_calibration.json",
             ROOTS.reports/"launch_lock.json", ROOTS.reports/"recovery_r1/runtime_lock.json",
             ROOTS.run/"gpu_ledger.json", marker, ROOTS.run/"queue_state.json"]
    require(git("show", f"{CONTRACT_REF}:reports/issue-6/task_contract.md") ==
            (ROOTS.reports/"task_contract.md").read_bytes(), "Frozen contract bytes drift")
    rows = []
    for job in plan["jobs"]:
        rid = job["id"]
        cfg = ROOTS.code / job["config_path"]
        require(sha(cfg) == job["config_sha256"], "Config drift")
        if job["action"] == "train":
            path = ROOTS.reports / rid / "run_manifest.json"
            m = read_json(path)
            require(m["run_id"] == rid and m["status"] == m["attempts"][-1]["status"] == "completed"
                    and len(m["attempts"]) <= 2 and m["reload_max_abs_delta"] <= .005
                    and m["identity"]["configuration"] == job["cfg"], f"Invalid final manifest for {rid}")
            files.extend([path, path.with_name("predictions_source_val.jsonl"), path.with_name("metrics_source_val.json")])
            best, attempts = m["best"], [a["status"] for a in m["attempts"]]
        else:
            require(reuse["new_comparison_row"] == rid and reuse["matched"], "Invalid reused best")
            path = ROOTS.code / "reports/issue-3" / reuse["reused_from"] / "run_manifest.json"
            require(sha(path) == reuse["readback_files"]["run_manifest.json"], "Old manifest hash drift")
            m = read_json(path)
            best, attempts = m["best"], []
            require(best["sha256"] == reuse["best_sha256"], "Old best hash drift")
            files.append(path)
        require(sha(best["path"]) == best["sha256"], f"Best weight hash mismatch for {rid}")
        rows.append(dict(run_id=rid, action=job["action"], batch=job["cfg"]["batch_size"],
                         selected_step=m["selected_step"], selected_epoch=m.get("selected_epoch"),
                         last_step=m.get("last_step", m.get("optimizer_steps")),
                         source_domain_macro_f1=read_json(path.with_name("metrics_source_val.json"))["domain_macro_f1"],
                         best=best, attempts=attempts))
    storage = Storage(ROOTS, {}).check(future=2**30)
    report = dict(task_revision=1, contract_ref=CONTRACT_REF, verified_at=now(), terminal_ended=done["ended_at"],
                  queue=done["owner"], last_worker=done["worker"], training_identities_alive=False,
                  queue_lock_available=True, training_gpu_seconds=ledger["charged_seconds"],
                  rows=rows, storage=storage, files={p.relative_to(ROOTS.code).as_posix():sha(p) for p in files},
                  intake_cpu_seconds=time.time()-start)
    write_json(INTAKE, report)
    print("Accepted", len(rows), "best checkpoint identities", flush=True)


def paths():
    return sorted([*ROOTS.code.glob("issue6_post/*.py"), ROOTS.code/"START_ISSUE6_POST.cmd",
                   ROOTS.code/"tools/start_post_console.ps1", ROOTS.code/"tools/post_start_receipt.py"])


def seal():
    require(INTAKE.is_file(), "Missing training acceptance")
    require(not LOCK.exists(), "Postprocessing already sealed")
    rev = git("rev-parse","HEAD").decode().strip()
    sources = {}
    for path in paths():
        key = path.relative_to(ROOTS.code).as_posix()
        h = sha(path)
        require(hashlib.sha256(git("show", f"{rev}:{key}")).hexdigest() == h, f"Uncommitted postprocessing source: {key}")
        sources[key] = h
    write_json(LOCK, dict(attempt_id="issue-6", task_revision=1, created_at=now(), contract_ref=CONTRACT_REF,
                         execution_code_ref=rev, sources=sources, training_acceptance_sha256=sha(INTAKE),
                         plan_sha256=PLAN_SHA256, gpu_post_limit_seconds=14400, cpu_limit_seconds=28800,
                         additional_prelaunch_cpu_charge=60,
                         prelaunch_cpu_note="Conservative one-minute charge for source-only score/history cross-checks and validation before dispatch, in addition to the measured intake.",
                         probe_fit_limit_seconds=25200, probe_slots=480, rows=[r["run_id"] for r in read_json(INTAKE)["rows"]],
                         order=["source x8", "480 CPU probes and source diagnostics", "freeze target lock",
                                "target x7 + historical English R1 reuse", "analysis and local archive"]))


def verify_seal():
    seal = read_json(LOCK)
    require(git("show","HEAD:"+LOCK.relative_to(ROOTS.code).as_posix()) == LOCK.read_bytes(),
            "Published local postprocessing lock differs from the committed lock")
    require(sha(INTAKE) == seal["training_acceptance_sha256"] and sha(TRAIN_PLAN) == seal["plan_sha256"] == PLAN_SHA256,
            "Sealed training acceptance changed")
    for group in (seal["sources"], read_json(INTAKE)["files"]):
        for key, expected in group.items():
            require(sha(ROOTS.code / key) == expected, f"Sealed file drift: {key}")
    require({p.relative_to(ROOTS.code).as_posix() for p in paths()} == set(seal["sources"]), "Execution inventory changed")
    plan = read_json(TRAIN_PLAN)
    verified_sources(ROOTS, plan, recovery_runtime(ROOTS, plan))
    return seal


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("training", "seal", "check"))
    with ownership(ROOTS):
        {"training":verify_training, "seal":seal, "check":verify_seal}[p.parse_args().action]()
