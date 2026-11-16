"""Run MDFEND and M3FEND reference jobs in a separate local training tree."""

import argparse
import concurrent.futures
import ctypes
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psutil
import yaml
from common.io import ROOT, read_json, sha
from common.registry import DIRECTORIES

REPORT = ROOT / "reports/reference_full_20261112"
RUNTIME = Path.home() / "AppData/Local/FNDReference/20261112"
MODELS = ("MDFEND", "M3FEND")
SEEDS = (2021, 2022, 2023)
LOCK = threading.RLock()
GIB = 2**30


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def emit(message):
    with LOCK:
        line = f"[{now()}] {message}"
        print(line, flush=True)
        with (REPORT / "console.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def prepare():
    REPORT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "campaign.json"
    if path.exists():
        assert sha(path) == (REPORT / "campaign.sha256").read_text().strip()
        manifest = read_json(path)
        assert manifest["runtime"] == str(RUNTIME)
        return manifest
    code = sorted([*ROOT.glob("common/*.py"),
                   *(p for d in DIRECTORIES.values() for p in (ROOT / d).glob("*.py"))])
    from hashlib import sha256
    code_hash = sha256("".join(sha(p) for p in code).encode()).hexdigest()
    inputs = set(code) | {ROOT / rel for rel in (
        "scripts/evaluate_run.py", "configs/hardware/local_rtx5060ti_16gb.yaml",
        "reports/HARDWARE_CHECK.json", "pretrained/encoders.lock.json",
        "data/processed/en3/auxiliary_sidecar.jsonl",
    )}
    for entry in read_json(ROOT / "pretrained/encoders.lock.json").values():
        for name, expected in entry["assets"].items():
            asset = ROOT / entry["path"] / name
            assert sha(asset) == expected, asset
            inputs.add(asset)
    jobs = []
    for model in MODELS:
        config = ROOT / model / "configs/formal.yaml"
        inputs.add(config)
        cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        dataset = cfg["dataset"]
        assert cfg["protocol"] == "upstream_seen_domain" and cfg["target_domain"] == "seen"
        assert cfg["run_stage"] == "formal" and cfg["steps"] is None
        assert cfg["max_train_samples"] is None and cfg["max_val_samples"] is None
        split = ROOT / "data/splits" / dataset / cfg["protocol"] / "seen"
        inputs.update(p for p in split.iterdir() if p.is_file())
        counts = {s: len((split / f"{s}.ids").read_text().splitlines())
                  for s in ("source_train", "source_val", "target_test")}
        for seed in SEEDS:
            jobs.append(dict(model=model, dataset=dataset, seed=seed, counts=counts,
                             id=f"{model}_{seed}", config=config.relative_to(ROOT).as_posix()))
    manifest = dict(created_utc=now(), runtime=str(RUNTIME), code_hash=code_hash,
                    files={p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(inputs)},
                    jobs=jobs, protocol="upstream_seen_domain",
                    notes="Separate known-domain reference. Official splits; M3FEND uses real auxiliary inputs. No paper-result reproduction claim.")
    save(path, manifest)
    (REPORT / "campaign.sha256").write_text(sha(path), encoding="ascii")
    return manifest


def stage(manifest):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(RUNTIME).free >= 38 * GIB, "Insufficient C: headroom for 12 GiB cache, checkpoints and 25 GiB floor"
    for rel, expected in manifest["files"].items():
        dst = RUNTIME / rel
        if not dst.exists():
            src = ROOT / rel
            assert sha(src) == expected, src
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".staging")
            shutil.copyfile(src, tmp)
            assert sha(tmp) == expected, tmp
            tmp.replace(dst)
        assert sha(dst) == expected, dst
    check = subprocess.check_output(
        [sys.executable, "-c", "from common.training import code_hash; print(code_hash())"],
        cwd=RUNTIME, text=True,
    ).strip()
    assert check == manifest["code_hash"], "Staged training source identity mismatch"


def result_path(job):
    return REPORT / "results" / f"{job['id']}.json"


def publish(manifest, state):
    with LOCK:
        results = []
        for job in manifest["jobs"]:
            path = result_path(job)
            result = read_json(path) if path.exists() else {"status": "pending"}
            results.append({**job, **result})
        counts = {s: sum(r["status"] == s for r in results)
                  for s in ("completed", "failed", "running", "pending")}
        save(REPORT / "progress.json", dict(state=state, updated_utc=now(),
                                           total=len(results), **counts, jobs=results))
        lines = ["# MDFEND / M3FEND reference experiment", "",
                 f"State: {state}. Completed {counts['completed']}/6; failed {counts['failed']}.", "",
                 "Official seen-domain splits, full datasets, seeds 2021/2022/2023. "
                 "Models use known domain IDs; M3FEND additionally uses the original 222-dimensional features. "
                 "Do not compare these results directly with the leave-one-domain-out leaderboard.", "",
                 "| Model | Dataset | Seed | Status | Test Macro-F1 (%) |",
                 "|---|---|---:|---|---:|"]
        for r in results:
            score = f"{r['test_macro_f1'] * 100:.2f}" if "test_macro_f1" in r else "—"
            lines.append(f"| {r['model']} | {r['dataset']} | {r['seed']} | {r['status']} | {score} |")
        for model in MODELS:
            values = [100 * r["test_macro_f1"] for r in results
                      if r["model"] == model and r["status"] == "completed"]
            if len(values) == len(SEEDS):
                lines.append(f"\n{model}: Macro-F1 {statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}% (3 seeds).")
        lines += ["", f"Runtime and checkpoints: `{RUNTIME}`.",
                  "Restart `START_REFERENCE_FULL.cmd` to skip completed jobs and resume saved work.",
                  "The original cache tolerance and checkpoint reload checks are retained.",
                  "These are local reference runs, without a paper-result reproduction claim."]
        (REPORT / "EXPERIMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return counts


def invoke(job, step, attempt, argv):
    path = REPORT / "logs" / f"{job['id']}.{step}.{attempt}.log"
    path.parent.mkdir(exist_ok=True)
    emit(f"{job['id']} {step}: {subprocess.list2cmdline(argv)}")
    with path.open("w", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(argv, cwd=RUNTIME, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                log.write(line)
                emit(f"[{job['id']}] {line.rstrip()}")
            rc = proc.wait()
    if rc:
        raise RuntimeError(f"{step} exited {rc}: {path}")


def latest_run(job):
    base = (RUNTIME / job["model"] / "outputs" / job["dataset"] /
            "upstream_seen_domain/seen/upstream_compat_v1/formal" / str(job["seed"]))
    return max((p.parent for p in base.glob("*/run_manifest.json")), default=None)


def execute_job(manifest, job):
    path = result_path(job)
    prior = read_json(path) if path.exists() else {}
    if prior.get("status") == "completed":
        return
    attempt = prior.get("attempt", 0) + 1
    status = dict(status="running", attempt=attempt, started_utc=now())
    save(path, status)
    publish(manifest, "running")
    try:
        assert shutil.disk_usage(RUNTIME).free > 26 * GIB
        rd = latest_run(job)
        eval_script = str(RUNTIME / "scripts/evaluate_run.py")
        if not (rd and (rd / "resource_usage.json").is_file()):
            cmd = [sys.executable, "-u", str(RUNTIME / job["model"] / "train.py"),
                   "--config", str(RUNTIME / job["config"]), "--seed", str(job["seed"]),
                   "--device", "cuda:0"]
            if rd and all((rd / n).is_file() for n in
                          ("last.pt", "best.pt", "metrics.json", "predictions_source_val.jsonl")):
                cmd += ["--resume", str(rd / "last.pt")]
            invoke(job, "train", attempt, cmd)
            rd = latest_run(job)
        assert rd and (rd / "resource_usage.json").is_file()
        status["run_dir"] = str(rd)
        assert read_json(rd / "run_manifest.json")["identity"]["code_hash"] == manifest["code_hash"]
        if not (rd / "reload_check.json").is_file():
            invoke(job, "reload", attempt, [sys.executable, "-u", eval_script, "--run-dir",
                                           str(rd), "--split", "source_val", "--reload-check"])
        assert read_json(rd / "reload_check.json")["passed"]
        if not (rd / "cache_online_check_source_val.json").is_file():
            shutil.copyfile(rd / "cache_online_check.json", rd / "cache_online_check_source_val.json")
        save(rd / "protocol_frozen.json", dict(source_selection_completed=True,
             queue_hash=sha(REPORT / "campaign.json"), code_hash=manifest["code_hash"],
             source_metrics_sha256=sha(rd / "metrics.json"), frozen_utc=now()))
        if not all((rd / n).is_file() for n in ("metrics_target_test.json", "predictions_target_test.jsonl")):
            invoke(job, "test", attempt, [sys.executable, "-u", eval_script,
                                         "--run-dir", str(rd), "--split", "target_test"])
        metrics = read_json(rd / "metrics_target_test.json")
        assert metrics["n"] == job["counts"]["target_test"]
        ids_path = RUNTIME / "data/splits" / job["dataset"] / "upstream_seen_domain/seen/target_test.ids"
        ids = ids_path.read_text().splitlines()
        pred_ids = [json.loads(l)["sample_id"] for l in
                    (rd / "predictions_target_test.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(pred_ids) == len(ids) and set(pred_ids) == set(ids)
        shutil.copyfile(rd / "cache_online_check.json", rd / "cache_online_check_target_test.json")
        status.update(status="completed", test_macro_f1=metrics["macro_f1"],
                      target_metrics=metrics, finished_utc=now())
    except Exception:
        rd = latest_run(job)
        status.update(status="failed", run_dir=str(rd) if rd else None,
                      error=traceback.format_exc(), finished_utc=now())
        emit(f"{job['id']} FAILED\n{status['error']}")
    save(path, status)
    publish(manifest, "running")


def execute(manifest):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    ctypes.set_last_error(0)
    mutex = kernel.CreateMutexW(None, False, "Local\\FNDReferenceCampaign20261112")
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        kernel.CloseHandle(mutex)
        raise RuntimeError("Reference campaign already running.")
    kernel.SetThreadExecutionState(0x80000001)
    try:
        emit(f"Preparing the offline reference runtime at {RUNTIME}")
        publish(manifest, "staging")
        stage(manifest)
        assert psutil.virtual_memory().available >= 10 * GIB, "Need 10 GiB available to start two model workers"
        emit("Starting two model workers on cuda:0; each model runs its three seeds in order.")
        def run_model(model):
            for job in manifest["jobs"]:
                if job["model"] == model:
                    execute_job(manifest, job)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run_model, MODELS))
        counts = publish(manifest, "finalizing")
        state = "completed_with_failures" if counts["failed"] else "completed"
        publish(manifest, state)
        emit(f"{state}: {counts['completed']}/6; {counts['failed']} failed.")
    except Exception:
        publish(manifest, "blocked")
        emit(traceback.format_exc())
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        kernel.CloseHandle(mutex)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = prepare()
    if args.execute:
        execute(manifest)
    else:
        print(f"Sealed {len(manifest['jobs'])} reference jobs: {REPORT / 'campaign.json'}")
