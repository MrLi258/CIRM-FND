"""One CPU-only reconciliation of the sealed Issue 6 archive writer failure."""
import argparse
import hashlib
import os
import re
import shutil
import time
from unittest.mock import patch

import psutil

from cirm_attempts.assets import now, read_json, sha
from issue6.resources import BudgetStop, Storage, ownership, process_identity
from issue6.status_io import write_json
from issue6_post import archive, queue
from issue6_post.archive_verify import require
from issue6_post.guard import LOCK, OUT, REPORT, ROOTS, TRAIN_PLAN
from issue6_post.verify import git, match_process, verify_seal

REC = REPORT / "archive_recovery"
SEAL = REC / "recovery_lock.json"
SOURCE = "issue6_closeout/repair.py"
OLD_STATE = "2f2ac66ed925f327ee61342526747107be91875f5f18c6c7227ffbd7c9b02a11"
OLD_LEDGER = "16df31816dcfbeb36e781ff2bfc221a7bedbfef65e161ecc48d04d063c8906ca"
OLD_TRACE = "74e3380ff9e20728909bf60d21fbf38df205f0e0e7e6e570d6be7e02960322bf"
ORIGINAL_LOCK = "3f6496b0ab892e5375f4b3701108594b282e5da1084978df4c12a51469d6c755"
TARGET_LOCK = "4c2f56d7daa8d2c5e10aada47928a521c522f7e86c9eba3b4fcf4ae988ef05f3"
PROBE_SUMMARY_SHA = "3225928bc520a4cf426c51d23c445e0da98c19e5a04375ca6f8141ca52fc6520"
FILE = ROOTS.code / SOURCE
STAGE = "archive_recovery"


def source_check(ref):
    require(re.fullmatch(r"[a-f0-9]{40}", ref), "A full supplemental code commit is required")
    committed = git("show", ref+":"+SOURCE)
    require(committed == FILE.read_bytes(), "Supplemental source differs from its commit")
    return hashlib.sha256(committed).hexdigest()


def evidence_hashes():
    paths = {LOCK: ORIGINAL_LOCK, ROOTS.reports/"target_evaluation_lock.json": TARGET_LOCK,
             REPORT/"probes/summary.json": PROBE_SUMMARY_SHA, OUT/"archive.log": OLD_TRACE, OUT/"FAILED": OLD_STATE}
    for path,expect in paths.items():
        require(sha(path) == expect, f"Historical evidence drift: {path}")
    target = read_json(ROOTS.reports/"target_evaluation_lock.json")
    summary = read_json(REPORT/"probes/summary.json")
    results = REPORT/"probes/results.jsonl"
    require(summary["accounted_slot_count"] == 480 and sha(results) == summary["results_sha256"] and
            target["source_diagnostics_sha256"] == PROBE_SUMMARY_SHA, "Frozen diagnostic evidence mismatch")
    paths[results] = summary["results_sha256"]
    for row in target["rows"]:
        rd = ROOTS.reports / row["run_id"]
        result = rd/"target_result.json"
        m = read_json(result)
        require(m["target_lock_sha256"] == TARGET_LOCK and m["best_sha256"] == row["best_sha256"] and
                m["threshold"] == row["threshold"] == .5 and m["prediction_source"] == row["prediction_source"],
                "Existing target identity mismatch")
        paths[result] = sha(result)
        for path,expect in ((rd/"source_extraction.json",row["source_extraction_sha256"]),
                            (rd/"predictions_target_test.jsonl",m["predictions_sha256"])):
            require(sha(path)==expect, f"Sealed evaluation evidence changed: {path}")
            paths[path] = expect
    require(target["training_plan_sha256"] == sha(TRAIN_PLAN), "Training plan drift")
    return {p.relative_to(ROOTS.code).as_posix():v for p,v in paths.items()}


def charges(ledger):
    history = ledger["phases"]
    cpu_phases = sum(r["seconds"] for r in history if r["kind"] == "cpu")
    overlap = sum(r.get("cpu_overlap_seconds",0.) for r in history if r["kind"] == "gpu")
    gpu = sum(r["seconds"] for r in history if r["kind"] == "gpu")
    cpu = ledger["intake_cpu_seconds"] + cpu_phases + overlap
    fit = read_json(REPORT/"probes/summary.json")["accounting"]["fit_seconds"]
    return dict(training_gpu_seconds=ledger["training_gpu_seconds"],post_gpu_seconds=gpu,
                all_gpu_seconds=gpu+ledger["training_gpu_seconds"],closed_cpu_seconds=cpu,fit_seconds=fit,
                cpu_overlap_in_gpu_phases=overlap,closed_nonfit_cpu_seconds=cpu-fit)


def enforce(usage, active=0.):
    if (usage["training_gpu_seconds"]>44*3600 or usage["post_gpu_seconds"]>4*3600 or usage["all_gpu_seconds"]>48*3600
            or usage["fit_seconds"]>7*3600 or usage["closed_cpu_seconds"]+active>8*3600
            or usage["closed_nonfit_cpu_seconds"]+active>3600):
        raise BudgetStop("Aggregate Issue 6 allowance exceeded")


def original(ledger,state,seal):
    require(state==read_json(OUT/"FAILED") and state["seal_sha256"]==ORIGINAL_LOCK and
            state["status"]=="FAILED" and state["stage"]=="archive" and ledger["active"] is None and
            not any(match_process(state[k]) for k in ("worker","owner")), "Original failure/ownership mismatch")
    rows = ledger["phases"]
    expected = list(queue.schedule(seal["rows"]))
    require(len(rows)==len(expected)==19, "Unexpected old phase count")
    for r,(kind,stage,rid,_) in zip(rows,expected,strict=True):
        require((r["kind"],r["stage"],r["run_id"])==(kind,stage,rid) and
                r["status"]==("failed" if stage=="archive" else "completed"), "Unexpected original phase")
    require(state["completed"]==[dict(stage=r["stage"],run_id=r["run_id"]) for r in rows[:-1]]
            and "archive worker exited 1" in state["error"] and
            (OUT/"archive.log").read_text(encoding="utf-8-sig").rstrip().endswith("KeyError: 'CIRM_ISSUE6_PLAN_SHA256'"),
            "Unexpected archive traceback")
    enforce(charges(ledger))


def recovery_budget(_summary):
    ledger = read_json(queue.LEDGER)
    active = ledger["active"]
    old = read_json(REC/"original_phase_ledger.json")
    require(ledger["phases"][:19] == old["phases"] and ledger["phases"][19]["stage"]=="archive_recovery_intake"
            and len(ledger["phases"])==20 and active["stage"]==STAGE, "Recovery phase history mismatch")
    elapsed = time.time()-active["start"]
    usage = charges(ledger)
    enforce(usage,elapsed)
    return dict(**usage, archive_active_seconds_at_snapshot=elapsed,
                original_failed_archive_seconds=old["phases"][-1]["seconds"],
                repair_source_ref=read_json(SEAL)["source_commit"],
                closed_ledger_after_return="reports/issue-6/postprocess/phase_ledger.json",
                final_queue_state="reports/issue-6/postprocess/terminal_state.json",
                training_storage=read_json(ROOTS.run/"storage.json"),
                post_storage_snapshots=[r["storage_at_start"] for r in (*ledger["phases"],active)])


def worker():
    active = read_json(queue.LEDGER)["active"]
    require(active["stage"]==STAGE and active["kind"]=="cpu" and
            os.environ.get("CUDA_VISIBLE_DEVICES")=="", "Expected isolated CPU archive job")
    sealed = read_json(SEAL)
    require(source_check(sealed["source_commit"]) == sealed["source_sha256"] and
            evidence_hashes() == sealed["evidence_sha256"], "Repair or existing science artifacts changed")
    original_seal = verify_seal()
    digest = sha(TRAIN_PLAN)
    require(digest==sealed["plan_sha256"]==original_seal["plan_sha256"], "Training plan mismatch")
    os.environ["CIRM_ISSUE6_PLAN_SHA256"] = digest
    with patch.object(archive,"budget",recovery_budget):
        archive.archive()


def close_file(src, dest, expected):
    if dest.exists():
        require(sha(dest)==expected, f"Historical backup differs: {dest}")
    else:
        shutil.copyfile(src,dest)
    require(sha(dest)==expected, "Original failure snapshot lost integrity")


def check_outputs():
    files = {name:sha(archive.FINAL/name) for name in ("results.json","report.md","evidence.json")}
    data = read_json(archive.FINAL/"results.json")
    evidence = read_json(archive.FINAL/"evidence.json")
    require(data["target_lock_sha256"]==TARGET_LOCK and data["default_promotion"]=="not_in_scope" and
            sum(len(f["rows"]) for f in data["folds"].values())==8 and
            sum(data["slot_statuses"].values())==480 and all(len(f["comparisons"])==6 for f in data["folds"].values()) and
            all(evidence["files_sha256"][archive.brief(archive.FINAL/name)]==files[name] for name in
                ("results.json","report.md")), "Final archive readback failed")
    return files


def control(stage,start,storage):
    return dict(kind="cpu",stage=stage,run_id=None,status="completed",start=start,
                ended_at=now(),seconds=max(0.,time.time()-start),storage_at_start=storage)


def run(ref):
    start = psutil.Process().create_time()
    with ownership(ROOTS):
        digest = source_check(ref)
        if (OUT/"POSTPROCESS_COMPLETE").exists():
            require(read_json(SEAL)["source_commit"]==ref and check_outputs()==read_json(queue.STATE)["final_files_sha256"],
                    "Existing completion cannot be verified")
            print("Verified existing completed archive",flush=True)
            return
        seal = verify_seal()
        state, ledger = read_json(queue.STATE),read_json(queue.LEDGER)
        require(sha(queue.STATE)==sha(REPORT/"terminal_state.json")==OLD_STATE and
                sha(queue.LEDGER)==sha(REPORT/"phase_ledger.json")==OLD_LEDGER and not SEAL.exists(),
                "One-time recovery requires the locked original failure")
        original(ledger,state,seal)
        files = evidence_hashes()
        storage = Storage(ROOTS,{})
        space = storage.check(extra=64*2**20)
        REC.mkdir(parents=True,exist_ok=True)
        close_file(queue.STATE,REC/"original_terminal_state.json",OLD_STATE)
        close_file(queue.LEDGER,REC/"original_phase_ledger.json",OLD_LEDGER)
        close_file(OUT/"archive.log",REC/"original_traceback.log",OLD_TRACE)
        write_json(SEAL,dict(task_revision=1,created_at=now(),source_commit=ref,source_path=SOURCE,
                source_sha256=digest,frozen_postprocessing_ref=seal["execution_code_ref"],plan_sha256=seal["plan_sha256"],
                original_state_sha256=OLD_STATE,original_ledger_sha256=OLD_LEDGER,evidence_sha256=files,
                allowed_stage=STAGE,device="cpu",further_fits=0,further_inference=0,
                changes=["Supply checksum-verified plan digest to archived job_identity",
                         "Account original failed archive, control work and recovery inside existing CPU limits"]))
        old_error = state.pop("error")
        state.update(status="running",owner=process_identity(),stage=STAGE,recovery_started_at=now(),
                     original_end=state.pop("ended_at"),original_error=old_error,recovery_source_ref=ref,
                     original_failure_marker=str(OUT/"FAILED"),recovery_seal_sha256=sha(SEAL))
        intake = control("archive_recovery_intake", start,space)
        intake.update(prelaunch_diagnosis_charge_seconds=30.,
                      prelaunch_diagnosis_scope="Read-only terminal, failure, phase and provenance checks during reintake")
        intake["seconds"] += intake["prelaunch_diagnosis_charge_seconds"]
        ledger["phases"].append(intake)
        write_json(queue.LEDGER,ledger)
        write_json(queue.STATE,state)
        try:
            queue.run_one("cpu",STAGE,None,["issue6_closeout.repair","worker"],ledger,state,storage)
            t = time.time()
            state["final_files_sha256"] = check_outputs()
            state["storage"] = storage.check(extra=0)
            # Capture verification/I/O from worker exit onward plus terminal publication reserve.
            t = min(t,ledger["phases"][-1]["start"]+ledger["phases"][-1]["seconds"])
            row = control("archive_recovery_finalize",t,state["storage"])
            row["publication_reserve_seconds"] = 3.
            row["seconds"] += row["publication_reserve_seconds"]
            ledger["phases"].append(row)
            enforce(charges(ledger))
            state["status"] = "POSTPROCESS_COMPLETE"
        except Exception as error:
            state["status"] = "BUDGET_STOPPED" if isinstance(error,BudgetStop) else "FAILED"
            state["error"] = repr(error)
        state.update(active_run=None,ended_at=now(),usage=charges(ledger))
        write_json(queue.LEDGER,ledger)
        write_json(REPORT/"phase_ledger.json",ledger)
        write_json(queue.STATE,state)
        write_json(REPORT/"terminal_state.json",state)
        marker = state["status"] if state["status"]=="POSTPROCESS_COMPLETE" else "ARCHIVE_RECOVERY_"+state["status"]
        write_json(OUT/marker,state)
        require(sha(OUT/"FAILED")==OLD_STATE and read_json(OUT/marker)==read_json(REPORT/"terminal_state.json") and
                read_json(REPORT/"phase_ledger.json")==ledger, "Terminal publication mismatch")
        if state["status"]!="POSTPROCESS_COMPLETE":
            raise RuntimeError(state["error"])
        print("POSTPROCESS_COMPLETE",state["usage"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("run","worker"))
    parser.add_argument("--source-ref")
    args=parser.parse_args()
    if args.action=="run":
        if not args.source_ref:
            parser.error("run needs --source-ref")
        run(args.source_ref)
    else:
        worker()
