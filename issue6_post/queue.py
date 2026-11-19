"""Finite offline source diagnostics, fixed target evaluation and local archive."""
import argparse
import os
import runpy
import secrets
import subprocess
import sys
import time
import traceback

import psutil

from cirm_attempts.assets import now, read_json, sha
from issue6.console import console_evidence
from issue6.resources import BudgetStop, Storage, ownership, process_identity
from issue6.status_io import write_json
from .guard import GIB, LOCK, OUT, REPORT, ROOTS
from .verify import INTAKE, verify_seal
from .winjob import WorkerJob

TITLE = "CIRM-FND Issue 6 - diagnostics and evaluation"
STATE = OUT / "state.json"
LEDGER = OUT / "ledger.json"
LOG = OUT / "queue.log"


def message(line):
    msg = f"{now()} {line}"
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(msg+"\n")


def worker(claim):
    entry = read_json(LEDGER)["active"]
    if entry["claim"] != claim:
        raise RuntimeError("Wrong worker claim")
    write_json(OUT / "worker.json", dict(**process_identity(), claim=claim, created_at=now()))
    # The redirector may already have forked the real venv Python. The parent puts
    # this exact interpreter in its kill-on-close job before releasing it to compute.
    if sys.stdin.readline().strip() != claim:
        raise RuntimeError("Worker containment handshake failed")
    verify_seal()
    mod, *args = entry["entrypoint"]
    sys.argv = [mod, *args]
    runpy.run_module(mod, run_name="__main__", alter_sys=True)


def schedule(ids):
    for rid in ids:
        yield "gpu","source",rid,["issue6_post.evaluate", "source", "--run-id", rid]
    yield "cpu","probes",None,["issue6_post.probes"]
    yield "cpu","lock",None,["issue6_post.evaluate","lock"]
    for rid in ids:
        kind = "cpu" if rid == "issue-6_en3_covid_R1_s2021_r01" else "gpu"
        yield kind,"target",rid,["issue6_post.evaluate", "target", "--run-id", rid]
    yield "cpu","archive",None,["issue6_post.archive"]


def run_one(kind,stage,rid,entry,ledger,state,storage):
    reserved = 900 if kind == "gpu" else 300
    cpu_used = ledger["intake_cpu_seconds"] + sum(
        r["seconds"] if r["kind"]=="cpu" else r.get("cpu_overlap_seconds",0.) for r in ledger["phases"])
    previous = ledger["training_gpu_seconds"]
    charged = sum(r["seconds"] for r in ledger["phases"] if r["kind"] == kind)
    remain = min(14400-charged, 48*3600-previous-charged) if kind == "gpu" else 28800-cpu_used
    fit = 0.
    if any(r["stage"]=="probes" for r in ledger["phases"]):
        fit = float(read_json(REPORT/"probes/summary.json")["accounting"]["fit_seconds"])
    if not 0 <= fit <= 25200:
        raise BudgetStop("Invalid probe fit charge")
    overhead_avail = 3600 - (cpu_used - fit)
    if kind == "cpu" and stage != "probes":
        remain = min(remain, overhead_avail)
    if remain <= reserved + 5:
        raise BudgetStop(f"{kind} budget exhausted for {stage}")
    # 1 GiB covers all staged + published FP32 arrays for the largest of these eight runs.
    estimate = GIB if stage=="source" else (256 if stage=="probes" else 64)*2**20
    space = storage.check(extra=estimate)
    start = time.time()
    hard, soft = start+remain, start+remain-reserved
    claim = secrets.token_hex(20)
    if stage == "probes":
        entry = [*entry, "--deadline", str(hard)]
    row = dict(kind=kind, stage=stage, run_id=rid, entrypoint=entry, claim=claim, start=start,
               started_at=now(), hard_deadline=hard, soft_deadline=soft, storage_at_start=space,
               cpu_overhead_available=overhead_avail)
    ledger["active"] = row
    state.update(stage=stage, kind=kind, active_run=rid, claim=claim, worker=None, observed_at=now())
    write_json(LEDGER, ledger)
    write_json(STATE, state)
    message(f"{stage} {rid or ''} started")
    env = dict(os.environ, ISSUE6_POST_WORKER=claim, ISSUE6_POST_DEADLINE=str(hard),
               ISSUE6_POST_SOFT_DEADLINE=str(soft), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4")
    if kind == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    job = WorkerJob()
    proc = None
    log = OUT / (f"{stage}-{rid}.log" if rid else f"{stage}.log")
    try:
        with log.open("a", encoding="utf-8") as handle:
            proc = subprocess.Popen([sys.executable,"-B","-u","-m","issue6_post.queue","worker","--claim",claim],
                                    cwd=ROOTS.code, env=env, stdin=subprocess.PIPE, stdout=handle,
                                    stderr=subprocess.STDOUT, text=True)
            while time.time() < min(start+60, soft):
                if proc.poll() is not None:
                    raise RuntimeError(f"Worker launcher exited early ({proc.returncode})")
                identity_file = OUT/"worker.json"
                ident = read_json(identity_file) if identity_file.exists() else {}
                if ident.get("claim") == claim:
                    real = psutil.Process(ident["pid"])
                    if (abs(real.create_time()-ident["created_unix"]) > .01 or claim not in real.cmdline() or
                        (real.pid != proc.pid and proc.pid not in [p.pid for p in real.parents()])):
                        raise RuntimeError("Worker identity mismatch")
                    job.attach(real.pid)
                    break
                time.sleep(.12)
            else:
                raise RuntimeError("Worker containment handshake timed out")
            row["worker"] = state["worker"] = ident
            row["launcher_pid"] = proc.pid
            state["worker_log"] = str(log)
            write_json(STATE, state)
            write_json(LEDGER, ledger)
            proc.stdin.write(claim+"\n")
            proc.stdin.close()
            try:
                code = proc.wait(timeout=max(.1,hard-time.time()-2))
            except subprocess.TimeoutExpired as error:
                raise BudgetStop(f"Hard {kind} cutoff for {stage}") from error
            if code:
                if code==75 or time.time() >= soft:
                    raise BudgetStop(f"{stage} worker entered budget reserve, see {log}")
                raise RuntimeError(f"{stage} worker exited {code}, see {log}")
            row["status"] = "completed"
    except BaseException as error:
        row.update(status="budget_stopped" if isinstance(error, BudgetStop) else "failed", error=repr(error))
        raise
    finally:
        job.close()
        if proc and proc.poll() is None:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            try:
                proc.wait(2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(3)
        overlap = OUT / ("cpu-" + claim + ".json")
        if overlap.exists():
            audit = read_json(overlap)
            row["cpu_overlap_seconds"] = audit["seconds"] + (
                time.time()-audit["active_since"] if audit["active_since"] else 0.)
        row.update(seconds=time.time()-start, ended_at=now())
        ledger["phases"].append(row)
        ledger["active"] = None
        write_json(LEDGER, ledger)
    state["completed"].append(dict(stage=stage, run_id=rid))
    message(f"{stage} {rid or ''} complete ({row['seconds']:.1f}s)")


def queue():
    OUT.mkdir(parents=True, exist_ok=True)
    with ownership(ROOTS):
        if STATE.exists() or LEDGER.exists():
            raise SystemExit("Postprocessing has a recorded queue. Read the state before any recovery.")
        seal = verify_seal()
        console = console_evidence()
        pairs = zip(console["ancestors"], console["ancestors"][1:])
        if not (console["title"] == TITLE and console["visible"] and console["session_id"] == console["desktop_session"]
                and any(
                a["name"].lower()=="conhost.exe" and a["in_job"] is False and b["name"].lower()=="explorer.exe" for a,b in pairs)):
            raise RuntimeError("Cannot verify independent interactive console")
        write_json(OUT/"console.json",console)
        intake = read_json(INTAKE)
        state = dict(attempt_id="issue-6", task_revision=1, status="running", execution_sha=seal["execution_code_ref"],
                     seal_sha256=sha(LOCK), started_at=now(), owner=process_identity(), completed=[])
        ledger = dict(training_gpu_seconds=intake["training_gpu_seconds"],
                      intake_cpu_seconds=intake["intake_cpu_seconds"]+seal["additional_prelaunch_cpu_charge"],
                      additional_prelaunch_cpu_charge=seal["additional_prelaunch_cpu_charge"],
                      post_gpu_limit_seconds=14400, cpu_limit_seconds=28800, phases=[], active=None)
        storage = Storage(ROOTS, {})
        try:
            for spec in schedule(seal["rows"]):
                run_one(*spec, ledger,state,storage)
            state["status"] = "POSTPROCESS_COMPLETE"
        except BaseException as error:
            state["status"] = "BUDGET_STOPPED" if isinstance(error,BudgetStop) else "FAILED"
            state["error"] = repr(error)
            traceback.print_exc()
        state.update(ended_at=now(), active_run=None)
        try:
            state["storage"] = storage.check(extra=0)
        except BudgetStop as err:
            state.update(status="BUDGET_STOPPED", storage_error=str(err))
        write_json(STATE,state)
        write_json(OUT/state["status"],state)
        write_json(REPORT/"terminal_state.json",state)
        write_json(REPORT/"phase_ledger.json",ledger)
        message(state["status"])
        return 0 if state["status"]=="POSTPROCESS_COMPLETE" else 1


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("queue","worker"))
    p.add_argument("--claim")
    args = p.parse_args()
    if args.mode=="queue":
        sys.exit(queue())
    try:
        worker(args.claim)
    except BudgetStop as error:
        print(error, flush=True)
        sys.exit(75)
