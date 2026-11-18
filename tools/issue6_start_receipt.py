"""Observe this attempt's actual visible training console on Windows, without importing torch."""
import argparse
import ctypes
import datetime as dt
import errno
import hashlib
import json
import math
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/issue-6"
OUT = ROOT / "outputs/issue-6"
TITLE = "CIRM-FND Issue 6 - source training"
TZ = dt.timezone(dt.timedelta(hours=8))


def iso(stamp):
    return dt.datetime.fromtimestamp(stamp, TZ).isoformat()


def parse_time(s):
    try:
        return float(s)
    except ValueError:
        d = dt.datetime.fromisoformat(s)
        if d.tzinfo is None:
            raise ValueError("Supply a timestamp with timezone or a Unix timestamp")
        return d.timestamp()


def shared_reader(path):
    """Use all Windows sharing flags and keep the snapshot handle short-lived."""
    if os.name != "nt":
        return path.open("rb")
    import msvcrt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                   wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    kernel.CreateFileW.restype = wintypes.HANDLE
    handle = kernel.CreateFileW(str(path), 0x80000000, 1 | 2 | 4, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle(handle)
        raise
    return os.fdopen(fd, "rb")


def read(path):
    with shared_reader(path) as file:
        return json.load(file)


def check(test, reason):
    if not test:
        raise ValueError(reason)


def matches(proc, role):
    cmd = proc.cmdline()
    return (proc.name().lower() in ("python.exe", "pythonw.exe") and
            any(cmd[i:i+3] == ["-m","issue6.runner",role] for i in range(len(cmd)-2)) and
            Path(proc.cwd()).resolve() == ROOT)


def unique_interpreter(role, pid):
    procs = {}
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower() not in ("python.exe","pythonw.exe"):
            continue
        try:
            if matches(p, role):
                procs[p.pid] = p.ppid()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    # A venv launcher and the actual interpreter can carry identical arguments.
    leaves = set(procs) - set(procs.values())
    check(leaves == {pid}, f"Expected one actual {role} interpreter {pid}; matched processes: {procs}")
    return procs


def live_identity(stored, role, launch):
    p = psutil.Process(stored["pid"])
    cmd = p.cmdline()
    check(p.create_time() == stored["created_unix"] and p.create_time() >= launch-.2,
          role + " creation time mismatch")
    check(cmd == stored["cmdline"] and matches(p, role), role + " command/worktree mismatch")
    return p, dict(pid=p.pid, creation_time=iso(p.create_time()), created_unix=p.create_time(),
                   ppid=p.ppid(), executable=p.exe(), cmdline=cmd, cwd=p.cwd(),
                   matching_process_tree=unique_interpreter(role,p.pid))


def lock_held():
    import msvcrt
    with (OUT / "issue-6.lock").open("r+b") as handle:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            if error.errno in (errno.EACCES,errno.EAGAIN,errno.EDEADLK):
                return True
            raise
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return False


def verify_console(evidence, queue, worker, launch):
    check(evidence["title"] == TITLE and evidence["visible"] and evidence["session_id"] == evidence["desktop_session"]
          and Path(evidence["worktree"]) == ROOT and parse_time(evidence["observed_at"]) >= launch-.2,
          "Visible console evidence at current launch required")
    chain = evidence["ancestors"]
    hosts = [(a,b) for a,b in zip(chain,chain[1:])
             if a["name"].lower()=="conhost.exe" and b["name"].lower()=="explorer.exe" and a["in_job"] is False]
    check(len(hosts)==1,"Independent interactive Explorer console owner missing")
    host, explorer = hosts[0]
    kernel = ctypes.WinDLL("kernel32",use_last_error=True)
    user = ctypes.WinDLL("user32",use_last_error=True)
    user.IsWindowVisible.argtypes = (wintypes.HWND,)
    user.GetWindowThreadProcessId.argtypes = (wintypes.HWND,ctypes.POINTER(wintypes.DWORD))
    window_pid = wintypes.DWORD()
    user.GetWindowThreadProcessId(evidence["hwnd"],ctypes.byref(window_pid))
    # A classic console can attribute its HWND to the client cmd.exe launched
    # directly by conhost. Check both the live chain and the captured incarnation.
    owner = psutil.Process(window_pid.value)
    captured = any(a["pid"] == owner.pid and a["created_unix"] == owner.create_time() for a in chain)
    title = ctypes.create_unicode_buffer(512)
    user.GetWindowTextW(evidence["hwnd"], title, len(title))
    client = owner.name().lower()=="cmd.exe" and owner.ppid()==host["pid"] and any(
        "START_ISSUE6.cmd" in arg for arg in owner.cmdline())
    check(user.IsWindowVisible(evidence["hwnd"]) and captured and title.value==TITLE
          and (owner.pid==host["pid"] or client), "Visible console HWND does not belong to its verified host/client")
    evidence = dict(evidence, hwnd_owner={"pid":owner.pid,"created_unix":owner.create_time(),
                                        "command":owner.cmdline(),"title":title.value})
    kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.IsProcessInJob.argtypes=(wintypes.HANDLE,wintypes.HANDLE,ctypes.POINTER(wintypes.BOOL))
    handle=kernel.OpenProcess(0x1000,False,host["pid"])
    check(handle,"Could not inspect conhost")
    try:
        membership=wintypes.BOOL()
        check(kernel.IsProcessInJob(handle,None,ctypes.byref(membership)) and not membership.value,
              "Actual conhost belongs to a Job Object or membership unavailable")
    finally:
        kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
        kernel.CloseHandle(handle)
    expected = {(row["pid"],row["created_unix"]) for row in (chain[0],host,explorer)}
    queue_ancestors = {(p.pid,p.create_time()) for p in queue.parents()}
    worker_ancestors = {(p.pid,p.create_time()) for p in worker.parents()}
    check(expected <= queue_ancestors and expected | {(queue.pid,queue.create_time())} <= worker_ancestors,
          "Actual worker/queue do not descend from the verified launch console")
    check(psutil.Process(host["pid"]).ppid() == explorer["pid"],"Explorer no longer matches console owner")
    return {"title":TITLE, "hwnd":evidence["hwnd"], "visible":True, "window_pid":window_pid.value,
            "session":evidence["session_id"], "conhost":host, "explorer":explorer,
            "actual_console_launch":evidence, "scope":"Interactive user session; visible independent Explorer-hosted conhost outside Job Objects; worker descends from queue and launch interpreter. User session exit, sleep, restart or closing the console were not tested."}


def read_recovery():
    audit_path = REPORT/"recovery_r1/io_checkpoint_audit.json"
    with shared_reader(audit_path) as file:
        raw = file.read()
    audit = json.loads(raw)
    check(audit["passed"] and audit["task_revision"] == 1 and audit["attempt_id"] == "issue-6",
          "Successful checkpoint audit required for retry 1")
    last = audit["checkpoint_last"]
    check(last["step"] > 0 and last["step"] == last["sampler_cursor"] == last["optimizer_state_step"],
          "Audited optimizer/sampler cursor mismatch")
    runtime_path = REPORT/"recovery_r1/runtime_lock.json"
    with shared_reader(runtime_path) as file:
        runtime_raw = file.read()
    runtime = json.loads(runtime_raw)
    check(runtime["original_execution_code_ref"] == audit["source"]
          and runtime["original_plan_sha256"] == audit["plan_sha256"],
          "Operational runtime lock was issued for a different execution plan")
    return {"run_id":audit["run_id"], "source":audit["source"], "plan_sha256":audit["plan_sha256"],
            "audit_path":str(audit_path), "audit_sha256":hashlib.sha256(raw).hexdigest(),
            "checkpoint_path":last["path"], "checkpoint_sha256":last["sha256"], "resume_step":last["step"],
            "previous_highest_step":audit["interrupted"]["highest_logged_complete_step"],
            "replay_steps":audit["interrupted"]["steps_to_replay"], "runtime_lock_path":str(runtime_path),
            "operational_runtime":{"execution_code_ref":runtime["operational_code_ref"],
                                   "operational_sources":runtime["sources"],
                                   "lock_sha256":hashlib.sha256(runtime_raw).hexdigest()}}


def validate_recovered_step(recovery, manifest, live, run_id, plan, plan_hash):
    check(run_id == recovery["run_id"] and plan_hash == recovery["plan_sha256"]
          and plan["execution_code_ref"] == recovery["source"], "Recovery audit does not match locked run")
    attempts = manifest["attempts"]
    check([a["retry_id"] for a in attempts] == [0, 1], "Expected one prior attempt and one recovery")
    attempt = attempts[-1]
    check(attempt["parent_run"] == run_id and attempt["status"] == "running"
          and Path(attempt["resumed_from"]).resolve() == Path(recovery["checkpoint_path"]).resolve()
          and attempt["resume_sha256"] == recovery["checkpoint_sha256"]
          and attempt["resume_step"] == recovery["resume_step"]
          and attempt["replay_from_step"] == recovery["resume_step"] + 1, "Checkpoint restoration evidence mismatch")
    check(live["retry_id"] == 1 and live["step"] > recovery["resume_step"],
          "Waiting for a completed retry-1 source optimizer step beyond the restored checkpoint")
    runtime = recovery["operational_runtime"]
    actual_runtime = attempt["operational_runtime"]
    check(all(actual_runtime.get(k) == v for k,v in runtime.items()),
          "Recovered worker has a different operational runtime lock")
    sources = {**plan["source"], **runtime["operational_sources"]}
    check(actual_runtime["source"] == sources and manifest["identity"]["source"] == plan["source"]
          and manifest["actual_imports"] and all(sources.get(k) == v
          for k,v in manifest["actual_imports"].items()), "Recovered worker execution hashes differ from sealed plan")


def first_resumed_step(path, recovery, worker_created):
    # Use the append-only journal. The high-frequency live.json is not needed
    # to prove an optimizer update after the recovered sampler cursor.
    with shared_reader(path) as file:
        for line in file:
            if line.endswith(b"\n"):
                row = json.loads(line)
                if (row.get("retry_id") == 1 and row["step"] > recovery["resume_step"]
                        and parse_time(row["at"]) >= worker_created - .2):
                    return row, hashlib.sha256(line).hexdigest()
    raise ValueError("No durable optimizer step for the resumed worker yet")


def fresh_markers(paths, launch, plan_hash):
    markers = []
    for role, name in paths.items():
        path = Path(name)
        if path.is_file() and path.stat().st_mtime >= launch-.2:
            state = read(path)
            if (state.get("plan_sha256") == plan_hash and state.get("stage") == "train"
                    and state.get("status") == role and parse_time(state["started_at"]) >= launch-.2
                    and parse_time(state["ended_at"]) >= launch-.2):
                markers.append(role)
    return markers


def observe(plan, plan_hash, launch, retry_id=0, recovery=None):
    evidence = read(OUT/"console_launch.json")
    state = read(OUT/"queue_state.json")
    check((state["status"],state["stage"],state["task_revision"],state["plan_sha256"]) ==
          ("running","train",1,plan_hash),"Formal queue state/plan not yet observed")
    run_id = state["active_run"]
    check(state["retry_id"]==retry_id, "Requested retry has not yet started")
    job = next((j for j in plan["jobs"] if j["id"]==run_id and j["action"]=="train"),None)
    check(job is not None,"Active run absent from frozen train list")
    rd = REPORT/run_id
    manifest, ident = read(rd/"run_manifest.json"), read(rd/"worker_identity.json")
    q_proc, owner = live_identity(state["owner"],"queue",launch)
    w_proc, worker = live_identity(ident,"worker",launch)
    ledger = read(OUT/"gpu_ledger.json")
    active = ledger["active"]
    check(active and active["stage"]=="train" and ident["claim"]==active["claim"]==state["claim"]
          and ident["run_id"]==active["run_id"]==run_id, "Active GPU ledger and worker claim disagree")
    check(manifest["status"]=="running" and manifest["identity"]["plan_sha256"]==plan_hash and
          manifest["identity"]["execution_code_ref"]==plan["execution_code_ref"]
          and manifest["attempts"][-1]["worker"]["pid"]==w_proc.pid and
          manifest["attempts"][-1]["worker"]["created_unix"]==w_proc.create_time() and
          Path(ident["code"]).resolve()==ROOT/"issue6/runner.py" and Path(ident["output"]).resolve()==OUT/run_id,
          "Actual formal worker/manifest/output identity mismatch")
    console = verify_console(evidence,q_proc,w_proc,launch)
    check(lock_held(),"Formal queue mutex is not held")
    if recovery:
        check("--resume-reviewed" in owner["cmdline"], "Queue is not a reviewed recovery")
        live, row_hash = first_resumed_step(rd/"steps.jsonl", recovery, w_proc.create_time())
        validate_recovered_step(recovery, manifest, live, run_id, plan, plan_hash)
        recovery = dict(recovery, journal_record_sha256=row_hash)
    else:
        live = read(rd/"live.json")
        with shared_reader(rd/"steps.jsonl") as handle:
            found = any(json.loads(line)==live for line in handle if line.endswith(b"\n"))
        check(found,"Matching append-only training step log not observed")
    check(live["source_split"]=="source_train" and live["step"]>=1 and math.isfinite(live["loss"])
          and live["retry_id"]==state["retry_id"] and parse_time(live["at"])>=w_proc.create_time()-.2
          and live["samples"]==job["cfg"]["batch_size"],"No valid real source optimizer step observed")
    check((OUT/"queue.log").stat().st_size>0 and (rd/"worker.log").stat().st_size>0,
          "Training and queue logs have not yet updated")
    ds = job["cfg"]["dataset"]
    q = plan["calibration"][ds]["q"] if "calibration" in plan else plan["q"][ds]
    return dict(start_status="verified_started",active_run_id=run_id,active_retry=state["retry_id"],
                recovery=recovery,
                active_configuration=job["cfg"],active_q=q,queue=owner,worker=worker,
                independent_console=console,queue_lock=str(OUT/"issue-6.lock"),exclusive_lock_held=True,
                training_step={k:live[k] for k in ("step","epoch","at","scale","loss","gradient_norm","samples","tokens","source_split")},
                gpu_charged_before_active_seconds=ledger.get("preflight_seconds",0)+sum(p["seconds"] for p in ledger["phases"]),
                active_stage_started=active["started_at"],paths={k:str(p) for k,p in {
                    "queue_log":OUT/"queue.log","queue_state":OUT/"queue_state.json","worker_log":rd/"worker.log",
                    "steps_log":rd/"steps.jsonl","live":rd/"live.json","run_manifest":rd/"run_manifest.json",
                    "best":OUT/run_id/"best.pt","last":OUT/run_id/"last.pt","gpu_ledger":OUT/"gpu_ledger.json",
                    "smoke":rd/"smoke.json","offline_assets":REPORT/"offline_assets.json",
                    "performance_lock":REPORT/"performance_lock.json","plan":REPORT/"run_plan.json"}.items()},
                checkpoint_observation="Paths for source-selected best and recoverable last. Startup was verified from the recorded optimizer step. Smoke validated save/reload of both roles. Formal checkpoint contents were not read by the observer.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch-at",required=True,type=parse_time,help="Epoch seconds or ISO timestamp taken before launching Explorer")
    p.add_argument("--wait",action="store_true",help="Observe until verified, terminal failure, or launch + 300 seconds")
    p.add_argument("--retry-id",type=int,choices=(0,1),default=0,
                   help="Use the separate recovery receipt and verify the post-checkpoint update for retry 1")
    args=p.parse_args()
    launch=args.launch_at
    check(0 <= launch <= time.time()+.2,"Launch timestamp must precede this invocation")
    deadline=launch+300
    path=REPORT/"run_plan.json"
    plan_raw=path.read_bytes()
    plan=json.loads(plan_raw)
    plan_hash=hashlib.sha256(plan_raw).hexdigest()
    seal=read(REPORT/"launch_lock.json")
    check(plan["status"]=="locked" and plan["task_revision"]==1 and seal["plan_sha256"]==plan_hash and
          seal["execution_code_ref"]==plan["execution_code_ref"],"Lock mismatch")
    receipt_path=REPORT/("recovery_r1/launch_receipt.json" if args.retry_id else "launch_receipt.json")
    recovery=read_recovery() if args.retry_id else None
    if receipt_path.exists() and read(receipt_path).get("start_status")=="verified_started":
        previous = read(receipt_path)
        check(previous["plan_sha256"]==plan_hash and previous["active_retry"]==args.retry_id
              and (not args.retry_id or previous["launch_time"]==iso(launch)),
              "Existing receipt has a different plan, retry or launch time")
        print(receipt_path); return 0
    performance=read(REPORT/"performance_lock.json")
    folds={}
    for dataset, fold in performance["folds"].items():
        winner=fold["selected"]
        folds[dataset]={"configuration":winner["candidate"], "samples_per_second":winner["normal_samples_per_second"],
                        "body_tokens_per_second":winner["normal_body_tokens_per_second"],
                        "normal_step_seconds":winner["normal_step_seconds"],
                        "preflight_candidates":len(fold["candidates"]), "preflight_seconds":fold["charged_seconds"],
                        "peak_pressure_min_free_bytes":winner["min_device_free_bytes"],
                        "r1_decision":fold["r1_decision"], "r1_reason":fold["r1_reason"],
                        "selected_final_projection":fold["selected_final_projection"]}
    receipt={"attempt_id":"issue-6","task_revision":1,"execution_code_ref":plan["execution_code_ref"],
             "plan_sha256":plan_hash,"contract_commit":seal["contract_commit"],"launch_time":iso(launch),
             "observation_deadline":iso(deadline),"python":sys.executable,"worktree":str(ROOT),
             "agent_state":"handed_back_to_user","awaiting_user_resume":True,
             "per_fold":folds,"budget_projection":performance["feasibility"],
             "jobs":[dict(id=j["id"],action=j["action"],batch=j["cfg"]["batch_size"],
                          encoder_tokens=j["cfg"]["encoder_token_budget"],downstream_tokens=j["cfg"]["downstream_token_budget"])
                     for j in plan["jobs"]],
             "budgets":{"train_and_preparation_h":44,"gpu_postprocess_reserved_h":4,"gpu_total_h":48,
                        "cpu_probes_and_diagnostics_h":8,"enabled_probe_slots":480,"new_assets_peak_GiB":20,
                        "minimum_free_GiB":25,"reserve":"max(1 GiB, complete best+last)","max_retries_per_run":1},
             "markers":{k:str(OUT/k) for k in ("TRAINING_COMPLETE","FAILED","BUDGET_STOPPED")},
             "resume_instruction":"终端出现结束标记后，请再次唤起 Issue #6。先核对进程、锁、已选 best、账本和标记，再按修订 1 和剩余预算继续。"}
    last_error="Launch observation deadline reached before any verified evidence"
    while time.time()<deadline:
        try:
            verified=observe(plan,plan_hash,launch,args.retry_id,recovery)
            if time.time() <= deadline:
                receipt.update(verified)
            break
        except (OSError,ValueError,KeyError,psutil.Error) as exc:
            last_error=str(exc)
        terminal=fresh_markers(receipt["markers"],launch,plan_hash)
        if terminal:
            receipt.update(start_status="ended_during_startup",terminal_markers=terminal)
            break
        if not args.wait:
            break
        time.sleep(max(0,min(.5,deadline-time.time())))
    if receipt.get("start_status")!="verified_started":
        receipt.setdefault("start_status","starting_unverified")
        receipt["observation_detail"]=last_error
    receipt["observed_at"]=iso(time.time())
    receipt["seconds_since_launch"]=time.time()-launch
    receipt["requested_retry_id"]=args.retry_id
    receipt_path.parent.mkdir(parents=True,exist_ok=True)
    tmp=receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    os.replace(tmp,receipt_path)
    print(receipt["start_status"],receipt_path,receipt.get("observation_detail",""),flush=True)
    return 0 if receipt["start_status"]=="verified_started" else 2


if __name__=="__main__":
    sys.exit(main())
