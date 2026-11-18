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


def read(path):
    return json.loads(path.read_bytes())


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


def observe(plan, plan_hash, launch):
    evidence = read(OUT/"console_launch.json")
    state = read(OUT/"queue_state.json")
    check((state["status"],state["stage"],state["task_revision"],state["plan_sha256"]) ==
          ("running","train",1,plan_hash),"Formal queue state/plan not yet observed")
    run_id = state["active_run"]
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
    live = read(rd/"live.json")
    check(live["source_split"]=="source_train" and live["step"]>=1 and math.isfinite(live["loss"])
          and live["retry_id"]==state["retry_id"] and parse_time(live["at"])>=w_proc.create_time()-.2
          and live["samples"]==job["cfg"]["batch_size"],"No valid real source optimizer step observed")
    with (rd/"steps.jsonl").open(encoding="utf-8") as handle:
        found = any(json.loads(line)==live for line in handle if line.endswith("\n"))
    check(found,"Matching append-only training step log not observed")
    check((OUT/"queue.log").stat().st_size>0 and (rd/"worker.log").stat().st_size>0,
          "Training and queue logs have not yet updated")
    ds = job["cfg"]["dataset"]
    q = plan["calibration"][ds]["q"] if "calibration" in plan else plan["q"][ds]
    return dict(start_status="verified_started",active_run_id=run_id,active_retry=state["retry_id"],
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
    receipt_path=REPORT/"launch_receipt.json"
    if receipt_path.exists() and read(receipt_path).get("start_status")=="verified_started":
        check(read(receipt_path)["plan_sha256"]==plan_hash,"Existing receipt has a different plan")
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
            verified=observe(plan,plan_hash,launch)
            if time.time() <= deadline:
                receipt.update(verified)
            break
        except (OSError,ValueError,KeyError,psutil.Error) as exc:
            last_error=str(exc)
        terminal=[k for k,v in receipt["markers"].items() if Path(v).is_file() and Path(v).stat().st_mtime>=launch-.2]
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
    tmp=receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    os.replace(tmp,receipt_path)
    print(receipt["start_status"],receipt_path,receipt.get("observation_detail",""),flush=True)
    return 0 if receipt["start_status"]=="verified_started" else 2


if __name__=="__main__":
    sys.exit(main())
