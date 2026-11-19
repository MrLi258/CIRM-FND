"""One bounded observation of the real postprocessing owner, worker and visible console."""
import ctypes
import math
import sys
import time
from ctypes import wintypes
from datetime import datetime

import psutil

from issue6_post.guard import LOCK, OUT, REPORT, ROOTS
from issue6_post.queue import TITLE
from issue6_post.verify import INTAKE, require
from cirm_attempts.assets import digest, now, read_json, sha
from issue6.status_io import write_json
from tools.issue6_start_receipt import lock_held, read


def snapshot(start):
    state = read(OUT/"state.json")
    require(state["status"]=="running" and state["stage"]=="source", str(state.get("error",state["status"])))
    require(datetime.fromisoformat(state["started_at"]).timestamp()>=start-1, "Old queue state")
    running = []
    for kind,role in (("owner","queue"),("worker","worker")):
        ident = state[kind]
        require(ident is not None,"Worker handshake pending")
        p = psutil.Process(ident["pid"])
        require(abs(p.create_time()-ident["created_unix"])<.005 and p.cmdline()==ident["cmdline"] and
                any(p.cmdline()[i:i+3]==["-m","issue6_post.queue",role] for i in range(len(p.cmdline())-2))
                and p.cwd()==str(ROOTS.code),f"Wrong {kind} identity")
        running.append(p)
    queue,worker = running
    require(queue.pid in [p.pid for p in worker.parents()] and state["claim"] in worker.cmdline() and lock_held(),
            "Wrong active process tree, claim or lock")
    evidence = read(OUT/"console.json")
    ancestors = evidence["ancestors"]
    conhost, explorer = next((a,b) for a,b in zip(ancestors,ancestors[1:]) if
            a["name"].lower()=="conhost.exe" and a["in_job"] is False and b["name"].lower()=="explorer.exe")
    live = {(p.pid,p.create_time()) for p in queue.parents()}
    require(all((a["pid"],a["created_unix"]) in live for a in (conhost,explorer))
            and evidence["session_id"]==evidence["desktop_session"],"Independent console ancestry mismatch")
    api = ctypes.WinDLL("user32",use_last_error=True)
    api.IsWindowVisible.argtypes=(wintypes.HWND,)
    api.GetWindowThreadProcessId.argtypes=(wintypes.HWND,ctypes.POINTER(wintypes.DWORD))
    api.GetWindowTextW.argtypes=(wintypes.HWND,wintypes.LPWSTR,ctypes.c_int)
    hwnd = evidence["hwnd"]
    pid = wintypes.DWORD()
    buf = ctypes.create_unicode_buffer(512)
    api.GetWindowThreadProcessId(hwnd,ctypes.byref(pid))
    api.GetWindowTextW(hwnd,buf,len(buf))
    p = psutil.Process(pid.value)
    require(api.IsWindowVisible(hwnd) and buf.value==evidence["title"]==TITLE and (p.pid,p.create_time()) in live and
            (p.pid==conhost["pid"] or p.ppid()==conhost["pid"] and p.name().lower()=="cmd.exe" and
             any("START_ISSUE6_POST.cmd" in arg for arg in p.cmdline())), "HWND/visible terminal owner mismatch")
    rid = state["active_run"]
    source = read(REPORT/rid/"source_progress.json")
    row = next(x for x in read_json(INTAKE)["rows"] if x["run_id"]==rid)
    require(datetime.fromisoformat(source["observed_at"]).timestamp()>=worker.create_time() and
            source["phase"]=="source_extraction" and source["split"]=="source_train" and source["finite"]
            and source["best_sha256"]==row["best"]["sha256"] and source["n_representations"]==17 and
            source["samples"]==source["unique_ids"]==len(source["sample_ids"])>0 and
            source["sample_ids_sha256"]==digest(source["sample_ids"]) and not source["model_training"]
            and source["optimizer_steps"]==0 and all(math.isfinite(v) for v in source["logit_range"]),
            "Real finite source-best batch not verified")
    require(read(OUT/"state.json")["claim"]==state["claim"],"Worker is transitioning")
    return dict(status="verified_started",observed_at=now(),execution_ref=state["execution_sha"],
                seal_sha256=sha(LOCK),state_at_observation=state,source_batch=source,console=evidence,
                window_owner_pid=pid.value,training_gpu_seconds=read_json(INTAKE)["training_gpu_seconds"])


def main(start):
    last_error = None
    while time.time() < start+285:
        try:
            receipt = snapshot(start)
            break
        except (ValueError, KeyError, StopIteration, OSError, psutil.Error) as exc:
            last_error = str(exc)
            if any((OUT/name).exists() for name in ("FAILED","BUDGET_STOPPED","POSTPROCESS_COMPLETE")):
                raise SystemExit(f"Terminal closed before receipt: {last_error}")
            time.sleep(.6)
    else:
        receipt = dict(status="starting_unverified",observed_at=now(),last_error=last_error)
    receipt.update(task_revision=1,attempt_id="issue-6",agent_state="handed_back_to_user",awaiting_user_resume=True,
                   observation_seconds=time.time()-start,python=sys.executable,worktree=str(ROOTS.code))
    write_json(REPORT/"launch_receipt.json",receipt)
    print(receipt["status"], receipt["observed_at"],flush=True)
    return 0 if receipt["status"]=="verified_started" else 2


if __name__=="__main__":
    sys.exit(main(float(sys.argv[1])))
