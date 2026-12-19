"""Observe Issue #10 Stage 0 independent training console and verify real startup step (no torch import)."""
from __future__ import annotations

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
REPORT = ROOT / "reports/issue-10"
OUT = ROOT / "outputs/issue-10"
TITLE = "CIRM-FND Issue 10 - Stage 0 training"
TZ = dt.timezone(dt.timedelta(hours=8))


def iso(stamp: float) -> str:
    return dt.datetime.fromtimestamp(stamp, TZ).isoformat()


def parse_time(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        d = dt.datetime.fromisoformat(s)
        if d.tzinfo is None:
            raise ValueError("Timezone required")
        return d.timestamp()


def shared_reader(path: Path):
    if os.name != "nt":
        return path.open("rb")
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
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


def read_json_shared(path: Path):
    with shared_reader(path) as f:
        return json.load(f)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def matches(proc: psutil.Process, role: str) -> bool:
    cmd = proc.cmdline()
    return (
        proc.name().lower() in ("python.exe", "pythonw.exe")
        and any(cmd[i : i + 3] == ["-m", "issue10.runner", role] for i in range(len(cmd) - 2))
        and Path(proc.cwd()).resolve() == ROOT
    )


def unique_interpreter(role: str, pid: int) -> dict:
    procs = {}
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower() not in ("python.exe", "pythonw.exe"):
            continue
        try:
            if matches(p, role):
                procs[p.pid] = p.ppid()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    leaves = set(procs) - set(procs.values())
    check(leaves == {pid}, f"Expected unique {role} interpreter {pid}; matched={procs}")
    return procs


def live_identity(stored: dict, role: str, launch: float):
    p = psutil.Process(stored["pid"])
    cmd = p.cmdline()
    check(abs(p.create_time() - stored["created_unix"]) < 0.05 and p.create_time() >= launch - 0.5, f"{role} creation time mismatch")
    check(cmd == stored["cmdline"] and matches(p, role), f"{role} command/worktree mismatch")
    return p, {
        "pid": p.pid,
        "creation_time": iso(p.create_time()),
        "created_unix": p.create_time(),
        "ppid": p.ppid(),
        "executable": p.exe(),
        "cmdline": cmd,
        "cwd": p.cwd(),
        "matching_process_tree": unique_interpreter(role, p.pid),
    }


def lock_held() -> bool:
    import msvcrt

    with (OUT / "issue-10.lock").open("r+b") as handle:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as err:
            if err.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return True
            raise
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return False


def verify_console(evidence: dict, queue: psutil.Process, worker: psutil.Process, launch: float) -> dict:
    check(
        evidence["title"] == TITLE
        and evidence["visible"]
        and evidence["session_id"] == evidence["desktop_session"]
        and Path(evidence["worktree"]).resolve() == ROOT
        and parse_time(evidence["observed_at"]) >= launch - 0.5,
        "Visible console evidence at current launch required",
    )
    chain = evidence["ancestors"]
    hosts = [
        (a, b)
        for a, b in zip(chain, chain[1:])
        if a["name"].lower() == "conhost.exe" and b["name"].lower() == "explorer.exe" and a["in_job"] is False
    ]
    check(len(hosts) == 1, "Independent Explorer-hosted conhost outside Job Object missing")
    host, explorer = hosts[0]

    user = ctypes.WinDLL("user32", use_last_error=True)
    user.IsWindowVisible.argtypes = (wintypes.HWND,)
    check(bool(user.IsWindowVisible(evidence["hwnd"])), "Console HWND is not visible")

    expected = {(row["pid"], round(row["created_unix"], 2)) for row in (chain[0], host, explorer)}
    q_anc = {(p.pid, round(p.create_time(), 2)) for p in queue.parents()}
    w_anc = {(p.pid, round(p.create_time(), 2)) for p in worker.parents()}
    check(expected <= q_anc and expected | {(queue.pid, round(queue.create_time(), 2))} <= w_anc, "Queue/worker do not descend from verified console")
    return {
        "title": TITLE,
        "hwnd": evidence["hwnd"],
        "visible": True,
        "session": evidence["session_id"],
        "conhost": host,
        "explorer": explorer,
        "scope": "Interactive user session; visible Explorer-hosted conhost outside Job Objects; worker descends from queue and launch interpreter.",
    }


def observe(plan: dict, plan_hash: str, launch: float) -> dict:
    evidence = read_json_shared(OUT / "console_launch.json")
    state = read_json_shared(OUT / "queue_state.json")
    check(
        (state["status"], state["stage"], state["task_revision"], state["plan_sha256"]) == ("running", "stage0_train", 1, plan_hash),
        "Stage 0 queue state/plan not yet running",
    )
    run_id = state["active_run"]
    job = next((j for j in plan["jobs"] if j["id"] == run_id), None)
    check(job is not None, "Active run absent from locked Stage 0 plan")
    rd = REPORT / run_id
    manifest = read_json_shared(rd / "run_manifest.json")
    ident = read_json_shared(rd / "worker_identity.json")
    q_proc, owner = live_identity(state["owner"], "queue", launch)
    w_proc, worker = live_identity(ident, "worker", launch)
    ledger = read_json_shared(OUT / "gpu_ledger.json")
    active = ledger.get("active")
    check(
        active and active["stage"] == "train" and ident["claim"] == active["claim"] == state["claim"] and ident["run_id"] == active["run_id"] == run_id,
        "Active GPU ledger and worker claim disagree",
    )
    check(
        manifest["status"] == "running"
        and manifest["identity"]["plan_sha256"] == plan_hash
        and manifest["identity"]["execution_code_ref"] == plan["execution_code_ref"],
        "Worker manifest identity mismatch",
    )
    console = verify_console(evidence, q_proc, w_proc, launch)
    check(lock_held(), "Exclusive queue lock is not held")

    live = read_json_shared(rd / "live.json")
    with shared_reader(rd / "steps.jsonl") as fh:
        found = any(json.loads(line) == live for line in fh if line.endswith(b"\n"))
    check(found, "Matching append-only steps.jsonl record not yet observed")
    check(
        live["source_split"] == "source_train"
        and live["step"] >= 1
        and math.isfinite(live["loss"])
        and live["samples"] == job["cfg"]["batch_size"],
        "No valid real source optimizer step observed",
    )
    check((OUT / "queue.log").stat().st_size > 0 and (rd / "worker.log").stat().st_size > 0, "Logs not updated")
    return {
        "start_status": "verified_started",
        "active_run_id": run_id,
        "active_configuration": job["cfg"],
        "queue": owner,
        "worker": worker,
        "independent_console": console,
        "queue_lock": str(OUT / "issue-10.lock"),
        "exclusive_lock_held": True,
        "training_step": {k: live[k] for k in ("step", "epoch", "at", "lr", "loss", "raw_inv_bce", "inv_logit_std", "gradient_norm", "samples", "tokens", "source_split")},
        "paths": {
            "queue_log": str(OUT / "queue.log"),
            "queue_state": str(OUT / "queue_state.json"),
            "worker_log": str(rd / "worker.log"),
            "steps_log": str(rd / "steps.jsonl"),
            "live": str(rd / "live.json"),
            "run_manifest": str(rd / "run_manifest.json"),
            "best": str(OUT / run_id / "best.pt"),
            "last": str(OUT / run_id / "last.pt"),
            "gpu_ledger": str(OUT / "gpu_ledger.json"),
            "offline_assets": str(REPORT / "offline_assets.json"),
            "performance_lock": str(REPORT / "performance_lock.json"),
            "plan": str(REPORT / "run_plan.json"),
        },
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch-at", required=True, type=parse_time)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    launch = args.launch_at
    deadline = launch + 300
    plan_path = REPORT / "run_plan.json"
    plan_raw = plan_path.read_bytes()
    plan = json.loads(plan_raw)
    plan_hash = hashlib.sha256(plan_raw).hexdigest()
    seal = read_json_shared(REPORT / "launch_lock.json")
    check(plan["status"] == "locked" and seal["plan_sha256"] == plan_hash, "Sealed plan hash mismatch")

    perf = read_json_shared(REPORT / "performance_lock.json")
    receipt = {
        "attempt_id": "issue-10",
        "stage": "stage0",
        "task_revision": 1,
        "execution_code_ref": plan["execution_code_ref"],
        "plan_sha256": plan_hash,
        "launch_time": iso(launch),
        "observation_deadline": iso(deadline),
        "python": sys.executable,
        "worktree": str(ROOT),
        "agent_state": "handed_back_to_user",
        "awaiting_user_resume": True,
        "feasibility": perf["feasibility"],
        "jobs": [
            {
                "id": j["id"],
                "variant_id": j["cfg"]["variant_id"],
                "dataset": j["cfg"]["dataset"],
                "target_domain": j["cfg"]["target_domain"],
                "batch_size": j["cfg"]["batch_size"],
                "encoder_token_budget": j["cfg"]["encoder_token_budget"],
            }
            for j in plan["jobs"]
        ],
        "markers": {k: str(OUT / k) for k in ("TRAINING_COMPLETE", "FAILED", "BUDGET_STOPPED")},
        "resume_instruction": "终端出现 TRAINING_COMPLETE（或异常退出）后，回复“继续 Issue #10 Stage 0，核验产物并做目标评测与结果分析”即可。",
    }
    last_error = "Launch observation deadline reached"
    while time.time() < deadline:
        try:
            verified = observe(plan, plan_hash, launch)
            receipt.update(verified)
            break
        except (OSError, ValueError, KeyError, psutil.Error) as exc:
            last_error = str(exc)
        if not args.wait:
            break
        time.sleep(0.5)
    if receipt.get("start_status") != "verified_started":
        receipt["start_status"] = "starting_unverified"
        receipt["observation_detail"] = last_error
    receipt["observed_at"] = iso(time.time())
    receipt["seconds_since_launch"] = time.time() - launch

    receipt_path = REPORT / "launch_receipt.json"
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, receipt_path)
    print(receipt["start_status"], receipt_path, receipt.get("observation_detail", ""), flush=True)
    return 0 if receipt["start_status"] == "verified_started" else 2


if __name__ == "__main__":
    raise SystemExit(main())
