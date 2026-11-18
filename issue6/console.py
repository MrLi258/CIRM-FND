"""Collect evidence inside the visible console, then start the pinned local queue."""
import ctypes
import os
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

import psutil

from .intake import CODE, CONTRACT, OUT, REPORT
from cirm_attempts.assets import now, read_json, sha, write_json

TITLE = "CIRM-FND Issue 6 - source training"


def console_evidence():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    user = ctypes.WinDLL("user32", use_last_error=True)
    kernel.GetConsoleWindow.restype = wintypes.HWND
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.IsProcessInJob.argtypes = (wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL))
    user.IsWindowVisible.argtypes = (wintypes.HWND,)
    hwnd = kernel.GetConsoleWindow()
    title = ctypes.create_unicode_buffer(1024)
    kernel.GetConsoleTitleW(title, len(title))
    in_job = wintypes.BOOL()
    if not kernel.IsProcessInJob(kernel.GetCurrentProcess(), None, ctypes.byref(in_job)):
        raise ctypes.WinError(ctypes.get_last_error())
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    def job_membership(pid):
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            result = wintypes.BOOL()
            if kernel.IsProcessInJob(handle, None, ctypes.byref(result)):
                return bool(result)
        finally:
            kernel.CloseHandle(handle)
    session = wintypes.DWORD()
    if not kernel.ProcessIdToSessionId(os.getpid(), ctypes.byref(session)):
        raise ctypes.WinError(ctypes.get_last_error())
    process = psutil.Process()
    chain = []
    for p in [process, *process.parents()]:
        try:
            chain.append({"pid":p.pid, "ppid":p.ppid(), "name":p.name(), "in_job":job_membership(p.pid), "created_unix":p.create_time()})
        except psutil.NoSuchProcess:
            break
    return dict(observed_at=now(), title=title.value, hwnd=hwnd, visible=bool(hwnd and user.IsWindowVisible(hwnd)),
                session_id=session.value, desktop_session=kernel.WTSGetActiveConsoleSessionId(), current_process_in_job=bool(in_job), ancestors=chain, worktree=str(CODE), python=sys.executable)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in {"probe", "launch"}:
        raise SystemExit("Use the Issue 6 console entry point.")
    probe = sys.argv[1] == "probe"
    evidence = console_evidence()
    name = "console_probe.json" if probe else "console_launch.json"
    write_json(OUT / name, evidence)
    if probe:
        print("Issue 6 independence check completed.", flush=True)
        return 0
    seal = read_json(REPORT / "launch_lock.json")
    plan = REPORT / "run_plan.json"
    if seal["task_revision"] != 1 or seal["contract_commit"] != CONTRACT or sha(plan) != seal["plan_sha256"]:
        raise RuntimeError("Issue 6 plan differs from the sealed plan")
    if evidence["title"] != TITLE:
        raise RuntimeError("Unexpected training console title")
    if os.environ.get("CIRM_ISSUE6_EXPLORER_LAUNCH") == "1":
        pairs = list(zip(evidence["ancestors"], evidence["ancestors"][1:]))
        explorer_hosted = any(a["name"].lower() == "conhost.exe" and a["in_job"] is False
                              and b["name"].lower() == "explorer.exe" for a,b in pairs)
        if not (explorer_hosted and evidence["visible"] and evidence["session_id"] == evidence["desktop_session"]):
            raise RuntimeError("Independent interactive Explorer console could not be verified")
    os.environ["CIRM_ISSUE6_PLAN_SHA256"] = seal["plan_sha256"]
    args = [sys.executable, "-B", "-m", "issue6.runner", "queue"]
    if os.environ.get("CIRM_ISSUE6_REVIEWED_IO_RECOVERY") == "1":
        args.append("--resume-reviewed")
    return subprocess.call(args, cwd=CODE)


if __name__ == "__main__":
    sys.exit(main())
