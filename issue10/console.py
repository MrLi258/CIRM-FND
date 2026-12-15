"""Collect visible interactive console evidence on Windows, then start the locked Issue #10 Stage 0 queue."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from ctypes import wintypes

import psutil

from .resources import Roots
from .status_io import now, read_json, sha, write_json

TITLE = "CIRM-FND Issue 10 - Stage 0 training"


def console_evidence(roots: Roots) -> dict:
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

    def job_membership(pid: int):
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            res = wintypes.BOOL()
            if kernel.IsProcessInJob(handle, None, ctypes.byref(res)):
                return bool(res)
        finally:
            kernel.CloseHandle(handle)
        return None

    session = wintypes.DWORD()
    if not kernel.ProcessIdToSessionId(os.getpid(), ctypes.byref(session)):
        raise ctypes.WinError(ctypes.get_last_error())
    proc = psutil.Process()
    chain = []
    for p in [proc, *proc.parents()]:
        try:
            chain.append(
                {
                    "pid": p.pid,
                    "ppid": p.ppid(),
                    "name": p.name(),
                    "in_job": job_membership(p.pid),
                    "created_unix": p.create_time(),
                }
            )
        except psutil.NoSuchProcess:
            break
    return {
        "observed_at": now(),
        "title": title.value,
        "hwnd": hwnd,
        "visible": bool(hwnd and user.IsWindowVisible(hwnd)),
        "session_id": session.value,
        "desktop_session": kernel.WTSGetActiveConsoleSessionId(),
        "current_process_in_job": bool(in_job),
        "ancestors": chain,
        "worktree": str(roots.code),
        "python": sys.executable,
    }


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"probe", "launch"}:
        raise SystemExit("Usage: python -m issue10.console [probe|launch]")
    roots = Roots.create()
    probe = sys.argv[1] == "probe"
    evidence = console_evidence(roots)
    write_json(roots.out / ("console_probe.json" if probe else "console_launch.json"), evidence)
    if probe:
        print("Issue 10 console independence probe completed.", flush=True)
        return 0
    seal = read_json(roots.report / "launch_lock.json")
    plan = roots.report / "run_plan.json"
    if seal["task_revision"] != 1 or sha(plan) != seal["plan_sha256"]:
        raise RuntimeError("Issue 10 Stage 0 run_plan differs from sealed launch_lock")
    if evidence["title"] != TITLE:
        raise RuntimeError(f"Unexpected console title: {evidence['title']!r}")
    if os.environ.get("CIRM_ISSUE10_EXPLORER_LAUNCH") == "1":
        pairs = list(zip(evidence["ancestors"], evidence["ancestors"][1:]))
        explorer_hosted = any(
            a["name"].lower() == "conhost.exe" and a["in_job"] is False and b["name"].lower() == "explorer.exe"
            for a, b in pairs
        )
        if not (explorer_hosted and evidence["visible"] and evidence["session_id"] == evidence["desktop_session"]):
            raise RuntimeError("Independent interactive Explorer console could not be verified")
    os.environ["CIRM_ISSUE10_PLAN_SHA256"] = seal["plan_sha256"]
    return subprocess.call([sys.executable, "-B", "-u", "-m", "issue10.runner", "queue"], cwd=roots.code)


if __name__ == "__main__":
    raise SystemExit(main())
