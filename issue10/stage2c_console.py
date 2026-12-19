"""Independent visible Windows console wrapper for Issue #10 Stage 2C finite queue (QuickEdit disabled)."""

from __future__ import annotations

import os
import subprocess
import sys

from .console import console_evidence
import ctypes
from ctypes import wintypes
from .stage2c_runner import stage2c_roots
from .status_io import read_json, sha, write_json

TITLE = "CIRM-FND Issue 10 - Stage 2C G1 training"


def main() -> int:
    roots = stage2c_roots()
    roots.out.mkdir(parents=True, exist_ok=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetStdHandle.restype = wintypes.HANDLE
    handle = wintypes.HANDLE(kernel.GetStdHandle(-10))
    mode = wintypes.DWORD()
    if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
        raise ctypes.WinError(ctypes.get_last_error())
    before = mode.value
    if not kernel.SetConsoleMode(handle, (before | 0x80) & ~0x40):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.GetConsoleMode(handle, ctypes.byref(mode)) or mode.value & 0x40:
        raise RuntimeError("QuickEdit still active")
    evidence = console_evidence(roots)
    evidence.update(quick_edit_disabled=True, mode_before=before, mode_after=mode.value)
    write_json(roots.out / "console_launch.json", evidence)

    seal = read_json(roots.report / "launch_lock.json")
    plan = roots.report / "run_plan.json"
    if seal["task_revision"] != 6 or sha(plan) != seal["plan_sha256"]:
        raise RuntimeError("Issue 10 Stage 2C run_plan differs from sealed launch_lock")
    if evidence["title"] != TITLE:
        raise RuntimeError(f"Unexpected Stage 2C console title: {evidence['title']!r}")
    if not evidence["ancestors"]:
        raise RuntimeError("Missing ancestry")
    else:
        pairs = list(zip(evidence["ancestors"], evidence["ancestors"][1:]))
        explorer_hosted = any(
            a["name"].lower() == "conhost.exe"
            and a["in_job"] is False
            and b["name"].lower() == "explorer.exe"
            for a, b in pairs
        )
        if not (
            explorer_hosted and evidence["visible"] and evidence["session_id"] == evidence["desktop_session"]
        ):
            raise RuntimeError("Independent interactive Explorer console for Stage 2C could not be verified")
    os.environ["CIRM_ISSUE10_STAGE2C_PLAN_SHA256"] = seal["plan_sha256"]
    return subprocess.call(
        [sys.executable, "-B", "-u", "-m", "issue10.stage2c_runner", "queue"], cwd=roots.code
    )


if __name__ == "__main__":
    raise SystemExit(main())
