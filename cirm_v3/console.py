"""Independent visible Windows console wrapper for Issue #19 Bilingual finite queue (QuickEdit disabled)."""

from __future__ import annotations

import os

from issue10.console import console_evidence
import ctypes
from ctypes import wintypes
from . import stage_roots
from issue10.status_io import read_json, sha, write_json

TITLE = "CIRM-FND Issue 19 - Step 2 Bilingual 51-Run"


def main() -> int:
    roots = stage_roots()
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
    if (roots.out / "gpu_ledger.json").exists() and os.environ.get("CIRM_ISSUE19_RECOVERY") != "verified":
        raise RuntimeError("Launch already recorded")
    write_json(roots.out / "console_launch.json", evidence)

    seal = read_json(roots.report / "launch_lock.json")
    plan = roots.report / "run_plan.json"
    if seal["task_revision"] != 1 or sha(plan) != seal["plan_sha256"]:
        raise RuntimeError("Issue 19 Bilingual run_plan differs from sealed launch_lock")
    if evidence["title"] != TITLE:
        raise RuntimeError(f"Unexpected Bilingual console title: {evidence['title']!r}")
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
            raise RuntimeError("Independent interactive Explorer console for Bilingual could not be verified")
    os.environ["CIRM_ISSUE19_PLAN_SHA256"] = seal["plan_sha256"]
    from .runner import run_queue

    return run_queue()


if __name__ == "__main__":
    raise SystemExit(main())
