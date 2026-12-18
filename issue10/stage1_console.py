"""Independent visible Windows console wrapper for Issue #10 Stage 1 finite queue."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from ctypes import wintypes

from .console import console_evidence
from .stage1_runner import stage1_roots
from .status_io import read_json, sha, write_json

TITLE = "CIRM-FND Issue 10 - Stage 1 LoRA-MoE training"


def disable_windows_quick_edit() -> bool:
    """Disable Windows Console QuickEdit Mode so accidental mouse clicks never pause stdout."""
    if os.name != "nt":
        return False
    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        h_in = kernel.GetStdHandle(-10)  # STD_INPUT_HANDLE
        if not h_in or h_in == -1:
            return False
        mode = wintypes.DWORD()
        if not kernel.GetConsoleMode(h_in, ctypes.byref(mode)):
            return False
        enable_quick_edit = 0x0040
        enable_extended_flags = 0x0080
        new_mode = (mode.value & ~enable_quick_edit) | enable_extended_flags
        return bool(kernel.SetConsoleMode(h_in, new_mode))
    except Exception:
        return False


def main() -> int:
    roots = stage1_roots()
    roots.out.mkdir(parents=True, exist_ok=True)
    qe_disabled = disable_windows_quick_edit()
    evidence = console_evidence(roots)
    evidence["quick_edit_disabled"] = qe_disabled
    write_json(roots.out / "console_launch.json", evidence)

    seal = read_json(roots.report / "launch_lock.json")
    plan = roots.report / "run_plan.json"
    if seal["task_revision"] != 2 or sha(plan) != seal["plan_sha256"]:
        raise RuntimeError("Issue 10 Stage 1 run_plan differs from sealed launch_lock")
    if evidence["title"] != TITLE:
        raise RuntimeError(f"Unexpected Stage 1 console title: {evidence['title']!r}")
    if os.environ.get("CIRM_ISSUE10_EXPLORER_LAUNCH") == "1":
        pairs = list(zip(evidence["ancestors"], evidence["ancestors"][1:]))
        explorer_hosted = any(
            a["name"].lower() == "conhost.exe" and a["in_job"] is False and b["name"].lower() == "explorer.exe"
            for a, b in pairs
        )
        if not (explorer_hosted and evidence["visible"] and evidence["session_id"] == evidence["desktop_session"]):
            raise RuntimeError("Independent interactive Explorer console for Stage 1 could not be verified")
    os.environ["CIRM_ISSUE10_STAGE1_PLAN_SHA256"] = seal["plan_sha256"]
    return subprocess.call([sys.executable, "-B", "-u", "-m", "issue10.stage1_runner", "queue"], cwd=roots.code)


if __name__ == "__main__":
    raise SystemExit(main())
