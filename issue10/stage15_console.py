"""Independent visible Windows console wrapper for Issue #10 Stage 1.5 finite queue (QuickEdit disabled)."""
from __future__ import annotations

import os
import subprocess
import sys

from .console import console_evidence
from .stage1_console import disable_windows_quick_edit
from .stage15_runner import stage15_roots
from .status_io import read_json, sha, write_json

TITLE = "CIRM-FND Issue 10 - Stage 1.5 LLRD-LoRA-MoE training"


def main() -> int:
    roots = stage15_roots()
    roots.out.mkdir(parents=True, exist_ok=True)
    qe_disabled = disable_windows_quick_edit()
    evidence = console_evidence(roots)
    evidence["quick_edit_disabled"] = qe_disabled
    write_json(roots.out / "console_launch.json", evidence)

    seal = read_json(roots.report / "launch_lock.json")
    plan = roots.report / "run_plan.json"
    if seal["task_revision"] != 3 or sha(plan) != seal["plan_sha256"]:
        raise RuntimeError("Issue 10 Stage 1.5 run_plan differs from sealed launch_lock")
    if evidence["title"] != TITLE:
        raise RuntimeError(f"Unexpected Stage 1.5 console title: {evidence['title']!r}")
    if os.environ.get("CIRM_ISSUE10_EXPLORER_LAUNCH") == "1":
        pairs = list(zip(evidence["ancestors"], evidence["ancestors"][1:]))
        explorer_hosted = any(
            a["name"].lower() == "conhost.exe" and a["in_job"] is False and b["name"].lower() == "explorer.exe"
            for a, b in pairs
        )
        if not (explorer_hosted and evidence["visible"] and evidence["session_id"] == evidence["desktop_session"]):
            raise RuntimeError("Independent interactive Explorer console for Stage 1.5 could not be verified")
    os.environ["CIRM_ISSUE10_STAGE15_PLAN_SHA256"] = seal["plan_sha256"]
    return subprocess.call([sys.executable, "-B", "-u", "-m", "issue10.stage15_runner", "queue"], cwd=roots.code)


if __name__ == "__main__":
    raise SystemExit(main())
