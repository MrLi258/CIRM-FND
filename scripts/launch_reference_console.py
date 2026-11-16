"""Launch the visible reference trainer outside the caller's job object."""
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
proc = subprocess.Popen(
    ["powershell.exe", "-NoProfile", "-NoExit", "-ExecutionPolicy", "Bypass",
     "-File", str(root / "scripts/start_reference_full.ps1")],
    cwd=root, creationflags=subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_BREAKAWAY_FROM_JOB,
    close_fds=True,
)
path = root / "reports/reference_full_20261112/launcher.json"
path.write_text(json.dumps({"console_pid": proc.pid, "detached": True}), encoding="utf-8")
print(f"Visible independent console PID: {proc.pid}")
