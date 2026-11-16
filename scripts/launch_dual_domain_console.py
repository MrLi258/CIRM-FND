"""Open the local experiment queue in its own visible Windows console."""
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
proc = subprocess.Popen(
    ["powershell.exe", "-NoProfile", "-NoExit", "-ExecutionPolicy", "Bypass",
     "-File", str(root / "scripts/start_dual_domain.ps1")],
    cwd=root, creationflags=subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_BREAKAWAY_FROM_JOB,
    close_fds=True,
)
(root / "reports/dual_domain_20261112/launcher.json").write_text(
    json.dumps({"console_pid": proc.pid, "detached": True}), encoding="utf-8")
print(f"Visible independent console PID: {proc.pid}")
