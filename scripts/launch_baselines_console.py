"""Launch an independent visible Windows console, outside the caller's job object."""
import json, subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
proc=subprocess.Popen(['powershell.exe','-NoProfile','-NoExit','-ExecutionPolicy','Bypass','-File',str(root/'scripts/start_baselines_full.ps1')],cwd=root,creationflags=subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_BREAKAWAY_FROM_JOB,close_fds=True)
(root/'reports/baselines_full_20261110/launcher.json').write_text(json.dumps(dict(console_pid=proc.pid,creation_flags=['CREATE_NEW_CONSOLE','CREATE_BREAKAWAY_FROM_JOB']),indent=2))
print('Visible independent console PID:',proc.pid)
