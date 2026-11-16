@echo off
cd /d "%~dp0"
start "CIRM-FND Seen-Domain Training" powershell.exe -NoProfile -NoExit -ExecutionPolicy Bypass -File "%~dp0scripts\start_cirm_seen.ps1"
