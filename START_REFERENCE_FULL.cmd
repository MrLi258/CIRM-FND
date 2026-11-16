@echo off
cd /d "%~dp0"
start "FND Reference Training" powershell.exe -NoProfile -NoExit -ExecutionPolicy Bypass -File "%~dp0scripts\start_reference_full.ps1"
