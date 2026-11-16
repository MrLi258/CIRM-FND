@echo off
cd /d "%~dp0"
start "Seen and Unseen Domain Baselines" powershell.exe -NoProfile -NoExit -ExecutionPolicy Bypass -File "%~dp0scripts\start_dual_domain.ps1"
