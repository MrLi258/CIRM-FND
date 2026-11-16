@echo off
cd /d "%~dp0"
start "Baseline Training" powershell.exe -NoProfile -NoExit -ExecutionPolicy Bypass -File "%~dp0scripts\start_baselines_full.ps1"
