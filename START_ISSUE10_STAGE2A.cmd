@echo off
setlocal
if "%~1"=="--from-explorer" set "CIRM_ISSUE10_EXPLORER_LAUNCH=1"
cd /d "%~dp0"
title CIRM-FND Issue 10 - Stage 2A Frozen-LoRA-MoE training
powershell.exe -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\run_issue10_stage2a_console.ps1"
set "ISSUE10_S2A_RESULT=%ERRORLEVEL%"
echo.
echo Issue 10 Stage 2A queue exit code %ISSUE10_S2A_RESULT%. Press any key to close.
pause >nul
exit /b %ISSUE10_S2A_RESULT%
