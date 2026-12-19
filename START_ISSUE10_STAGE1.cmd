@echo off
setlocal
if "%~1"=="--from-explorer" set "CIRM_ISSUE10_EXPLORER_LAUNCH=1"
cd /d "%~dp0"
title CIRM-FND Issue 10 - Stage 1 LoRA-MoE training
powershell.exe -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\run_issue10_stage1_console.ps1"
set "ISSUE10_S1_RESULT=%ERRORLEVEL%"
echo.
echo Issue 10 Stage 1 queue exit code %ISSUE10_S1_RESULT%. Press any key to close.
pause >nul
exit /b %ISSUE10_S1_RESULT%
