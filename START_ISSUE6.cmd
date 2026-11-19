@echo off
setlocal
if "%~1"=="--from-explorer" set "CIRM_ISSUE6_EXPLORER_LAUNCH=1"
cd /d "%~dp0"
title CIRM-FND Issue 6 - source training
powershell.exe -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\run_issue6_console.ps1"
set "ISSUE6_RESULT=%ERRORLEVEL%"
echo.
echo Issue 6 queue exit code %ISSUE6_RESULT%. Press any key to close.
pause >nul
exit /b %ISSUE6_RESULT%
