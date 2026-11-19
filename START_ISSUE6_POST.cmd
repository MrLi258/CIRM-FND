@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="--host" goto hosted
powershell.exe -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0tools\start_post_console.ps1"
exit /b %ERRORLEVEL%
:hosted
title CIRM-FND Issue 6 - diagnostics and evaluation
powershell.exe -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0tools\start_post_console.ps1" -Inside
set "ISSUE6_POST_RESULT=%ERRORLEVEL%"
echo.
echo Issue 6 postprocessing queue exit code %ISSUE6_POST_RESULT%. Press any key to close.
pause >nul
exit /b %ISSUE6_POST_RESULT%
