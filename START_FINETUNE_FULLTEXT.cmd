@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -NoExit -ExecutionPolicy Bypass -File "%~dp0scripts\start_finetune_fulltext_console.ps1"
exit /b %ERRORLEVEL%
