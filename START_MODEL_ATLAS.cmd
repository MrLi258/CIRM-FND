@echo off
cd /d "%~dp0"
echo CIRM model atlas - http://127.0.0.1:8876
echo Keep this window open for automatic code tracking.
"%~dp0.venv\Scripts\python.exe" -B "%~dp0scripts\serve_model_atlas.py" --open-browser
pause
