$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
$Host.UI.RawUI.WindowTitle = 'CIRM-FND Issue 15 - Step 1 Weibo21 36-Run Ablation'
$python = 'D:\course_files\mentor_group\graduate_paper\experiments\.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HOME = Join-Path $root 'outputs\issue-15\cache\hf'
$env:TORCH_HOME = Join-Path $root 'outputs\issue-15\cache\torch'
$env:WANDB_MODE = 'disabled'
$env:WANDB_DISABLED = 'true'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = $root
$env:PYTHONIOENCODING = 'utf-8'
& $python -B -m issue15.console
if ($LASTEXITCODE -ne 0) { Write-Host "Queue exit code $LASTEXITCODE - check status and worker logs" }
Read-Host 'Queue stopped. Press Enter to close'
