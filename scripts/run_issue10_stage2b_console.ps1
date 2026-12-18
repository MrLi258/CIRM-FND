$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
$Host.UI.RawUI.WindowTitle = 'CIRM-FND Issue 10 - Stage 2B G1 G2 training'
$python = (Resolve-Path (Join-Path $root '..\..\experiments\.venv\Scripts\python.exe')).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HOME = Join-Path $root 'outputs\issue-10\cache\hf'
$env:TORCH_HOME = Join-Path $root 'outputs\issue-10\cache\torch'
$env:WANDB_MODE = 'disabled'
$env:WANDB_DISABLED = 'true'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = $root
$env:PYTHONIOENCODING = 'utf-8'
& $python -B -m issue10.stage2b_console
if ($LASTEXITCODE -ne 0) { Write-Host "Queue exit code $LASTEXITCODE - check status and worker logs" }
Read-Host 'Queue stopped. Press Enter to close'
