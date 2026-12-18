param([switch]$VerifyConsole)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
$title = 'CIRM-FND Issue 10 - Stage 0 training'
if ($VerifyConsole) { $title = 'CIRM-FND Issue 10 - independence test' }
$Host.UI.RawUI.WindowTitle = $title
$python = (Resolve-Path (Join-Path $root '..\experiments\.venv\Scripts\python.exe')).Path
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
& $python -B -m issue10.console $(if ($VerifyConsole) { 'probe' } else { 'launch' })
exit $LASTEXITCODE
