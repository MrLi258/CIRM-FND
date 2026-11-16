$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$Host.UI.RawUI.WindowTitle = 'Baseline Training - 297 runs - 3 workers - Offline'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
Write-Host '9 DG baselines | 297 new runs + 27 reused PlainMoE runs | 3 workers' -ForegroundColor Cyan
Write-Host 'Offline local training. This window runs independently of Codex.' -ForegroundColor Green
Write-Host 'Keep this training window open and the computer powered on.'
Write-Host 'Restart START_BASELINES_FULL.cmd to resume saved checkpoints.'
Write-Host 'Report: reports/baselines_full_20261110/EXPERIMENT_REPORT.md'
& "$projectRoot\.venv\Scripts\python.exe" -u "$projectRoot\scripts\run_baseline_parallel.py"
Write-Host "Runner exited: $LASTEXITCODE. See progress.json and console.log." -ForegroundColor Cyan
