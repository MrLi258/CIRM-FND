$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$Host.UI.RawUI.WindowTitle = 'Seen and Unseen Domain Baselines - 90 runs - Offline'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
Write-Host '90 new jobs: 54 seen-domain + 36 unseen-domain adaptations | 2 CUDA workers'
Write-Host 'Independent of Codex. Keep this window and the computer running.'
Write-Host 'Resume: START_DUAL_DOMAIN.cmd'
Write-Host 'Report: reports/dual_domain_20261112/EXPERIMENT_REPORT.md'
& "$projectRoot\.venv\Scripts\python.exe" -u "$projectRoot\scripts\run_dual_domain_campaign.py" --execute
Write-Host "Runner exited: $LASTEXITCODE. See the progress file and logs."
