$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$Host.UI.RawUI.WindowTitle = 'CIRM-FND Seen-Domain Training - 6 runs - Offline'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
Write-Host 'Weibo21 and En-3 | 3 seeds per dataset | 2 CUDA workers'
Write-Host 'Offline, independent of Codex. Resume: START_CIRM_SEEN.cmd'
Write-Host 'Progress: reports/cirm_seen_20261113/progress.json'
& "$projectRoot\.venv\Scripts\python.exe" -u "$projectRoot\scripts\run_cirm_seen_campaign.py" --execute
Write-Host "Runner exited: $LASTEXITCODE. See the report and logs."
