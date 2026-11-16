$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$Host.UI.RawUI.WindowTitle = 'CIRM-FND Full Experiment - 306 runs'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
Write-Host 'CIRM-FND: 36 full-model runs + 270 ablation/control runs' -ForegroundColor Cyan
Write-Host 'This local process continues independently of the Codex chat.' -ForegroundColor Green
Write-Host 'Resume by running START_CIRM_FULL.cmd again. Do not launch a second trainer.'
Write-Host 'Report: reports/cirm_full_20261109/EXPERIMENT_REPORT.md'
& "$projectRoot\.venv\Scripts\python.exe" -u "$projectRoot\scripts\run_cirm_campaign.py" --execute
$runExitCode = $LASTEXITCODE
Write-Host "Campaign process exited: $runExitCode. See the report and console.log." -ForegroundColor Cyan
