$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$Host.UI.RawUI.WindowTitle = 'MDFEND and M3FEND Reference Training - 6 runs - Offline'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
Write-Host 'MDFEND (Weibo21) and M3FEND (En-3) | 3 seeds each | CUDA'
Write-Host 'Offline and independent of Codex. Keep this window and computer on.'
Write-Host 'Progress: reports/reference_full_20261112/progress.json'
& "$projectRoot\.venv\Scripts\python.exe" -u "$projectRoot\scripts\run_reference_campaign.py" --execute
Write-Host "Runner exited: $LASTEXITCODE. See the experiment report."
