# Read-only visible log mirror. Closing this window does not stop the worker.
$ErrorActionPreference = 'Stop'
$IssueCode = Split-Path -Parent $PSScriptRoot
$IssueStatusPath = Join-Path $IssueCode 'reports/issue-3/console_status.json'
$IssueConsoleState = Get-Content -Raw -LiteralPath $IssueStatusPath | ConvertFrom-Json
$Host.UI.RawUI.WindowTitle = 'CIRM-FND Issue 3 - Live Training Log'
Write-Host ('Read-only log mirror. Driver PID: ' + $IssueConsoleState.pid)
Write-Host ('Execution code: ' + $IssueConsoleState.execution_code_ref)
Write-Host ('Log: ' + $IssueConsoleState.log_path)
Get-Content -LiteralPath $IssueConsoleState.log_path -Tail 30 -Wait
