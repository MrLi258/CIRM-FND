param([switch]$Inside)
if (-not $Inside) {
# Explorer starts the real FineFake console outside this caller's process tree and Job Object.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$conhost = Join-Path $env:SystemRoot 'System32\conhost.exe'
$ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$entry = Join-Path $PSScriptRoot 'launch_finefake_completion_console.ps1'
$line = '"{0}" -NoProfile -ExecutionPolicy Bypass -File "{1}" -Inside' -f $ps, $entry

$shell = New-Object -ComObject Shell.Application
$window = $shell.Windows() | Where-Object { [IO.Path]::GetFileName($_.FullName) -ieq 'explorer.exe' } | Select-Object -First 1
if (-not $window) {
    $swType = [Type]::GetTypeFromCLSID([Guid]'9BA05972-F6A8-11CF-A442-00A0C90A8F39')
    $shellWins = [Activator]::CreateInstance($swType)
    $deskHwnd = 0
    $window = $shellWins.FindWindowSW(0, $null, 8, [ref]$deskHwnd, 1)
}
if (-not $window) { throw 'No interactive Explorer shell is available.' }
$window.Document.Application.ShellExecute($conhost, $line, $root, 'open', 1)

return
}
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
$Host.UI.RawUI.WindowTitle = 'CIRM-FND Issue 22 - FineFake Completion 72-Run'
$python = 'D:\course_files\mentor_group\graduate_paper\experiments\.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HOME = Join-Path $root 'outputs\issue-22\cache\hf'
$env:TORCH_HOME = Join-Path $root 'outputs\issue-22\cache\torch'
$env:WANDB_MODE = 'disabled'
$env:WANDB_DISABLED = 'true'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = $root
$env:PYTHONIOENCODING = 'utf-8'
& $python -B -m finefake_completion.console
if ($LASTEXITCODE -ne 0) { Write-Host "Queue exit code $LASTEXITCODE - check status and worker logs" }
Read-Host 'Queue stopped. Press Enter to close'
