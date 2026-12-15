param([switch]$VerifyConsole)
# Explorer starts the real console outside this caller's process tree and Job Object.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$conhost = Join-Path $env:SystemRoot 'System32\conhost.exe'
if ($VerifyConsole) {
    $ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $script = Join-Path $root 'scripts\run_issue10_console.ps1'
    $line = '"{0}" -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -File "{1}" -VerifyConsole' -f $ps, $script
} else {
    $cmd = Join-Path $env:SystemRoot 'System32\cmd.exe'
    $entry = Join-Path $root 'START_ISSUE10.cmd'
    $line = '"{0}" /d /s /c ""{1}" --from-explorer"' -f $cmd, $entry
}
$shell = New-Object -ComObject Shell.Application
$window = $shell.Windows() | Where-Object { [IO.Path]::GetFileName($_.FullName) -ieq 'explorer.exe' } | Select-Object -First 1
if (-not $window) { throw 'No interactive Explorer shell is available.' }
$window.Document.Application.ShellExecute($conhost, $line, $root, 'open', 1)
