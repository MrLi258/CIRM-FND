# Explorer starts the real Stage 2C console outside this caller's process tree and Job Object.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$conhost = Join-Path $env:SystemRoot 'System32\conhost.exe'
$ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$entry = Join-Path $PSScriptRoot 'run_issue10_stage2c_console.ps1'
$line = '"{0}" -NoProfile -ExecutionPolicy Bypass -File "{1}"' -f $ps, $entry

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
