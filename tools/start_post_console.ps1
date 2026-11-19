param([switch]$Inside)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Inside) {
    $shell = New-Object -ComObject Shell.Application
    $window = $shell.Windows() | Where-Object { [IO.Path]::GetFileName($_.FullName) -ieq 'explorer.exe' } | Select-Object -First 1
    if (-not $window) { throw 'Interactive Explorer shell unavailable' }
    $conhost = Join-Path $env:SystemRoot 'System32\conhost.exe'
    $cmd = Join-Path $env:SystemRoot 'System32\cmd.exe'
    $entry = Join-Path $root 'START_ISSUE6_POST.cmd'
    $line = '"{0}" /d /s /c ""{1}" --host"' -f $cmd, $entry
    $window.Document.Application.ShellExecute($conhost, $line, $root, 'open', 1)
    exit
}
Set-Location -LiteralPath $root
$Host.UI.RawUI.WindowTitle = 'CIRM-FND Issue 6 - diagnostics and evaluation'
$python = (Resolve-Path (Join-Path $root '..\experiments\.venv\Scripts\python.exe')).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HOME = Join-Path $root 'outputs\issue-6\cache\hf'
$env:TORCH_HOME = Join-Path $root 'outputs\issue-6\cache\torch'
$env:WANDB_MODE = 'disabled'
$env:WANDB_DISABLED = 'true'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = $root
& $python -B -u -m issue6_post.queue queue
exit $LASTEXITCODE
