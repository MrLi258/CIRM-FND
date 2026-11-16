param([int]$RunnerId, [string]$JobId, [string]$ReportDir, [switch]$MemoryBoth, [switch]$BatchBoth, [switch]$BatchCeiling, [switch]$MermaidGate)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$Host.UI.RawUI.WindowTitle = 'RoBERTa Full-Text - Speed Test and Independent Training'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$python = Join-Path $root '.venv/Scripts/python.exe'
$progressFile = Join-Path $root 'reports/finetune_fulltext_20261113/progress.json'
if ($JobId -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Invalid job ID' }
$dir = Join-Path $root "outputs/finetune_fulltext_v1/$JobId"
$report = Join-Path $root $ReportDir
New-Item -ItemType Directory -Path $report -Force | Out-Null
$state = Join-Path $report 'maintenance.json'

function Update-State([string]$Name, [string]$Detail) {
    $data = @{state=$Name; detail=$Detail; updated_utc=[DateTime]::UtcNow.ToString('o'); job=$JobId; console_pid=$PID}
    $data | ConvertTo-Json | Set-Content -LiteralPath "$state.tmp" -Encoding UTF8
    Move-Item -LiteralPath "$state.tmp" -Destination $state -Force
    Write-Host "$Name - $Detail"
}

function Read-Json([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        try { Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json } catch { $null }
    }
}

function Get-CheckpointHash([string]$Path) {
    $stream = [IO.File]::OpenRead($Path)
    $digest = [Security.Cryptography.SHA256]::Create()
    try { [BitConverter]::ToString($digest.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
    finally { $stream.Dispose(); $digest.Dispose() }
}

$workerPattern = '(?i)\s-m\s+finetune_fulltext\s+train-job\s+' + [regex]::Escape($JobId) + '(?:\s|$)'
$workerPattern = if ($MermaidGate) { '(?i)(\s-m\s+finetune_fulltext\s+|run_fulltext_retry_worker\.py"?\s+)train-job\s+' + [regex]::Escape($JobId) + '(?:\s|$)' } else { $workerPattern }
$checkpoint = Join-Path $dir 'last.pt'
$paused = $false
$checkpointChanged = $false
$original = $null
try {
    Update-State 'waiting_for_checkpoint' 'Waiting for the running epoch to finish; training continues in the original terminal.'
    $deadline = (Get-Date).AddMinutes(25)
    $initialSave = Get-Item -LiteralPath $checkpoint -ErrorAction SilentlyContinue
    while ((Get-Date) -lt $deadline) {
        $p = Read-Json $progressFile
        $w = Read-Json (Join-Path $dir 'worker.json')
        if (!$p -or $p.pid -ne $RunnerId -or $p.active_job -ne $JobId -or $p.state -ne 'running' -or $w.command -ne 'train-job') {
            throw 'The formal runner/job changed before maintenance. Left it running.'
        }
        $save = Get-Item -LiteralPath $checkpoint -ErrorAction SilentlyContinue
        if ($save -and $save.Length -gt 500MB -and (!($MemoryBoth -or $BatchBoth -or $BatchCeiling -or $MermaidGate) -or !$initialSave -or $save.LastWriteTimeUtc -gt $initialSave.LastWriteTimeUtc)) { break }
        Start-Sleep -Seconds 2
    }
    if (!$save -or $save.Length -le 500MB -or (($MemoryBoth -or $BatchBoth -or $BatchCeiling -or $MermaidGate) -and $initialSave -and $save.LastWriteTimeUtc -le $initialSave.LastWriteTimeUtc)) {
        throw 'No new complete epoch checkpoint; training was not interrupted.'
    }
    $old = Get-CimInstance Win32_Process -Filter "ProcessId = $RunnerId"
    $child = Get-CimInstance Win32_Process -Filter "ProcessId = $($w.pid)"
    if (!$old -or $old.CommandLine -notmatch '(?i)(\s-m\s+finetune_fulltext\s+execute(?:\s|$)|run_finetune_fulltext_seed2021\.py)' -or
        !$child -or $child.ParentProcessId -ne $RunnerId -or $child.CommandLine -notmatch $workerPattern) {
        throw 'Could not verify the exact training processes. Training was not interrupted.'
    }
    # The Windows venv launcher creates a second python.exe that owns CUDA.
    $trainChildren = @(Get-CimInstance Win32_Process -Filter "ParentProcessId = $($w.pid)" |
        Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match $workerPattern })
    Stop-Process -Id $RunnerId -ErrorAction Stop
    $paused = $true
    foreach ($runtime in $trainChildren) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($runtime.ProcessId)"
        if ($process -and $process.ParentProcessId -eq $w.pid -and $process.CommandLine -match $workerPattern) {
            Stop-Process -Id $process.ProcessId -ErrorAction SilentlyContinue
        }
    }
    $child = Get-CimInstance Win32_Process -Filter "ProcessId = $($w.pid)"
    if ($child -and $child.CommandLine -match $workerPattern) {
        Stop-Process -Id $w.pid -ErrorAction SilentlyContinue
    }
    $stopping = @($RunnerId, $w.pid) + @($trainChildren | ForEach-Object ProcessId)
    $wait = (Get-Date).AddSeconds(12)
    while (@(Get-Process -Id $stopping -ErrorAction SilentlyContinue).Count -gt 0) {
        if ((Get-Date) -gt $wait) { throw 'The formal worker did not release the GPU in time.' }
        Start-Sleep -Milliseconds 400
    }
    $original = Get-CheckpointHash $checkpoint
    Update-State 'benchmarking' "Epoch checkpoint saved and hashed: $original. Benchmark only reads it."
    if ($MermaidGate) {
        & $python -u (Join-Path $root 'scripts/benchmark_mermaid_gate_memory.py') 2>&1 |
            Tee-Object -FilePath (Join-Path $report 'benchmark.log')
    } elseif ($BatchCeiling) {
        & $python -u (Join-Path $root 'scripts/benchmark_fulltext_batch.py') --ceiling --output $report 2>&1 |
            Tee-Object -FilePath (Join-Path $report 'benchmark.log')
        if ($LASTEXITCODE -eq 0) {
            & $python -u (Join-Path $root 'scripts/fulltext_batch_ceiling_queue.py') --select $report
        }
    } elseif ($BatchBoth) {
        & $python -u (Join-Path $root 'scripts/benchmark_fulltext_batch.py') --output $report 2>&1 |
            Tee-Object -FilePath (Join-Path $report 'benchmark.log')
        if ($LASTEXITCODE -eq 0) {
            & $python -u (Join-Path $root 'scripts/fulltext_batch_queue.py') --select $report
        }
    } elseif ($MemoryBoth) {
        & $python -u (Join-Path $root 'scripts/benchmark_fulltext_speed.py') --memory --job $JobId --output (Join-Path $report 'weibo21') 2>&1 |
            Tee-Object -FilePath (Join-Path $report 'benchmark.log')
        & $python -u (Join-Path $root 'scripts/benchmark_fulltext_speed.py') --memory --job '028_en3_cirm_fnd_covid_2022' --output (Join-Path $report 'en3') 2>&1 |
            Tee-Object -FilePath (Join-Path $report 'benchmark.log') -Append
        & $python -u (Join-Path $root 'scripts/select_fulltext_memory_policy.py') --report $report
    } else {
        & $python -u (Join-Path $root 'scripts/benchmark_fulltext_speed.py') --job $JobId --output $report 2>&1 |
            Tee-Object -FilePath (Join-Path $report 'benchmark.log')
    }
    $rc = $LASTEXITCODE
    Update-State 'benchmark_finished' "Benchmark exit code: $rc. Checking the checkpoint and resuming the original settings."
} catch {
    $_ | Out-String | Add-Content -LiteralPath (Join-Path $report 'maintenance_errors.log')
    Write-Host $_ -ForegroundColor Red
} finally {
    if ($paused) {
        if ($original) {
            $checkpointChanged = (Get-CheckpointHash $checkpoint) -ne $original
        }
        if ($checkpointChanged) {
            Update-State 'checkpoint_changed' 'Formal checkpoint bytes changed; automatic resume withheld.'
        } else {
            Update-State 'resuming_original' "Formal checkpoint SHA256: $original. Resuming the formal queue."
            & (Join-Path $root 'scripts/start_finetune_fulltext_console.ps1')
        }
    }
}
