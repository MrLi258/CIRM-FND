param([int]$HandoffRunner = 0, [switch]$AllSeeds)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$Host.UI.RawUI.WindowTitle = 'RoBERTa Full-Text Fine-Tuning - Independent Training'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$progressFile = Join-Path $root 'reports/finetune_fulltext_20261113/progress.json'
$displayProgress = if ($AllSeeds) { $progressFile } else { Join-Path $root 'reports/finetune_fulltext_20261113/progress_seed2021.json' }
$runRoot = Join-Path $root 'outputs/finetune_fulltext_v1'
$python = Join-Path $root '.venv/Scripts/python.exe'

function Read-Json([string]$Path) {
    $stream = $null
    $reader = $null
    try {
        $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
        $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
        $reader = [IO.StreamReader]::new($stream)
        $reader.ReadToEnd() | ConvertFrom-Json
    } catch { $null } finally {
        if ($reader) { $reader.Dispose() }
        elseif ($stream) { $stream.Dispose() }
    }
}

function Show-Progress {
    $p = Read-Json $displayProgress
    if (!$p) { return }
    $message = "[$(Get-Date -Format 'HH:mm:ss')] $($p.state): $($p.completed)/$($p.total) complete"
    if ($p.active_job) {
        $message += " | $($p.active_job)"
        if ($p.active_batch_size -gt 32) {
            $message += " | B$($p.active_batch_size)"
            $profile = if ($p.active_output_profile) { $p.active_output_profile } else { 'finetune_fulltext_large_batch_v1' }
            $dir = Join-Path $root "outputs/$profile/$($p.active_job)"
        } else {
            $dir = Join-Path $runRoot $p.active_job
        }
        $worker = Read-Json (Join-Path $dir 'worker.json')
        $live = Read-Json (Join-Path $dir 'live.json')
        if ($worker.command -eq 'evaluate-job') {
            $message += ' | checkpoint reload and target evaluation'
        } elseif ($live) {
            $epochStep = 1 + (($live.phase_step - 1) % $live.steps_per_epoch)
            $epoch = 1 + [int][math]::Floor(($live.phase_step - 1) / $live.steps_per_epoch)
            $message += " | $($live.stage), epoch ${epoch}, step $epochStep/$($live.steps_per_epoch)"
        }
    }
    Write-Host $message
}

function Get-VerifiedRunner([int]$ProcessId) {
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId"
    if ($proc -and $proc.CommandLine -match '(?i)\s-m\s+finetune_fulltext\s+execute(?:\s|$)' -and
        $proc.Name -eq 'python.exe') { return $proc }
}

function Move-FromBackground([int]$OldRunner) {
    Write-Host 'Monitoring the current training job. This terminal will take over as soon as an epoch checkpoint is saved.'
    while ($true) {
        $old = Get-VerifiedRunner $OldRunner
        if (!$old) { return }
        $p = Read-Json $progressFile
        if ($p.pid -ne $OldRunner -or $p.state -ne 'running' -or !$p.active_job) {
            Start-Sleep -Seconds 2
            continue
        }
        if ($p.active_job -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Unexpected active job identifier' }
        $dir = Join-Path $runRoot $p.active_job
        $worker = Read-Json (Join-Path $dir 'worker.json')
        if ($worker.command -eq 'train-job') {
            $checkpoint = Get-Item -LiteralPath (Join-Path $dir 'last.pt') -ErrorAction SilentlyContinue
            if ($checkpoint -and $checkpoint.Length -gt 0) {
                $actual = Get-CimInstance Win32_Process -Filter "ProcessId = $($worker.pid)"
                $jobName = [regex]::Escape([string]$p.active_job)
                $workerPattern = "(?i)\s-m\s+finetune_fulltext\s+train-job\s+$jobName(?:\s|$)"
                $latest = Read-Json $progressFile
                if ($actual -and $actual.ParentProcessId -eq $OldRunner -and $actual.CommandLine -match $workerPattern -and
                    $latest.pid -eq $OldRunner -and $latest.active_job -eq $p.active_job) {
                    Write-Host "Epoch checkpoint found: $($checkpoint.FullName)"
                    Stop-Process -Id $OldRunner -ErrorAction SilentlyContinue
                    $stillWorker = Get-CimInstance Win32_Process -Filter "ProcessId = $($worker.pid)"
                    if ($stillWorker -and $stillWorker.CommandLine -match $workerPattern) {
                        Stop-Process -Id $worker.pid -ErrorAction SilentlyContinue
                        Wait-Process -Id $worker.pid -Timeout 15 -ErrorAction SilentlyContinue
                    }
                    Wait-Process -Id $OldRunner -Timeout 15 -ErrorAction SilentlyContinue
                    return
                }
            }
        }
        Show-Progress
        Start-Sleep -Seconds 10
    }
}

Write-Host 'RoBERTa fine-tuning with full document text. This window runs independently of Codex.'
Write-Host "Progress file: $displayProgress"
try {
    if ($HandoffRunner) { Move-FromBackground $HandoffRunner }
    Write-Host 'Starting or resuming the training queue in this terminal...'
    if ($AllSeeds) {
        $arguments = @('-u','-m','finetune_fulltext','execute')
    } else {
        Write-Host 'Seed 2021 only: full CIRM-FND, then ablations, then baselines.'
        $arguments = @('-u','scripts/run_finetune_fulltext_seed2021.py')
    }
    $runner = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -NoNewWindow -PassThru
    while (!$runner.WaitForExit(10000)) { Show-Progress }
    Show-Progress
    Write-Host "Runner exit code: $($runner.ExitCode)"
} catch {
    Write-Host $_ -ForegroundColor Red
    throw
}
