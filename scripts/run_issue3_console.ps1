param(
    [string]$AssetRoot = 'D:/course_files/mentor_group/graduate_paper/experiments',
    [string]$RunRoot = ''
)

# Finite driver for the already locked Issue 3 plan. This script never changes
# package source, scientific configuration, old queues, or old checkpoints.
# Launch it in a new visible PowerShell terminal after all eight smokes and lock.
$ErrorActionPreference = 'Stop'
$codeRoot = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$AssetRoot = [IO.Path]::GetFullPath($AssetRoot)
if (!$RunRoot) { $RunRoot = Join-Path $codeRoot 'outputs/issue-3' }
$RunRoot = [IO.Path]::GetFullPath($RunRoot)
$reportRoot = Join-Path $codeRoot 'reports/issue-3'
$python = Join-Path $AssetRoot '.venv/Scripts/python.exe'
$statusPath = Join-Path $reportRoot 'console_status.json'
$sessionStamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$consoleDir = Join-Path $reportRoot 'console'
[IO.Directory]::CreateDirectory($consoleDir) | Out-Null
$logPath = Join-Path $consoleDir ($sessionStamp + '.log')
$eventPath = Join-Path $consoleDir ($sessionStamp + '.jsonl')
$utf8 = New-Object System.Text.UTF8Encoding($false)
$script:StopFormal = $false
$script:StopReason = $null
$script:CurrentStage = 'preflight'
$script:CurrentRun = $null
$script:Plan = $null
$script:DriverHash = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()

function Timestamp {
    [DateTimeOffset]::Now.ToString('o')
}

function Read-Json([string]$Path) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }
    $stream = $null
    $reader = $null
    try {
        $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
        $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
        $reader = [IO.StreamReader]::new($stream)
        return ($reader.ReadToEnd() | ConvertFrom-Json)
    } finally {
        if ($reader) { $reader.Dispose() }
        elseif ($stream) { $stream.Dispose() }
    }
}

function Write-Json([string]$Path, $Value) {
    [IO.Directory]::CreateDirectory((Split-Path -Parent $Path)) | Out-Null
    $temporary = $Path + '.tmp'
    [IO.File]::WriteAllText($temporary, (($Value | ConvertTo-Json -Depth 40) + "`n"), $utf8)
    Move-Item -LiteralPath $temporary -Destination $Path -Force
}

function Record-Event($Value) {
    [IO.File]::AppendAllText($eventPath, (($Value | ConvertTo-Json -Depth 30 -Compress) + "`n"), $utf8)
}

function Write-Status([string]$Status, [string]$Message) {
    $value = [ordered]@{
        attempt_id = 'issue-3'; status = $Status; stage = $script:CurrentStage
        run_id = $script:CurrentRun; recorded_at = Timestamp
        message = $Message; pid = $PID; code_root = $codeRoot
        asset_root = $AssetRoot; run_root = $RunRoot
        script_path = $PSCommandPath; script_sha256 = $script:DriverHash
        execution_code_ref = $(if ($script:Plan) { $script:Plan.execution_code_ref } else { $null })
        log_path = $logPath; events_path = $eventPath
    }
    Write-Json $statusPath $value
    Write-Host "[$($value.recorded_at)] $Status | $($script:CurrentStage) | $($script:CurrentRun) | $Message"
}

function Manifest([string]$Id) {
    $state = Read-Json (Join-Path $reportRoot ($Id + '/run_manifest.json'))
    if (!$state) { throw "Missing manifest for authorized run $Id" }
    return $state
}

function Test-ResourceStop {
    $stop = Read-Json (Join-Path $reportRoot 'attempt_stop.json')
    if ($stop) {
        $script:StopReason = [string]$stop.reason_code
        return $true
    }
    $ledger = Read-Json (Join-Path $reportRoot 'resource_ledger.json')
    if ($ledger -and $ledger.gpu_seconds_used -ge 172800) {
        $script:StopReason = '48_hour_hard_cap'
        return $true
    }
    if ($ledger -and $ledger.storage_error) {
        $script:StopReason = [string]$ledger.storage_error
        return $true
    }
    return $false
}

function Invoke-Runner([string]$Command, [string]$Id = '', [string[]]$Extra = @()) {
    $script:CurrentStage = $Command
    $script:CurrentRun = $(if ($Id) { $Id } else { $null })
    $arguments = @('-u', '-m', 'cirm_attempts.runner', $Command, '--asset-root', $AssetRoot, '--run-root', $RunRoot)
    if ($Id) { $arguments += @('--run-id', $Id) }
    $arguments += $Extra
    Write-Status 'running' ('Starting fresh worker: ' + $Command)
    $started = Timestamp
    Record-Event ([ordered]@{event='worker_start'; at=$started; command=$python; arguments=$arguments; run_id=$Id})
    # PS5 wraps native stderr as ErrorRecord. Warnings must not terminate a valid
    # worker; LASTEXITCODE, captured immediately after Tee, governs success.
    $savedPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $global:LASTEXITCODE = 9009
        & $python @arguments 2>&1 | Tee-Object -FilePath $logPath -Append | Out-Host
        $workerExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $savedPreference
    }
    Record-Event ([ordered]@{event='worker_exit'; started_at=$started; ended_at=Timestamp; command=$Command; run_id=$Id; exit_code=$workerExit})
    Write-Host "Worker exit code: $workerExit"
    return [int]$workerExit
}

function Run-Formal($Job) {
    $id = [string]$Job.id
    # The manifest and runner each independently enforce the same two-invocation
    # ceiling. No worker is restarted merely because a console command failed.
    for ($slot = 0; $slot -lt 2; $slot++) {
        $before = Manifest $id
        if ($before.status -eq 'completed' -or $before.status -eq 'failed_exhausted') { return }
        if (Test-ResourceStop) { $script:StopFormal = $true; return }
        $beforeCount = @($before.attempts).Count
        if (!$before.attempts) { $beforeCount = 0 }
        if ($beforeCount -ge 2) { throw "Manifest has exhausted recovery allowance without a terminal status: $id" }
        $code = Invoke-Runner 'train' $id
        $after = Manifest $id
        if ($code -eq 0 -and $after.status -eq 'completed') { return }
        if (Test-ResourceStop) { $script:StopFormal = $true; return }
        if ($after.status -eq 'budget_stopped') {
            $script:StopFormal = $true
            $script:StopReason = 'recorded_budget_stop'
            return
        }
        if ($after.status -eq 'failed_exhausted') { return }
        $afterCount = @($after.attempts).Count
        if (!$after.attempts) { $afterCount = 0 }
        if ($afterCount -le $beforeCount) {
            throw "Worker failed before registering an attempt (resource/source/input gate); no automatic retry: $id"
        }
        if ($afterCount -ge 2) { throw "Retry allowance exhausted without a valid terminal manifest: $id" }
        $failure = [string]$after.error
        if ($after.attempts) { $failure += ' ' + [string]$after.attempts[-1].error }
        if ($failure -match '(?i)BudgetExceeded|20 GiB|25 GiB|48 GPU hour|finalization reserve') {
            $script:StopFormal = $true
            $script:StopReason = $failure
            return
        }
        if ($failure -match '(?i)identity mismatch|source changed|Input assets changed|configuration changed') {
            throw "Identity/configuration failure cannot be repaired by another training invocation: $id"
        }
        if ($failure -match '(?i)outofmemoryerror|out of memory') {
            $runtime = Read-Json (Join-Path $reportRoot ($id + '/execution_budgets.json'))
            $encoder = [int]$Job.cfg.encoder_token_budget
            $downstream = [int]$Job.cfg.downstream_token_budget
            if ($runtime) {
                $encoder = [int]$runtime.current.encoder_token_budget
                $downstream = [int]$runtime.current.downstream_token_budget
            }
            $encoder = [int][Math]::Max(1, [Math]::Floor($encoder / 2))
            $downstream = [int][Math]::Max(1, [Math]::Floor($downstream / 2))
            $adjust = Invoke-Runner 'lower-budgets' $id @('--encoder-token-budget', [string]$encoder, '--downstream-token-budget', [string]$downstream)
            if ($adjust -ne 0) { throw "Recorded OOM budget reduction failed; no training retry launched: $id" }
        }
        Record-Event ([ordered]@{event='one_allowed_same_configuration_retry'; at=Timestamp; run_id=$id; previous_error=$failure; attempts_so_far=$afterCount})
        # One retry uses the same frozen code and scientific configuration. Any
        # second failure is retained and the fixed next run may then proceed.
    }
    $final = Manifest $id
    if ($final.status -ne 'completed' -and $final.status -ne 'failed_exhausted') {
        throw "Finite retry loop ended without a terminal run status: $id"
    }
}

$mutex = New-Object System.Threading.Mutex($false, 'Local\CIRM_Issue3_FiniteConsoleDriver')
$ownsMutex = $false
try {
    try { $ownsMutex = $mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (!$ownsMutex) { throw 'Another Issue 3 console driver already owns the finite workflow.' }
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Existing read-only Python environment not found.' }
    Set-Location -LiteralPath $codeRoot
    $Host.UI.RawUI.WindowTitle = 'CIRM-FND Issue 3 - Fixed Eight Runs'
    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $script:Plan = Read-Json (Join-Path $reportRoot 'run_plan.json')
    if (!$script:Plan -or $script:Plan.status -ne 'locked' -or !$script:Plan.execution_code_ref) {
        throw 'All eight real smokes and formal plan lock are required before this driver.'
    }
    if (@($script:Plan.jobs).Count -ne 8 -or $script:Plan.attempt_id -ne 'issue-3') {
        throw 'The driver accepts exactly the fixed eight Issue 3 configurations.'
    }
    if ([IO.Path]::GetFullPath([string]$script:Plan.roots.code) -ine $codeRoot -or
        [IO.Path]::GetFullPath([string]$script:Plan.roots.asset) -ine $AssetRoot -or
        [IO.Path]::GetFullPath([string]$script:Plan.roots.run) -ine $RunRoot) {
        throw 'Driver paths differ from frozen plan roots.'
    }
    foreach ($job in $script:Plan.jobs) {
        $smoke = Read-Json (Join-Path $reportRoot ($job.id + '/smoke.json'))
        if (!$smoke -or !$smoke.passed -or $smoke.optimizer_steps_reserved -gt 20) {
            throw ('Missing/invalid smoke evidence: ' + $job.id)
        }
    }
    Write-Status 'running' 'Finite source-only training, diagnostics and locked target workflow started.'
    $targetLock = Read-Json (Join-Path $reportRoot 'target_evaluation_lock.json')
    if (!$targetLock) {
        foreach ($job in $script:Plan.jobs) {
            Run-Formal $job
            if ($script:StopFormal) { break }
        }
        $complete = @($script:Plan.jobs | Where-Object { (Manifest ([string]$_.id)).status -eq 'completed' })
        foreach ($job in $complete) {
            $state = Manifest ([string]$job.id)
            $diagnosed = Read-Json (Join-Path $reportRoot ($job.id + '/diagnostics_complete.json'))
            if ($diagnosed) {
                if ($diagnosed.identity.checkpoint_sha256 -ne $state.best.sha256 -or
                    $diagnosed.identity.execution_code_ref -ne $script:Plan.execution_code_ref) {
                    throw ('Existing diagnostics identity differs from completed best: ' + $job.id)
                }
                continue
            }
            $code = Invoke-Runner 'diagnose' ([string]$job.id)
            if ($code -ne 0) { throw ('Source diagnostics failed; no automatic refit/retry: ' + $job.id) }
        }
        $extra = @()
        if ($complete.Count -ne 8) {
            $reason = $(if ($script:StopReason) { $script:StopReason } else { 'Only source-completed runs retained; remaining formal configurations exhausted their allowed retry.' })
            $extra = @('--partial-reason', $reason)
        }
        # The runner verifies actual budget/failure evidence before admitting a
        # partial set. A free-text explanation cannot bypass that check.
        $code = Invoke-Runner 'lock-target' '' $extra
        if ($code -ne 0) { throw 'Target set could not be locked from the completed source-only evidence.' }
    }
    $code = Invoke-Runner 'evaluate-target'
    if ($code -ne 0) { throw 'Locked target evaluation failed; it is not automatically repeated.' }
    $summary = @()
    foreach ($job in $script:Plan.jobs) {
        $state = Manifest ([string]$job.id)
        $target = Read-Json (Join-Path $reportRoot ($job.id + '/target_result.json'))
        $summary += [ordered]@{run_id=$job.id; status=$state.status; retry_count=$state.retry_count;
            best=$state.best; has_target_result=[bool]$target;
            diagnostics_completed=[bool](Test-Path -LiteralPath (Join-Path $reportRoot ($job.id + '/diagnostics_complete.json')))}
    }
    Write-Json (Join-Path $reportRoot 'console_workflow_result.json') ([ordered]@{
        completed_at=Timestamp; execution_code_ref=$script:Plan.execution_code_ref;
        script_sha256=$script:DriverHash; runs=$summary; stop_reason=$script:StopReason;
        next='CPU result normalization/analysis, complete variant/asset archive, PR and remote readback; no merge or promotion.'
    })
    $script:CurrentStage = 'ready_for_analysis_and_archive'
    $script:CurrentRun = $null
    $fullyEvaluated = @($summary | Where-Object { $_.status -eq 'completed' -and $_.has_target_result }).Count
    if ($fullyEvaluated -eq 8) {
        Write-Status 'gpu_workflow_completed' 'Eight source-selected runs and locked target results are ready for CPU analysis and archive.'
    } else {
        Write-Status 'partial' ("Locked target workflow completed for $fullyEvaluated of 8 runs; failures/budget stops remain recorded.")
    }
} catch {
    Write-Status 'needs_attention' ([string]$_)
    Record-Event ([ordered]@{event='driver_stopped'; at=Timestamp; stage=$script:CurrentStage; run_id=$script:CurrentRun; error=[string]$_})
    Write-Host $_ -ForegroundColor Red
    Write-Host 'No further workers will be launched. Inspect console_status.json and per-run manifests before continuing.'
    throw
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
