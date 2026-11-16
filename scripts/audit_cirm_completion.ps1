$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$folder = 'reports/cirm_full_20261109'
function Read-Json($path) { Get-Content -Raw -LiteralPath $path -Encoding UTF8 | ConvertFrom-Json }
function Hash($path) { (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Check($ok, $message) { if (-not $ok) { throw $message } }
$campaign = Read-Json "$folder/campaign.json"
$queueHash = Hash "$folder/campaign.json"
Check ($queueHash -eq (Get-Content "$folder/campaign.sha256").Trim()) 'Queue hash mismatch'
$failures = @(); $rows = @(); $sealedChecked = 0
foreach ($entry in $campaign.sealed_files.PSObject.Properties) {
    Check ((Hash $entry.Name) -eq $entry.Value) "Sealed file changed: $($entry.Name)"
    $sealedChecked++
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
$index = @{}
foreach ($job in $campaign.jobs) {
    try {
        $result = Read-Json "$folder/results/$($job.job_id).json"
        Check ($result.status -eq 'completed') "Job not complete: $($job.job_id)"
        $rd = $result.run_dir
        foreach ($name in @('resolved_config.yaml','run_manifest.json','metrics.json','metrics_target_test.json','predictions_source_val.jsonl','predictions_target_test.jsonl','learning_curve.jsonl','parameter_updates.json','reload_check.json','reload_process.log','resource_usage.json','protocol_frozen.json','archive.json','cache_online_check_source_val.json','cache_online_check_target_test.json')) {
            Check (Test-Path -LiteralPath (Join-Path $rd $name)) "Missing $name"
        }
        $manifest = Read-Json (Join-Path $rd 'run_manifest.json')
        Check ($manifest.identity.code_hash -eq $campaign.code_hash) 'Training identity mismatch'
        Check ($manifest.device -eq 'cuda:0') 'Expected CUDA run'
        $reload = Read-Json (Join-Path $rd 'reload_check.json')
        Check ($reload.passed -and $reload.independent_process -and $reload.encoder_identity_verified -and $reload.state_dict_strict -and $reload.exit_status -eq 0) 'Reload not passed'
        foreach ($name in @('cache_online_check_source_val.json','cache_online_check_target_test.json')) {
            $online = Read-Json (Join-Path $rd $name)
            Check ($online.passed -and $online.real_pretrained_loaded) 'Online encoder check failed'
        }
        $resource = Read-Json (Join-Path $rd 'resource_usage.json')
        $updates = Read-Json (Join-Path $rd 'parameter_updates.json')
        Check (($resource.optimizer_steps -gt 0) -and @($updates.PSObject.Properties | Where-Object { $_.Value -gt 0 }).Count -gt 0) 'No parameter update'
        $frozen = Read-Json (Join-Path $rd 'protocol_frozen.json')
        Check ($frozen.queue_hash -eq $queueHash -and $frozen.source_selection_completed) 'Protocol not frozen'
        Check ($frozen.source_metrics_sha256 -eq (Hash (Join-Path $rd 'metrics.json'))) 'Selected source metrics changed'
        $metrics = Read-Json (Join-Path $rd 'metrics_target_test.json')
        $ids = 'data/splits/' + $job.cfg.dataset + '/' + $job.cfg.protocol + '/' + $job.cfg.target_domain + '/target_test.ids'
        $expectedN = [System.IO.File]::ReadAllLines((Join-Path (Get-Location) $ids)).Count
        $pred = Join-Path $rd 'predictions_target_test.jsonl'
        $actualN = [System.IO.File]::ReadAllLines($pred).Count
        Check ($metrics.n -eq $expectedN -and $actualN -eq $expectedN) 'Target coverage mismatch'
        $archive = Read-Json (Join-Path $rd 'archive.json')
        $archiveHash = Hash $archive.archive
        Check ($archiveHash -eq $archive.archive_sha256 -and $archiveHash -eq $result.archive_sha256) 'Archive SHA256 mismatch'
        $zip = [System.IO.Compression.ZipFile]::OpenRead($archive.archive)
        try {
            foreach ($name in @('best.pt','last.pt','train_log.jsonl')) {
                $entry = $zip.GetEntry($name)
                Check ($null -ne $entry -and $entry.Length -eq $archive.entries.$name.bytes) "Archive member missing/size mismatch: $name"
            }
        } finally { $zip.Dispose() }
        $variant = $job.cfg.ablation
        if (-not $variant) { if ($job.cfg.model_id -eq 'cirm_fnd') { $variant = 'full' } else { $variant = $job.cfg.model_id } }
        $row = [pscustomobject]@{job_id=$job.job_id; dataset=$job.cfg.dataset; variant=$variant; target=$job.cfg.target_domain; seed=$job.cfg.seed; macro_f1=$metrics.macro_f1; reload_delta=$reload.max_abs_logit_delta; archive_bytes=$archive.bytes; run_dir=$rd; passed=$true}
        $rows += $row
        $index["$variant/$($job.cfg.target_domain)/$($job.cfg.seed)"] = $rd
    } catch { $failures += @{job_id=$job.job_id; error=$_.Exception.Message} }
    if (($rows.Count + $failures.Count) % 50 -eq 0) { Write-Output "Audited $($rows.Count + $failures.Count)/306; errors=$($failures.Count)" }
}
$duplicates = @()
foreach ($job in $campaign.jobs | Where-Object { $_.cfg.ablation -eq 'routing_consistency' }) {
    $suffix = "$($job.cfg.target_domain)/$($job.cfg.seed)"
    $a = $index["routing_consistency/$suffix"]; $b = $index["no_specialization/$suffix"]
    $same = $a -and $b -and ((Hash (Join-Path $a 'predictions_target_test.jsonl')) -eq (Hash (Join-Path $b 'predictions_target_test.jsonl')))
    $duplicates += @{target=$job.cfg.target_domain;seed=$job.cfg.seed;target_predictions_byte_identical=[bool]$same}
}
$aggregate = Read-Json "$folder/aggregate.json"
$aggregateChecks = @()
foreach ($group in $aggregate.groups) {
    $selected = @($rows | Where-Object { $_.dataset -eq $group.dataset -and $_.variant -eq $group.variant })
    $seedMeans = @($selected | Group-Object seed | ForEach-Object { ($_.Group.macro_f1 | Measure-Object -Average).Average })
    $mean = ($seedMeans | Measure-Object -Average).Average
    $ok = $selected.Count -eq $group.expected_runs -and [Math]::Abs($mean - $group.mean_macro_f1) -lt 1e-12
    $aggregateChecks += @{dataset=$group.dataset;variant=$group.variant;count=$selected.Count;recomputed_macro_f1=$mean;passed=$ok}
}
$report = [ordered]@{checked_utc=[DateTime]::UtcNow.ToString('o');passed=($rows.Count -eq 306 -and $failures.Count -eq 0 -and @($aggregateChecks | Where-Object {-not $_.passed}).Count -eq 0);completed_jobs=$rows.Count;sealed_files_checked=$sealedChecked;queue_sha256=$queueHash;archive_sha256_rechecked=$rows.Count;archive_check_scope='Full archive bytes hashed; ZIP directory member names/sizes verified. Member decompression/CRC was verified during each original run, not repeated in this audit.';reload_scope='All saved independent-process evidence checked; no new GPU reload/training in this audit.';max_reload_delta=($rows.reload_delta | Measure-Object -Maximum).Maximum;duplicate_prediction_pairs=$duplicates;aggregation_checks=$aggregateChecks;failures=$failures;rows=$rows}
$report | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 "$folder/FINAL_ACCEPTANCE_AUDIT.json"
Write-Output "Final acceptance passed=$($report.passed); jobs=$($rows.Count); errors=$($failures.Count); sealed=$sealedChecked"
if (-not $report.passed) { $failures | ConvertTo-Json -Depth 4; exit 1 }
