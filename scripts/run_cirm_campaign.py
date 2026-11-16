"""Durable, serial CIRM campaign; runs independently of the chat/desktop session.

Only orchestration is added: existing frozen training/model code is unchanged.
All configurations and data identities are sealed before the first target score.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psutil
import yaml
from common.io import ROOT, read_json, sha, write_json
from common.training import code_hash
from scripts.run_suite import queue

DEFAULT = ROOT / "reports/cirm_full_20261109"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    write_json(temp, value)
    temp.replace(path)


def emit(folder, message):
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (folder / "console.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def make_configs():
    main = [c for s in ("full_weibo21_dg", "full_en3_dg")
            for c in queue(s) if c["model_id"] == "cirm_fnd"]
    ablations = queue("full_cirm_ablations")
    full = [c for c in ablations if c.get("ablation") == "full"]
    for a in full:
        equivalent = [m for m in main if m["dataset"] == a["dataset"]
                      and m["target_domain"] == a["target_domain"] and m["seed"] == a["seed"]]
        assert len(equivalent) == 1
        assert {k: v for k, v in a.items() if k != "ablation"} == equivalent[0]
    other = [c for c in ablations if c.get("ablation") != "full"]
    assert len(main) == 36 and len(other) == 270
    return main + other


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "campaign.json"
    if manifest_path.exists():
        return read_json(manifest_path)
    campaign_id = folder.name
    configs = make_configs()
    jobs = []
    seals = {}
    for i, cfg in enumerate(configs):
        track = "main" if i < 36 else "ablation"
        variant = cfg.get("ablation", cfg["model_id"])
        job_id = f"{i:03d}_{cfg['dataset']}_{variant}_{cfg['target_domain']}_{cfg['seed']}"
        cfg.update(campaign_id=campaign_id, campaign_job_id=job_id, device="auto")
        path = folder / "configs" / (job_id + ".yaml")
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        base = ROOT / "data/splits" / cfg["dataset"] / cfg["protocol"] / cfg["target_domain"]
        for p in base.iterdir():
            if p.is_file() and p.suffix in (".json", ".jsonl", ".ids"):
                rel = p.relative_to(ROOT).as_posix()
                if rel not in seals:
                    seals[rel] = sha(p)
        jobs.append(dict(index=i, job_id=job_id, track=track, cfg=cfg,
                         config=str(path), config_sha256=sha(path)))
    for lang in ("weibo21", "en3"):
        p = ROOT / "data/processed" / lang / "label_mapping.json"
        assert read_json(p)["verified"]
        seals[p.relative_to(ROOT).as_posix()] = sha(p)
    for original in read_json(ROOT / "reports/original_files.json"):
        assert sha(original["Path"]).upper() == original["Hash"]
        seals[Path(original["Path"]).relative_to(ROOT).as_posix()] = original["Hash"].lower()
    seals["pretrained/encoders.lock.json"] = sha(ROOT / "pretrained/encoders.lock.json")
    manifest = dict(campaign_id=campaign_id, created_utc=now(), code_hash=code_hash(),
                    git_base=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    jobs=jobs, runs=306, main_runs=36, ablation_additional_runs=270,
                    reuse_full_weibo21_as_ablation_full=True, sealed_files=seals,
                    model_selection="source domain mean Macro-F1, then lower BCE, then earlier epoch",
                    target_policy="one final evaluation per completed source-selected run; no target-driven changes",
                    search_budget=0, threshold=0.5, max_epochs=20, patience=5,
                    compute_dtype="float32", storage_dtype="float16", batch_size=32,
                    retention_policy="Preserve historical files. New completed campaign runs: best.pt, last.pt and train_log.jsonl archived losslessly; SHA256 and ZIP CRC verified before removing those exact new originals. All other artifacts remain at run_dir. Restore via --restore-run. No encoder/data deletion.",
                    resource_policy="one CUDA trainer; 60 GiB project, 25 GiB disk floor, 25 GiB active .pt, 12 GiB Token cache; stop new jobs if exhausted",
                    publication_reproduction_status="not_claimed", execution_authorized=True)
    atomic_json(manifest_path, manifest)
    (folder / "campaign.sha256").write_text(sha(manifest_path), encoding="ascii")
    return manifest


def verify(folder, manifest, all_data=False):
    assert sha(folder / "campaign.json") == (folder / "campaign.sha256").read_text().strip(), "campaign changed"
    assert code_hash() == manifest["code_hash"], "training source changed; do not mix code within campaign"
    for job in manifest["jobs"]:
        assert sha(job["config"]) == job["config_sha256"], job["config"]
    if all_data:
        for path, expected in manifest["sealed_files"].items():
            assert sha(ROOT / path) == expected, f"sealed asset changed: {path}"


def disk_snapshot():
    total = active = tokens = 0
    for base, dirs, names in os.walk(ROOT):
        for name in names:
            p = Path(base) / name
            try:
                size = p.stat().st_size
            except FileNotFoundError:
                continue
            total += size
            if p.suffix == ".pt" and "outputs" in p.parts:
                active += size
            if p.suffix == ".npz" and "tokens" in p.parts and "cache" in p.parts:
                tokens += size
    return dict(project_gib=total / 2**30, active_checkpoint_gib=active / 2**30,
                token_cache_gib=tokens / 2**30, free_disk_gib=shutil.disk_usage(ROOT).free / 2**30,
                ram_available_gib=psutil.virtual_memory().available / 2**30)


def check_resources(snapshot):
    assert snapshot["project_gib"] < 59.5, "60 GiB project budget: reserve 0.5 GiB for next run"
    assert snapshot["free_disk_gib"] > 25.5, "25 GiB disk free floor"
    assert snapshot["active_checkpoint_gib"] < 24.5, "25 GiB active checkpoint budget"
    assert snapshot["token_cache_gib"] < 12, "12 GiB token cache budget"
    assert snapshot["ram_available_gib"] >= 6, "6 GiB host memory headroom"


def archive_run(rd, campaign_id):
    """Only exact new, completed campaign files may be unlinked after verification."""
    rd = Path(rd).resolve()
    assert rd.is_relative_to(ROOT.resolve()) and "outputs" in rd.parts
    cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert cfg["campaign_id"] == campaign_id
    assert (rd / "metrics_target_test.json").exists()
    assert read_json(rd / "reload_check.json")["passed"]
    marker = rd / "archive.json"
    archive = rd / "checkpoints_and_training_log.zip"
    if marker.exists():
        m = read_json(marker)
        assert sha(archive) == m["archive_sha256"]
        return m
    files = [rd / name for name in ("best.pt", "last.pt", "train_log.jsonl")]
    assert all(p.is_file() for p in files)
    archive_started = time.perf_counter()
    entries = {p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in files}
    temp = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_LZMA, allowZip64=True) as z:
        for p in files:
            z.write(p, arcname=p.name)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        for name, item in entries.items():
            h = hashlib.sha256()
            with z.open(name) as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(block)
            assert h.hexdigest() == item["sha256"]
    temp.replace(archive)
    record = dict(archive=str(archive), archive_sha256=sha(archive), entries=entries,
                  verified_utc=now(), bytes=archive.stat().st_size,
                  compression="ZIP_LZMA", archive_seconds=time.perf_counter()-archive_started,
                  restore_command=subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), "--restore-run", str(rd)]))
    atomic_json(marker, record)
    for p in files:
        assert p.resolve().parent == rd and sha(p) == entries[p.name]["sha256"]
        p.unlink()
    return record


def restore_run(rd):
    rd = Path(rd).resolve()
    assert rd.is_relative_to(ROOT.resolve()) and "outputs" in rd.parts
    m = read_json(rd / "archive.json")
    archive = rd / "checkpoints_and_training_log.zip"
    assert sha(archive) == m["archive_sha256"]
    needed = sum(v["bytes"] for k, v in m["entries"].items() if not (rd / k).exists())
    assert shutil.disk_usage(rd).free - needed > 25 * 2**30
    with zipfile.ZipFile(archive) as z:
        for name, info in m["entries"].items():
            assert Path(name).name == name
            dest = rd / name
            if dest.exists():
                assert sha(dest) == info["sha256"]
                continue
            temp = dest.with_suffix(dest.suffix + ".restore_tmp")
            with z.open(name) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            assert sha(temp) == info["sha256"]
            temp.replace(dest)
    print("Restored:", rd, flush=True)


def run_command(folder, argv, log_path, job_id):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = now()
    tick = time.perf_counter()
    emit(folder, "COMMAND " + subprocess.list2cmdline(argv))
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1,
                                env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"))
        atomic_json(folder / "active_process.json", dict(job_id=job_id, pid=proc.pid,
                    runner_pid=os.getpid(), command=argv, started_utc=started))
        try:
            for line in proc.stdout:
                log.write(line)
                emit(folder, line.rstrip())
            rc = proc.wait()
        except KeyboardInterrupt:
            # On Windows Ctrl+C also reaches the child console process.
            proc.wait(timeout=30)
            raise
    record = dict(job_id=job_id, argv=argv, command=subprocess.list2cmdline(argv),
                  returncode=rc, log=str(log_path), started_utc=started,
                  finished_utc=now(), wall_seconds=time.perf_counter() - tick)
    for dest in (folder / "commands.jsonl", ROOT / "reports/EXECUTED_COMMANDS.jsonl"):
        with dest.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if rc:
        raise RuntimeError(f"Exit {rc}: {subprocess.list2cmdline(argv)}; log={log_path}")
    return record


def find_runs(job):
    cfg = job["cfg"]
    directory = "CIRM-FND" if cfg["model_id"] == "cirm_fnd" else "PlainMoE"
    base = ROOT / directory / "outputs" / cfg["dataset"] / cfg["protocol"] / cfg["target_domain"] / cfg["profile"] / "formal" / str(cfg["seed"])
    found = []
    for p in base.glob("*/run_manifest.json"):
        c = yaml.safe_load((p.parent / "resolved_config.yaml").read_text(encoding="utf-8"))
        if c.get("campaign_job_id") == job["job_id"] and c.get("campaign_id") == cfg["campaign_id"]:
            found.append(p.parent)
    return sorted(found)


def execute_job(folder, manifest, job):
    result_path = folder / "results" / (job["job_id"] + ".json")
    previous = read_json(result_path) if result_path.exists() else {}
    if previous.get("status") == "completed":
        return previous
    result = dict(job_id=job["job_id"], status="running", started_utc=previous.get("started_utc", now()), attempts=previous.get("attempts", 0) + 1)
    atomic_json(result_path, result)
    publish(folder, "running", current=job["job_id"])
    logdir = folder / "logs"
    attempt = result["attempts"]
    try:
        runs = find_runs(job)
        rd = runs[-1] if runs else None
        source_done = rd and (rd / "resource_usage.json").exists() and (rd / "reload_check.json").exists() and read_json(rd / "reload_check.json").get("passed")
        if rd and (rd / "resource_usage.json").exists() and not source_done:
            # A failure during independent reload must not train beyond a completed
            # early-stop decision. Retry the verification alone.
            run_command(folder, [sys.executable, "-u", str(ROOT / "scripts/evaluate_run.py"),
                        "--run-dir", str(rd), "--split", "source_val", "--reload-check"],
                        logdir / f"{job['job_id']}.reload.attempt{attempt}.log", job["job_id"])
            source_done = True
        if not source_done:
            directory = "CIRM-FND" if job["cfg"]["model_id"] == "cirm_fnd" else "PlainMoE"
            cmd = [sys.executable, "-u", str(ROOT / directory / "train.py"), "--config", job["config"], "--device", "auto"]
            if rd and all((rd / n).exists() for n in ("last.pt", "best.pt", "metrics.json", "predictions_source_val.jsonl")):
                # The training API restores RNG/optimizer and selects only with source validation.
                cmd += ["--resume", str(rd / "last.pt")]
            run_command(folder, cmd, logdir / f"{job['job_id']}.train.attempt{attempt}.log", job["job_id"])
            rd = find_runs(job)[-1]
        result["run_dir"] = str(rd)
        atomic_json(result_path, result)
        assert read_json(rd / "reload_check.json")["passed"]
        assert (rd / "best.pt").exists() or (rd / "archive.json").exists()
        source_cache_check = rd / "cache_online_check_source_val.json"
        if not source_cache_check.exists() and not (rd / "metrics_target_test.json").exists():
            shutil.copy2(rd / "cache_online_check.json", source_cache_check)
        verify(folder, manifest)
        frozen = rd / "protocol_frozen.json"
        if not frozen.exists():
            atomic_json(frozen, dict(queue_hash=sha(folder / "campaign.json"), code_hash=manifest["code_hash"],
                        source_selection_completed=True, source_metrics_sha256=sha(rd / "metrics.json"),
                        job_id=job["job_id"], frozen_utc=now()))
        else:
            assert read_json(frozen)["queue_hash"] == sha(folder / "campaign.json")
        if not all((rd / name).exists() for name in ("metrics_target_test.json", "predictions_target_test.jsonl")):
            run_command(folder, [sys.executable, "-u", str(ROOT / "scripts/evaluate_run.py"), "--run-dir", str(rd), "--split", "target_test"],
                        logdir / f"{job['job_id']}.target.attempt{attempt}.log", job["job_id"])
        assert (rd / "predictions_target_test.jsonl").exists()
        target_ids = ROOT / "data/splits" / job["cfg"]["dataset"] / job["cfg"]["protocol"] / job["cfg"]["target_domain"] / "target_test.ids"
        assert read_json(rd / "metrics_target_test.json")["n"] == len(target_ids.read_text().splitlines())
        shutil.copy2(rd / "cache_online_check.json", rd / "cache_online_check_target_test.json")
        # Collect diagnostics before the training log is losslessly archived.
        from scripts.report_cirm_campaign import summarize_training
        summarize_training(rd)
        archived = archive_run(rd, manifest["campaign_id"])
        result.update(status="completed", completed_utc=now(), archive=archived["archive"],
                      archive_sha256=archived["archive_sha256"], source_reload_passed=True)
    except Exception:
        result.update(status="failed", failed_utc=now(), error=traceback.format_exc())
        emit(folder, result["error"])
    atomic_json(result_path, result)
    return result


def publish(folder, state, current=None, error=None):
    from scripts.report_cirm_campaign import build_report
    build_report(folder, state=state, current=current, error=error)


def execute(folder, manifest):
    lock = folder / "runner.lock.json"
    if lock.exists():
        old = read_json(lock)
        if psutil.pid_exists(old["pid"]):
            p = psutil.Process(old["pid"])
            assert abs(p.create_time() - old["created"]) > 0.1, "Campaign runner already active"
    atomic_json(lock, dict(pid=os.getpid(), created=psutil.Process().create_time(), started_utc=now()))
    verify(folder, manifest, all_data=True)
    # Process-scoped sleep prevention, reverted on exit; no persistent power settings changed.
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        emit(folder, f"CIRM FULL CAMPAIGN: {manifest['runs']} runs; source-only selection; frozen settings.")
        publish(folder, "running")
        for job in manifest["jobs"]:
            result_path = folder / "results" / (job["job_id"] + ".json")
            if result_path.exists() and read_json(result_path).get("status") == "completed":
                continue
            if (folder / "PAUSE_AFTER_CURRENT").exists():
                publish(folder, "paused", current=job["job_id"])
                emit(folder, "Pause requested; remaining jobs preserved. Remove PAUSE_AFTER_CURRENT and rerun launcher.")
                return
            verify(folder, manifest)
            snapshot = disk_snapshot()
            atomic_json(folder / "resources_latest.json", snapshot)
            check_resources(snapshot)
            publish(folder, "running", current=job["job_id"])
            emit(folder, f"START [{job['index']+1}/{manifest['runs']}] {job['job_id']} | free disk {snapshot['free_disk_gib']:.1f} GiB")
            result = execute_job(folder, manifest, job)
            publish(folder, "running")
            emit(folder, f"{result['status'].upper()} [{job['index']+1}/{manifest['runs']}] {job['job_id']}")
        failed = [p for p in (folder / "results").glob("*.json") if read_json(p).get("status") != "completed"]
        state = "completed_with_failures" if failed else "completed"
        publish(folder, state)
        emit(folder, f"{state.upper()}: {folder / 'EXPERIMENT_REPORT.md'}")
    except KeyboardInterrupt:
        publish(folder, "interrupted", error="Console interrupt; rerun launcher to resume from saved epoch checkpoints.")
        raise
    except Exception:
        error = traceback.format_exc()
        publish(folder, "blocked", error=error)
        emit(folder, error)
        raise
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if lock.exists() and read_json(lock)["pid"] == os.getpid():
            lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--restore-run", type=Path)
    args = parser.parse_args()
    if args.restore_run:
        restore_run(args.restore_run)
        return
    folder = args.campaign.resolve()
    manifest = prepare(folder)
    verify(folder, manifest, all_data=True)
    if args.execute:
        execute(folder, manifest)
    elif args.report_only:
        state = read_json(folder / "progress.json").get("state", "prepared") if (folder / "progress.json").exists() else "prepared"
        publish(folder, state)
    else:
        publish(folder, "prepared")
        print(f"Prepared and sealed {len(manifest['jobs'])} jobs: {folder}")


if __name__ == "__main__":
    main()
