"""Run only seed 2021 from the sealed full-text campaign."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finetune_fulltext.runtime import CAMPAIGN, RUNS, load_archive

SEED = 2021


def group(job):
    cfg = job["cfg"]
    if cfg["model_id"] != "cirm_fnd":
        return "baselines"
    return "ablation" if cfg.get("ablation") else "full_cirm_fnd"


def selection(plan, state, active=None):
    jobs = [job for job in plan["jobs"] if job["cfg"]["seed"] == SEED]
    scopes = {
        name: {"completed": 0, "total": 0}
        for name in ("full_cirm_fnd", "ablation", "baselines")
    }
    for job in jobs:
        counts = scopes[group(job)]
        counts["total"] += 1
        counts["completed"] += int((RUNS / job["id"] / "result.json").is_file())
    return jobs, dict(
        seed=SEED, state=state, active_job=active, groups=scopes,
        completed=sum(c["completed"] for c in scopes.values()), total=len(jobs),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    load_archive()
    from finetune_fulltext import __main__ as runner
    from finetune_fulltext.plan import load_plan

    plan = load_plan()
    jobs, status = selection(plan, "planned")
    if args.dry_run:
        print(json.dumps(status, indent=2))
        return 0

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[key] = "1"
    from finetune_fulltext import train
    from fulltext_batch_queue import TRACK, TRACK_RUNS, load_track
    import fulltext_batch_ceiling_queue as ceiling
    from fulltext_status_io import install_writer, replace_with_retry

    install_writer(train)
    write_status = train.write_status
    runner.os = SimpleNamespace(getpid=os.getpid, replace=replace_with_retry)

    report_full = runner.report
    track = load_track()
    large_ids = {j["id"] for j in track["jobs"]} if track else set()
    high = ceiling.load_track()
    high_ids = {j["id"] for j in high["jobs"]} if high else set()

    def is_high(jid):
        return jid in high_ids and not (ceiling.TRACK_RUNS / jid / "oom.json").exists()

    def is_large(jid):
        return jid in large_ids and not (TRACK_RUNS / jid / "oom.json").exists()

    class OutputRoutes:
        def __truediv__(self, name):
            return (ceiling.TRACK_RUNS if is_high(name) else TRACK_RUNS if is_large(name) else RUNS) / name

    def report(_, state, active=None):
        # Keep the overall paired table, including completed seeds 2022/2023.
        full_state = "seed_2021_completed" if state == "completed" else state
        previous_routes = runner.RUNS
        runner.RUNS = RUNS
        try:
            overall = report_full(plan, full_state, active)
        finally:
            runner.RUNS = previous_routes
        _, scoped = selection(plan, state, active)
        if large_ids:
            large_results = []
            high_results = []
            for j in track["jobs"]:
                using_high = is_high(j["id"])
                p = (ceiling.TRACK_RUNS if using_high else TRACK_RUNS) / j["id"] / "result.json"
                if p.exists():
                    (high_results if using_high else large_results).append(json.loads(p.read_text(encoding="utf-8")))
                    if not (RUNS / j["id"] / "result.json").exists():
                        scoped["groups"][group(j)]["completed"] += 1
                        scoped["completed"] += 1
            write_status(TRACK / "RESULTS.json", large_results)
            if high:
                write_status(ceiling.TRACK / "RESULTS.json", high_results)
            scoped["large_batch_completed"] = len(large_results) + len(high_results)
            scoped["large_batch_total"] = len(large_ids)
            if is_high(active):
                scoped["active_batch_size"] = next(j["cfg"]["batch_size"] for j in high["jobs"] if j["id"] == active)
                scoped["active_output_profile"] = ceiling.TRACK_RUNS.name
            elif is_large(active):
                scoped["active_batch_size"] = 96
                scoped["active_output_profile"] = TRACK_RUNS.name
            else:
                scoped["active_batch_size"] = 32 if active else None
        scoped.update(pid=overall["pid"], updated_utc=overall["updated_utc"])
        write_status(CAMPAIGN / "progress_seed2021.json", scoped)
        return overall

    runner.report = report
    policy_path = CAMPAIGN / "memory_policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8")) if policy_path.exists() else {"models": [], "datasets": {}}
    launch = runner.subprocess.Popen
    retry_worker = str(ROOT / "scripts/run_fulltext_retry_worker.py")
    eligible = {
        j["id"] for j in jobs
        if j["cfg"]["model_id"] in policy["models"] and j["cfg"]["dataset"] in policy["datasets"]
    }

    class TrainingProcess:
        def __init__(self, process, args, kwargs):
            self.process, self.args, self.kwargs = process, args, kwargs
            self.pid = process.pid

        def wait(self):
            rc = self.process.wait()
            if rc != 86:
                return rc
            fallback = launch(self.args, **self.kwargs)
            path = RUNS / self.args[-1] / "worker.json"
            from datetime import datetime, timezone

            write_status(path, dict(pid=fallback.pid, command="train-job",
                                    started_utc=datetime.now(timezone.utc).isoformat(),
                                    execution="original_recomputation_after_oom"))
            return fallback.wait()

    def popen(args, **kwargs):
        if is_high(args[-1]):
            command = [args[0], "-u", str(ROOT / "scripts/fulltext_batch_ceiling_queue.py"), args[-2], args[-1]]
            return launch(command, **kwargs)
        if is_large(args[-1]):
            command = [args[0], "-u", str(ROOT / "scripts/fulltext_batch_queue.py"), args[-2], args[-1]]
            return launch(command, **kwargs)
        if args[-2] == "train-job" and args[-1] in eligible:
            command = [args[0], "-u", str(ROOT / "scripts/run_fulltext_memory_worker.py"), args[-1]]
            return TrainingProcess(launch(command, **kwargs), args, kwargs)
        command = [args[0], "-u", retry_worker, *args[-2:]]
        process = launch(command, **kwargs)
        if args[-2] == "train-job":
            return TrainingProcess(process, command, kwargs)
        return process

    runner.subprocess = SimpleNamespace(Popen=popen, STDOUT=runner.subprocess.STDOUT)
    if large_ids:
        runner.RUNS = OutputRoutes()
    while True:
        result = runner.execute(dict(plan, jobs=jobs))
        if result != 87:
            return result


if __name__ == "__main__":
    sys.exit(main())
