"""Seal and execute a separately identified larger-batch CIRM-FND track."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finetune_fulltext.runtime import CAMPAIGN, RUNS, load_archive

TRACK = CAMPAIGN / "large_batch_20261114"
TRACK_RUNS = RUNS.parent / "finetune_fulltext_large_batch_v1"
PLAN = TRACK / "campaign.json"


def select(report):
    from common.io import sha
    from finetune_fulltext.plan import load_plan
    from finetune_fulltext.train import write_status
    import yaml

    if PLAN.exists() and load_track()["jobs"]:
        raise RuntimeError("Large-batch track is already sealed")
    base = load_plan()
    rows = json.loads((report / "summary.json").read_text())
    if "estimated_epoch_seconds" not in rows.get("weibo21", {}).get("32", {}):
        # The first Chinese checkpoint may have been retired after its result
        # passed. Complete the missing probes using the retained checkpoint.
        with (report / "benchmark.log").open("a", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-u", str(ROOT / "scripts/benchmark_fulltext_batch.py"),
                            "--output", str(report)], stdout=log, stderr=subprocess.STDOUT, check=True)
        rows = json.loads((report / "summary.json").read_text())
    batches = {}
    for dataset, candidates in rows.items():
        eligible = [r for key, r in candidates.items()
                    if int(key) > 32 and r.get("estimated_epoch_speedup", 0) >= 1.05
                    and r.get("token_speedup", 0) >= 1.05
                    and r.get("peak_allocated_gib", 100) <= 10
                    and r.get("peak_reserved_gib", 100) <= 12
                    and r["stress_tokens_per_second"] >= .9 * candidates["32"]["stress_tokens_per_second"]]
        if eligible:
            batches[dataset] = max(eligible, key=lambda r: r["estimated_epoch_speedup"])["batch"]
    jobs = []
    TRACK.mkdir(parents=True, exist_ok=True)
    for source in base["jobs"]:
        c = source["cfg"]
        # A started job stays B32. Only the tested architecture uses this track.
        if c["seed"] != 2021 or c["model_id"] != "cirm_fnd" or c["dataset"] not in batches:
            continue
        if (RUNS / source["id"] / "run_manifest.json").exists() or (RUNS / source["id"] / "worker.json").exists():
            continue
        cfg = dict(c, batch_size=batches[c["dataset"]], profile="finetune_fulltext_large_batch_v1",
                   campaign_id="large_batch_20261114")
        path = TRACK / "configs" / (source["id"] + ".yaml")
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        jobs.append(dict(source, cfg=cfg, config_sha256=sha(path)))
    policy = dict(batches=batches, jobs=jobs, source_campaign_sha256=sha(CAMPAIGN / "campaign.json"),
                  benchmark=report.relative_to(ROOT).as_posix(), benchmark_sha256=sha(report / "summary.json"),
                  memory_policy_sha256=sha(CAMPAIGN / "memory_policy.json"),
                  worker_sha256=sha(Path(__file__)))
    write_status(PLAN, policy)
    (TRACK / "campaign.sha256").write_text(sha(PLAN) + "\n")
    print(f"Larger batch sizes approved: {batches}; selected jobs: {len(jobs)}", flush=True)


def load_track():
    from common.io import sha

    if not PLAN.exists():
        return None
    policy = json.loads(PLAN.read_text(encoding="utf-8"))
    if sha(PLAN) != (TRACK / "campaign.sha256").read_text().strip():
        raise RuntimeError("Large-batch campaign changed")
    if sha(Path(__file__)) != policy["worker_sha256"] or sha(CAMPAIGN / "campaign.json") != policy["source_campaign_sha256"]:
        raise RuntimeError("Large-batch worker or original campaign changed")
    if sha(ROOT / policy["benchmark"] / "summary.json") != policy["benchmark_sha256"]:
        raise RuntimeError("Large-batch benchmark changed")
    if sha(CAMPAIGN / "memory_policy.json") != policy["memory_policy_sha256"]:
        raise RuntimeError("Large-batch activation policy changed")
    return policy


def run(command, jid):
    from common.io import sha
    from finetune_fulltext import plan as original, train
    from finetune_fulltext.runtime import single_worker

    base = original.load_plan()
    track = load_track()
    job = next(j for j in track["jobs"] if j["id"] == jid)
    original_job = next(j for j in base["jobs"] if j["id"] == jid)
    path = TRACK / "configs" / (jid + ".yaml")
    identity = original.job_identity(base, original_job)
    if sha(path) != job["config_sha256"]:
        raise RuntimeError("Large-batch job configuration changed")
    identity.update(campaign_sha256=sha(PLAN), config_sha256=job["config_sha256"],
                    source_campaign_sha256=track["source_campaign_sha256"],
                    batch_size=job["cfg"]["batch_size"])
    train.job_identity = lambda _plan, _job: identity
    rd = TRACK_RUNS / jid
    with single_worker(rd / "worker.lock"):
        if (rd / "result.json").exists():
            return 0
        if command == "train-job":
            from collections import Counter
            from fulltext_memory_policy import retain_activations
            import torch

            cfg = job["cfg"]
            memory = json.loads((CAMPAIGN / "memory_policy.json").read_text())
            m = memory["datasets"].get(cfg["dataset"])
            if m:
                for name, value in memory["code_sha256"].items():
                    if sha(ROOT / "scripts" / name) != value:
                        raise RuntimeError("Activation retention implementation changed")
                old_update = train.update
                counts = Counter()
                def update(*args, **kwargs):
                    with retain_activations(m["retain_limit"], m["reserve_gib"], counts):
                        return old_update(*args, **kwargs)
                train.update = update
            try:
                train.train_job(base, job, rd)
            except torch.cuda.OutOfMemoryError as e:
                print(f"Large-batch run hit CUDA OOM; preserve this track and run B32 separately: {e}", flush=True)
                train.write_status(rd / "oom.json", {"batch_size": cfg["batch_size"], "separate_b32_retry": True})
                return 87
        else:
            train.evaluate_job(base, job, rd)
            result = json.loads((rd / "result.json").read_text(encoding="utf-8"))
            result["batch_size"] = job["cfg"]["batch_size"]
            train.write_status(rd / "result.json", result)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--select", type=Path)
    p.add_argument("command", nargs="?", choices=["train-job", "evaluate-job"])
    p.add_argument("job", nargs="?")
    a = p.parse_args()
    load_archive()
    if a.select:
        select(a.select)
        return 0
    return run(a.command, a.job)


if __name__ == "__main__":
    sys.exit(main())
