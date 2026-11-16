"""Route unstarted B96 experiments to a separately sealed faster configuration."""

import argparse
import json
from pathlib import Path
import sys

import fulltext_batch_queue as original

TRACK = original.CAMPAIGN / "batch_ceiling_track_20261114"
TRACK_RUNS = original.RUNS.parent / "finetune_fulltext_batch_ceiling_v1"
PLAN = TRACK / "campaign.json"


def select(report):
    import yaml
    from common.io import sha
    from finetune_fulltext.train import write_status

    if PLAN.exists():
        raise RuntimeError("Ceiling track already sealed")
    report = report.resolve()
    prior = original.load_track()
    rows = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    profiles = {}
    for dataset, table in rows.items():
        baseline = table.get("96", {})
        if "stress_tokens_per_second" not in baseline:
            continue
        candidates = [
            r for b, r in table.items()
            if int(b) > 96 and r.get("estimated_epoch_speedup", 0) >= 1.04
            and r.get("token_speedup", 0) >= 1.04
            and r["peak_reserved_gib"] <= 12.5 and r["peak_allocated_gib"] <= 11.5
            and r["stress_tokens_per_second"] >= .95 * baseline["stress_tokens_per_second"]
        ]
        if candidates:
            best = min(r["estimated_epoch_seconds"] for r in candidates)
            # A tiny timing difference is not a reason to cut optimizer updates
            # by another factor of two or three.
            profiles[dataset] = min(
                (r for r in candidates if r["estimated_epoch_seconds"] <= best * 1.02),
                key=lambda r: r["batch"],
            )
    jobs = []
    for job in prior["jobs"]:
        c = job["cfg"]
        if c["dataset"] not in profiles:
            continue
        if any((rd / job["id"] / "worker.json").exists() or (rd / job["id"] / "run_manifest.json").exists()
               for rd in (original.TRACK_RUNS, original.RUNS)):
            continue
        winner = profiles[c["dataset"]]
        cfg = dict(c, batch_size=winner["batch"], encoder_token_budget=winner["encoder_token_budget"],
                   campaign_id=TRACK.name, profile="finetune_fulltext_batch_ceiling_v1")
        path = TRACK / "configs" / (job["id"] + ".yaml")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        jobs.append(dict(job, cfg=cfg, config_sha256=sha(path)))
    info = dict(
        batches={k: v["batch"] for k, v in profiles.items()}, jobs=jobs,
        source_campaign_sha256=sha(original.CAMPAIGN / "campaign.json"),
        benchmark=report.relative_to(original.ROOT).as_posix(),
        benchmark_sha256=sha(report / "summary.json"),
        memory_policy_sha256=sha(original.CAMPAIGN / "memory_policy.json"),
        worker_sha256=sha(Path(original.__file__)), adapter_sha256=sha(Path(__file__)),
        previous_track_sha256=sha(original.PLAN),
    )
    write_status(PLAN, info)
    (TRACK / "campaign.sha256").write_text(sha(PLAN) + "\n", encoding="ascii")
    print(f"Approved beyond B96: {info['batches']}; unstarted jobs: {len(jobs)}", flush=True)


def load_track():
    from common.io import sha

    if not PLAN.exists():
        return None
    info = json.loads(PLAN.read_text(encoding="utf-8"))
    checks = {
        PLAN: (TRACK / "campaign.sha256").read_text().strip(),
        Path(__file__): info["adapter_sha256"],
        Path(original.__file__): info["worker_sha256"],
        original.PLAN: info["previous_track_sha256"],
        original.CAMPAIGN / "campaign.json": info["source_campaign_sha256"],
        original.ROOT / info["benchmark"] / "summary.json": info["benchmark_sha256"],
        original.CAMPAIGN / "memory_policy.json": info["memory_policy_sha256"],
    }
    if any(sha(path) != expected for path, expected in checks.items()):
        raise RuntimeError("Ceiling track identity changed")
    return info


def run(command, job):
    from finetune_fulltext import train

    track = load_track()
    cfg = next(x["cfg"] for x in track["jobs"] if x["id"] == job)
    if command == "train-job":
        original_model = train.Model

        def model_for_train(c, lock):
            model = original_model(c, lock)
            set_mode = model.train

            def mode(active=True):
                model.encoder.token_budget = cfg["encoder_token_budget"] if active else 2048
                return set_mode(active)

            model.train = mode
            return model

        train.Model = model_for_train
    else:
        original_model = train.Model
        train.Model = lambda c, lock: original_model(dict(c, encoder_token_budget=2048), lock)
    original.TRACK, original.TRACK_RUNS, original.PLAN = TRACK, TRACK_RUNS, PLAN
    original.load_track = lambda: track
    return original.run(command, job)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--select", type=Path)
    p.add_argument("command", nargs="?", choices=["train-job", "evaluate-job"])
    p.add_argument("job", nargs="?")
    a = p.parse_args()
    original.load_archive()
    if a.select:
        select(a.select)
        return 0
    return run(a.command, a.job)


if __name__ == "__main__":
    sys.exit(main())
