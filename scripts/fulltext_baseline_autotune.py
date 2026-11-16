"""Source-only execution tuning for each remaining baseline family."""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finetune_fulltext.runtime import CAMPAIGN, RUNS, load_archive

TUNING = CAMPAIGN / "baseline_tuning_20261114"
CASES = {
    "original": (2048, 0, 0),
    "parallel": (4096, 0, 0),
    "retain": (2048, 8192, 0),
    "combined": (8192, 8192, 0),
    "batch64": (8192, 8192, 64),
    "batch128": (8192, 8192, 128),
}


def group(cfg):
    protocol = "seen" if cfg["protocol"] == "upstream_seen_domain" else "unseen"
    return f"{cfg['model_id']}_{cfg['dataset']}_{protocol}_b{cfg['batch_size']}"


def stages_for(cfg):
    if cfg["model_id"] == "mermaid":
        return ("expert", "gate_domain", "gate_joint")
    if cfg["model_id"] == "dear":
        return ("representation_cp", "refinement")
    return ("joint",)


@contextmanager
def execution(model, budget, retain, counters):
    from fulltext_memory_policy import retain_activations

    original = model.encoder.token_budget
    model.encoder.token_budget = budget
    ctx = retain_activations(retain, 4.5, counters) if retain else nullcontext()
    try:
        with ctx:
            yield
    finally:
        model.encoder.token_budget = original


def checkpoint_identity(cfg):
    from common.io import sha

    return {
        name: sha(path)
        for name, path in {
            "tuner": Path(__file__),
            "retention": ROOT / "scripts/fulltext_memory_policy.py",
            "campaign": CAMPAIGN / "campaign.json",
        }.items()
    }


def environment():
    import torch

    device = torch.cuda.get_device_properties(0)
    return {"gpu": device.name, "memory": device.total_memory,
            "torch": str(torch.__version__), "cuda": torch.version.cuda}


def source_cases(engine, data, stage, pair):
    # Use the same real sampler and data across execution-only candidates.
    rng_batches = [engine.choose(stage, pair) for _ in range(10)]
    rng_batches.sort(key=lambda ix: sum(len(data.ids[i]) for i in ix))
    middle = rng_batches[4]
    stress = rng_batches[-1].copy()
    trainer = engine.trainer
    domains = data.d.tolist()
    for d in sorted({data.d[i].item() for i in stress}):
        if trainer and engine.model.kind == "mermaid":
            domain = trainer.domains[d]
            subset = "base" if stage == "base" else "adapt"
            allowed = trainer.partition[domain][subset]
        else:
            allowed = (i for i, domain in enumerate(domains) if domain == d)
        longest = max(allowed, key=lambda i: len(data.ids[i]))
        stress[next(k for k, i in enumerate(stress) if data.d[i].item() == d)] = longest
    return [("warmup", middle), ("normal", rng_batches[2]), ("normal", middle),
            ("stress", stress), ("normal", rng_batches[7]), ("stress", stress)]


def probe(jid, phase, candidate, folder):
    import torch
    from common.data import encoder_identity
    from finetune_fulltext.plan import load_plan
    from finetune_fulltext.train import Model, Split, Stages, optimizer, seed, update, write_status

    job = next(j for j in load_plan()["jobs"] if j["id"] == jid)
    cfg = job["cfg"]
    budget, retain, larger = CASES[candidate]
    cfg = dict(cfg, batch_size=larger or cfg["batch_size"])
    seed(cfg)
    device = torch.device("cuda:0")
    if torch.cuda.mem_get_info(device)[0] < 10 * 2**30:
        raise RuntimeError("Not enough free memory for an isolated probe")
    stage = "base" if phase == "expert" else phase
    pair = None
    model = Model(cfg, encoder_identity(cfg)).to(device)
    train = Split(cfg, "source_train", model.encoder)
    engine = Stages(model, cfg, train, device)
    if phase == "expert":
        domain = max(engine.trainer.domains, key=lambda d: max(
            len(train.ids[i]) for i in engine.trainer.partition[d]["base"]))
        d = engine.trainer.domains.index(domain)
        pair = (d, d)
    trainable = engine.configure(stage, pair, {})
    opt = optimizer(model, cfg)
    cases = source_cases(engine, train, stage, pair)
    if cfg["model_id"] == "m3fend":
        # Use real source-domain prototypes; probe only tiny source subsets
        # rather than repeating full-training initialization for four modes.
        from finetune_fulltext.train import attention_pool
        from torch.nn.functional import normalize

        with torch.no_grad():
            model.eval()
            for domain in range(cfg["num_domains"]):
                ix = torch.where(train.d == domain)[0][:10].tolist()
                docs, _, _ = train.batch(ix, device, model.encoder)
                features = torch.cat((attention_pool(docs, model.head.attention),
                                      train.auxiliary_batch(ix, device)), -1)
                model.head.memory[domain].copy_(normalize(features, dim=-1, eps=1e-8))
    timings = []
    counts = Counter()
    torch.cuda.reset_peak_memory_stats(device)
    for kind, ix in cases:
        torch.cuda.synchronize()
        tick = time.perf_counter()
        with execution(model, budget, retain if trainable else 0, counts):
            stat = update(model, engine, train, ix, device, stage, pair, 1.0, opt, trainable)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        expected = sum(len(train.ids[i]) + model.encoder.special for i in ix)
        if stat["tokens"] != expected:
            raise RuntimeError("Incorrect document token coverage")
        if kind != "warmup":
            timings.append(dict(kind=kind, seconds=elapsed, tokens=expected,
                                loss=stat["total"], gradient=stat["gradient_norm"]))
    row = dict(budget=budget, retain=retain if trainable else 0, timings=timings,
               batch_size=cfg["batch_size"],
               peak_reserved=torch.cuda.max_memory_reserved(device) / 2**30,
               peak_allocated=torch.cuda.max_memory_allocated(device) / 2**30)
    write_status(folder / f"{phase}_{candidate}.json", row)
    print(f"autotune {group(cfg)} {phase} {candidate}: peak {row['peak_reserved']:.2f} GiB", flush=True)


def choose(rows):
    base = rows.get("original", {})
    if "timings" not in base:
        return dict(candidate="original", reason="baseline_probe_unavailable")
    eligible = []
    for name, row in rows.items():
        if name == "original" or "timings" not in row:
            continue
        pairs = list(zip(row["timings"], base["timings"], strict=True))
        bigger = row["batch_size"] > base["batch_size"]
        if not bigger and any(a["tokens"] != b["tokens"] for a, b in pairs):
            continue
        for kind in ("normal", "stress"):
            rate = lambda data: sum(x["tokens"] for x in data if x["kind"] == kind) / sum(
                x["seconds"] for x in data if x["kind"] == kind)
            row[kind + "_speedup"] = rate(row["timings"]) / rate(base["timings"])
        row["max_loss_delta"] = max(abs(a["loss"] - b["loss"]) for a, b in pairs)
        row["max_relative_gradient_delta"] = max(
            abs(a["gradient"] - b["gradient"]) / max(abs(b["gradient"]), 0.1)
            for a, b in pairs
        )
        if (row["normal_speedup"] >= 1.07 and row["stress_speedup"] >= .98
                and row["peak_reserved"] <= 11.5 and row["peak_allocated"] <= 10.5
                and (bigger or (row["max_loss_delta"] <= .001 and row["max_relative_gradient_delta"] <= .01))):
            eligible.append((name, row))
    if not eligible:
        return dict(candidate="original", reason="no_candidate_passed_speed_memory_and_numeric_checks")
    fastest = max(row["normal_speedup"] for _, row in eligible)
    name, row = min((x for x in eligible if x[1]["normal_speedup"] >= fastest / 1.03),
                    key=lambda x: x[1]["peak_reserved"])
    return dict(candidate=name, **{k: row[k] for k in (
        "budget", "retain", "batch_size", "normal_speedup", "stress_speedup", "peak_reserved")})


def find_or_calibrate(job):
    from finetune_fulltext.train import write_status

    cfg = job["cfg"]
    identity = checkpoint_identity(cfg)
    hardware = environment()
    folder = TUNING / group(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "policy.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["identity"] == identity and cached["hardware"] == hardware:
            return cached
    result = dict(scope=group(cfg), source_job=job["id"], identity=identity,
                  hardware=hardware, stages={}, measurements={})
    for phase in stages_for(cfg):
        candidates = ("original", "parallel", "combined") if phase in ("expert", "refinement") else (
            ("original", "parallel", "retain", "combined") if cfg["model_id"] in ("mermaid", "dear") else CASES
        )
        rows = {}
        for name in candidates:
            command = [sys.executable, "-u", __file__, "probe", job["id"], phase, name, str(folder)]
            rc = subprocess.call(command, cwd=ROOT)
            rows[name] = (json.loads((folder / f"{phase}_{name}.json").read_text())
                          if rc == 0 else dict(returncode=rc))
            if name == "original" and rc:
                break
        result["stages"][phase] = choose(rows)
        result["measurements"][phase] = rows
        print(f"autotune {group(cfg)} {phase}: {result['stages'][phase]}", flush=True)
    write_status(path, result)
    return result


def install(train, jid):
    import torch
    from finetune_fulltext.plan import load_plan

    job = next(j for j in load_plan()["jobs"] if j["id"] == jid)
    if job["cfg"]["model_id"] == "cirm_fnd":
        return
    rd = RUNS / jid
    rd.mkdir(parents=True, exist_ok=True)
    audit = rd / "baseline_execution_policy.json"
    former = json.loads(audit.read_text(encoding="utf-8")) if audit.exists() else None
    if former and former.get("fallback"):
        install_variant(train, jid)
        return
    path = rd / "autotuned_config.json"
    if former:
        if former["identity"] != checkpoint_identity(job["cfg"]) or former["hardware"] != environment():
            if (rd / "last.pt").exists():
                install_variant(train, jid)
                print("Auto-tuning environment changed; resuming without optional execution changes.", flush=True)
                return
            policy = find_or_calibrate(job)
            train.write_status(audit, {k: v for k, v in policy.items() if k != "measurements"})
        else:
            policy = former
    elif (rd / "last.pt").exists() or (rd / "training_complete.json").exists():
        # Keep the execution mode of an already started job.
        return
    else:
        policy = find_or_calibrate(job)
        train.write_status(audit, {k: v for k, v in policy.items() if k != "measurements"})
    choice = policy["stages"].get("joint", {})
    batch = choice.get("batch_size", job["cfg"]["batch_size"])
    if batch > job["cfg"]["batch_size"]:
        # Use a distinct profile and checkpoint identity for the changed
        # optimizer batch. Keep the legacy recipe untouched.
        if not path.exists():
            train.write_status(path, dict(job["cfg"], batch_size=batch,
                                         profile="finetune_fulltext_baseline_autotuned_v1"))
        install_variant(train, jid)
    original = train.update
    counts = Counter()
    used = 0

    def update(model, engine, data, ids, device, stage, pair, scale, opt, trainable):
        nonlocal used
        call = (model, engine, data, ids, device, stage, pair, scale, opt, trainable)
        phase = "expert" if stage in ("base", "adapt") else stage
        choice = policy["stages"].get(phase, {})
        if choice.get("candidate", "original") == "original":
            return original(*call)
        if choice["budget"] > 2048:
            free, _ = torch.cuda.mem_get_info(device)
            reusable = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) - 2**30)
            if free + reusable < 4.5 * 2**30:
                return original(*call)
        try:
            with execution(model, choice["budget"], choice["retain"] if trainable else 0, counts):
                value = original(*call)
        except torch.cuda.OutOfMemoryError:
            train.write_status(audit, {k: v for k, v in policy.items() if k != "measurements"}
                               | {"fallback": "cuda_oom_resume_original", "phase": stage})
            raise SystemExit(86)
        used += 1
        if used == 1 or used % 100 == 0:
            train.write_status(rd / "baseline_tuning_live.json",
                               dict(phase=stage, accelerated_steps=used, candidate=choice["candidate"], **counts))
        return value

    train.update = update


def install_variant(train, jid):
    from common.io import sha
    from finetune_fulltext.plan import job_identity as base_identity

    path = RUNS / jid / "autotuned_config.json"
    if not path.exists():
        return
    cfg = json.loads(path.read_text(encoding="utf-8"))

    def identity(plan, job):
        value = base_identity(plan, job)
        return dict(value, execution_profile=cfg["profile"], effective_config_sha256=sha(path))

    for entry in ("train_job", "evaluate_job"):
        original = getattr(train, entry)

        def configured(plan, job, rd, original=original):
            if job["id"] != jid:
                raise RuntimeError("Autotuned batch variant attached to the wrong job")
            train.job_identity = identity
            result = original(plan, dict(job, cfg=cfg), rd)
            result_path = rd / "result.json"
            if result_path.exists():
                row = json.loads(result_path.read_text(encoding="utf-8"))
                row.update(batch_size=cfg["batch_size"], execution_profile=cfg["profile"])
                train.write_status(result_path, row)
            return result

        setattr(train, entry, configured)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["probe"])
    p.add_argument("job")
    p.add_argument("phase")
    p.add_argument("candidate", choices=CASES)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    load_archive()
    probe(a.job, a.phase, a.candidate, a.folder)


if __name__ == "__main__":
    main()
