"""Measure execution-only tuning against an immutable source checkpoint."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASES = {
    "baseline": (2048, 2048, 0),
    "budget4096": (4096, 4096, 0),
    "budget8192": (8192, 8192, 0),
    "selective4096": (4096, 4096, 4096),
}
MEMORY_CASES = {"baseline": (2048, 2048, 0), "retain8192": (2048, 2048, 8192),
                "retain16384": (2048, 2048, 16384), "retain24576": (2048, 2048, 24576)}


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def run_case(args):
    import torch
    from finetune_fulltext import encoding
    from finetune_fulltext.runtime import load_archive, RUNS
    from fulltext_memory_policy import retain_activations

    load_archive()
    from common.checkpoint import restore_rng
    from common.io import sha
    from finetune_fulltext.plan import load_plan, job_identity
    from finetune_fulltext.train import (
        Model,
        Split,
        Stages,
        logits,
        optimizer,
        seed,
        update,
    )

    budget, eval_budget, retain_limit = (MEMORY_CASES if args.memory else CASES)[args.case]
    torch.set_num_threads(6)
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        raise RuntimeError("Insufficient free GPU memory for an isolated benchmark")
    plan = load_plan()
    job = next(j for j in plan["jobs"] if j["id"] == args.job)
    path = RUNS / args.job / "last.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["identity"] != job_identity(plan, job) or ck["optimizer"] is None:
        raise RuntimeError("A resumable, matching training checkpoint is required")
    cfg = job["cfg"]
    if cfg["model_id"] != "cirm_fnd" or ck["stage"] != "joint":
        raise RuntimeError("This probe covers CIRM-FND joint training only")
    seed(cfg)
    device = torch.device("cuda:0")
    model = Model(cfg, ck["identity"]["encoder"]).to(device)
    model.load_state_dict(ck["model"], strict=True)
    train = Split(cfg, "source_train", model.encoder)
    val = Split(cfg, "source_val", model.encoder)
    engine = Stages(model, cfg, train, device)
    engine.configure("joint", None, {})
    opt = optimizer(model, cfg)
    opt.load_state_dict(ck["optimizer"])
    restore_rng(ck["rng"], engine.sampler, engine.donor, engine.alpha)
    checkpoint_hash = sha(path)
    step = ck["total"]
    del ck

    candidates = [engine.sampler.next() for _ in range(14)]
    candidates.sort(key=lambda ix: sum(len(train.ids[i]) for i in ix))
    longest = max(range(len(train.ids)), key=lambda i: len(train.ids[i]))
    extreme = candidates[7].copy()
    replace = next(k for k, i in enumerate(extreme) if train.d[i] == train.d[longest])
    extreme[replace] = longest
    batches = [("ordinary", candidates[i]) for i in (1, 3, 5, 7, 9, 11, 13)]
    batches += [("extreme", extreme)] * 2

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    model.encoder.token_budget = eval_budget
    generator = torch.Generator().manual_seed(2026)
    val_ix = torch.randperm(len(val.ids), generator=generator)[:96].tolist()
    val_ix[-1] = max(range(len(val.ids)), key=lambda i: len(val.ids[i]))
    model.eval()
    with torch.no_grad():
        logits(model, val, val_ix[:16], device)
        torch.cuda.synchronize()
        t = time.perf_counter()
        val_logits = []
        for i in range(0, len(val_ix), 16):
            val_logits += logits(model, val, val_ix[i : i + 16], device)
        torch.cuda.synchronize()
        validation_seconds = time.perf_counter() - t
    eval_reserved = torch.cuda.max_memory_reserved() / 2**30
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.encoder.token_budget = budget
    original_checkpoint = encoding.checkpoint
    witness = model.encoder.encoder.encoder.layer[0].attention.self.query.weight
    before = witness.detach().clone()
    timings = []
    # CIRM's official warmup/ramp remains identical for all cases.
    steps_epoch = engine.steps_per_epoch("joint", None)
    warm = cfg["warmup_epochs"] * steps_epoch
    ramp = cfg["ramp_epochs"] * steps_epoch
    scale = min(1.0, max(0.0, (step + 1 - warm) / max(1, ramp)))
    # Warm up the training path without timing; keep the logical batch intact.
    for k, (group, ix) in enumerate([("warmup", candidates[7])] + batches):
        lengths = [len(train.ids[i]) for i in ix]
        pieces = [
            len(piece[0]) for i in ix for piece in model.encoder.windows(train.ids[i])
        ]
        padded = sum(
            len(chunk) * max(pieces[i] for i in chunk)
            for chunk in encoding.buckets(pieces, budget)
        )
        remaining = retain_limit

        def selective_checkpoint(fn, ids, mask, **kw):
            nonlocal remaining
            if ids.numel() <= remaining:
                remaining -= ids.numel()
                return fn(ids, mask)
            return original_checkpoint(fn, ids, mask, **kw)

        encoding.checkpoint = (
            selective_checkpoint if retain_limit else original_checkpoint
        )
        counts = Counter()
        torch.cuda.synchronize()
        t = time.perf_counter()
        if args.memory:
            encoding.checkpoint = original_checkpoint
        with retain_activations(retain_limit, 4.5, counts) if args.memory else nullcontext():
            stats = update(
                model, engine, train, ix, device, "joint", None, scale, opt, True
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        if (
            stats["tokens"] != sum(n + model.encoder.special for n in lengths)
            or len(ix) != 32
        ):
            raise RuntimeError("Logical batch or token coverage changed")
        if k:
            timings.append(
                dict(
                    group=group,
                    seconds=elapsed,
                    padded_encoder_tokens=padded,
                    tokens=stats["tokens"],
                    longest=stats["longest"],
                    retained_encoder_tokens=counts["retained_tokens"] if args.memory else retain_limit - remaining,
                    loss=stats["total"],
                    gradient_norm=stats["gradient_norm"],
                )
            )
        print(
            args.case,
            group,
            round(elapsed, 3),
            "seconds",
            padded,
            "padded tokens",
            flush=True,
        )
    encoding.checkpoint = original_checkpoint
    weight_delta = (witness - before).abs().max().item()
    if not math.isfinite(weight_delta) or weight_delta <= 0:
        raise RuntimeError("Encoder update was not verified")
    record = dict(
        case=args.case,
        job=args.job,
        checkpoint_step=step,
        checkpoint_sha256=checkpoint_hash,
        train_token_budget=budget,
        eval_token_budget=eval_budget,
        retain_limit=retain_limit,
        encoder_max_abs_update=weight_delta,
        validation_count=len(val_ix),
        validation_seconds=validation_seconds,
        validation_logits=val_logits,
        validation_peak_reserved_gib=eval_reserved,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        timings=timings,
    )
    write(args.output / f"{args.case}.json", record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--memory", action="store_true")
    p.add_argument("--case", choices=set(CASES) | set(MEMORY_CASES))
    a = p.parse_args()
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[k] = "1"
    a.output.mkdir(parents=True, exist_ok=True)
    if a.case:
        run_case(a)
        return
    rows = {}
    for case in (MEMORY_CASES if a.memory else CASES):
        print(f"\nBenchmarking {case}", flush=True)
        rc = subprocess.call(
            [
                sys.executable,
                "-u",
                __file__,
                "--job",
                a.job,
                "--output",
                str(a.output),
                "--case",
                case,
            ] + (["--memory"] if a.memory else []),
            stderr=subprocess.STDOUT,
        )
        if rc:
            rows[case] = dict(returncode=rc)
            if case == "baseline":
                break
            continue
        result = json.loads((a.output / f"{case}.json").read_text())
        rows[case] = result
    if "timings" not in rows["baseline"]:
        write(a.output / "summary.json", rows)
        raise SystemExit("Baseline benchmark failed")
    base = rows["baseline"]
    for row in rows.values():
        if "timings" not in row:
            continue
        if row["checkpoint_sha256"] != base["checkpoint_sha256"]:
            raise RuntimeError("The formal checkpoint changed while benchmarking")
        for group in ("ordinary", "extreme"):
            xx = [r for r in row["timings"] if r["group"] == group]
            row[f"{group}_tokens_per_second"] = sum(r["tokens"] for r in xx) / sum(
                r["seconds"] for r in xx
            )
            row[f"{group}_median_seconds"] = statistics.median(r["seconds"] for r in xx)
        row["validation_max_abs_logit_delta"] = max(
            abs(x - y)
            for x, y in zip(
                row["validation_logits"], base["validation_logits"], strict=True
            )
        )
    compact = {}
    for name, row in rows.items():
        if "timings" not in row:
            compact[name] = row
            continue
        compact[name] = {
            k: v for k, v in row.items() if k not in ("validation_logits", "timings")
        }
        for group in ("ordinary", "extreme"):
            field = f"{group}_tokens_per_second"
            compact[name][f"{group}_speedup"] = row[field] / base[field]
        compact[name]["validation_speedup"] = (
            base["validation_seconds"] / row["validation_seconds"]
        )
        compact[name]["mean_retained_encoder_tokens"] = statistics.mean(
            r["retained_encoder_tokens"] for r in row["timings"]
        )
        compact[name]["max_loss_delta"] = max(
            abs(x["loss"] - y["loss"]) for x, y in zip(row["timings"], base["timings"], strict=True)
        )
        compact[name]["max_gradient_norm_delta"] = max(
            abs(x["gradient_norm"] - y["gradient_norm"]) for x, y in zip(row["timings"], base["timings"], strict=True)
        )
    write(a.output / "summary.json", compact)
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
