"""Measure CIRM-FND logical batch throughput on source data only."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BATCHES = (32, 48, 64, 96)
CEILING_CASES = (
    (96, 2048), (128, 4096), (192, 8192), (256, 8192), (384, 16384),
    (512, 16384), (768, 16384),
)
JOBS = {
    "weibo21": "000_weibo21_cirm_fnd_disasters_2021",
    "en3": "028_en3_cirm_fnd_covid_2022",
}


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def measure(dataset, batch, output, encoder_budget=2048, ceiling=False):
    import torch
    from finetune_fulltext.runtime import CAMPAIGN, RUNS, load_archive

    load_archive()
    from common.checkpoint import restore_rng
    from common.io import sha
    from finetune_fulltext.plan import job_identity, load_plan
    from finetune_fulltext.train import Model, Split, Stages, optimizer, seed, update
    from fulltext_memory_policy import retain_activations

    plan = load_plan()
    job = next(j for j in plan["jobs"] if j["id"] == JOBS[dataset])
    rd = RUNS / job["id"]
    identity = job_identity(plan, job)
    path = rd / ("last.pt" if (rd / "last.pt").exists() else "best.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if ck["identity"] != identity:
        raise RuntimeError("Benchmark checkpoint identity mismatch")
    start_step = ck.get("total", ck.get("step"))
    cfg = dict(job["cfg"], batch_size=batch, encoder_token_budget=encoder_budget)
    device = torch.device("cuda:0")
    seed(cfg)
    free = torch.cuda.mem_get_info(device)[0]
    if free < 10 * 2**30:
        raise RuntimeError("The formal GPU worker must be paused first")
    model = Model(cfg, identity["encoder"]).to(device)
    model.load_state_dict(ck["model"], strict=True)
    train = Split(cfg, "source_train", model.encoder)
    val = Split(cfg, "source_val", model.encoder)
    engine = Stages(model, cfg, train, device)
    engine.configure("joint", None, {})
    opt = optimizer(model, cfg)
    if ck.get("optimizer") is not None:
        opt.load_state_dict(ck["optimizer"])
        restore_rng(ck["rng"], engine.sampler, engine.donor, engine.alpha)
    del ck
    policy_path = CAMPAIGN / "memory_policy.json"
    policy = json.loads(policy_path.read_text())["datasets"].get(dataset) if policy_path.exists() else None
    choices = [engine.choose("joint", None) for _ in range(12)]
    choices.sort(key=lambda ix: sum(len(train.ids[i]) for i in ix))
    longest = {}
    for idx, d in enumerate(train.d.tolist()):
        if d not in longest or len(train.ids[idx]) > len(train.ids[longest[d]]):
            longest[d] = idx
    stress = choices[-1].copy()
    for domain, idx in longest.items():
        pos = next(i for i, x in enumerate(stress) if train.d[x] == domain)
        stress[pos] = idx
    example = model.encoder.encoder.encoder.layer[0].attention.self.query.weight
    before = example.detach().cpu().clone()
    counters = Counter()
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    ordinary_indices = ((3, 9) if batch >= 384 else (2, 6, 10)) if ceiling else (0, 2, 4, 6, 8, 10, 11)
    for kind, ids in [("warmup", choices[5])] + [("ordinary", choices[i]) for i in ordinary_indices] + [("stress", stress)]:
        ctx = retain_activations(policy["retain_limit"], policy["reserve_gib"], counters) if policy else nullcontext()
        torch.cuda.synchronize()
        tick = time.perf_counter()
        with ctx:
            stats = update(model, engine, train, ids, device, "joint", None, 1.0, opt, True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - tick
        expected = sum(len(train.ids[i]) + model.encoder.special for i in ids)
        if stats["tokens"] != expected or len(ids) != batch or len({train.d[i].item() for i in ids}) != cfg["num_domains"]:
            raise RuntimeError("Logical batch, domain coverage or token coverage changed")
        if kind != "warmup":
            times.append(dict(kind=kind, seconds=seconds, tokens=expected, documents=batch,
                              longest=stats["longest"], loss=stats["total"]))
        print(dataset, batch, kind, round(seconds, 3), expected, flush=True)
    peak_allocated = torch.cuda.max_memory_allocated(device) / 2**30
    peak_reserved = torch.cuda.max_memory_reserved(device) / 2**30
    delta = (example.detach().cpu() - before).abs().max().item()
    if not delta > 0:
        raise RuntimeError("Encoder update missing")
    # All batch sizes use the same source validation algorithm and batch size.
    from finetune_fulltext.train import logits
    model.eval()
    model.encoder.token_budget = 2048
    ix = torch.randperm(len(val.ids), generator=torch.Generator().manual_seed(2026))[:96].tolist()
    with torch.no_grad():
        logits(model, val, ix[:16], device)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for i in range(0, len(ix), 16):
            logits(model, val, ix[i:i+16], device)
        torch.cuda.synchronize()
    ordinary = [r for r in times if r["kind"] == "ordinary"]
    stress = times[-1]
    # Normalize for the actual token mix, which differs between logical batch sizes.
    token_rate = sum(r["tokens"] for r in ordinary) / sum(r["seconds"] for r in ordinary)
    sampled_docs = math.ceil(len(train.ids) / batch) * batch
    if ceiling:
        source_domains = train.d.tolist()
        average_tokens = sum(
            sum(len(t) + model.encoder.special for t, label in zip(train.ids, source_domains) if label == domain)
            / source_domains.count(domain) for domain in longest
        ) / len(longest)
    else:
        average_tokens = sum(len(t) + model.encoder.special for t in train.ids) / len(train.ids)
    train_seconds = average_tokens * sampled_docs / token_rate
    val_seconds = (time.perf_counter() - t) * len(val.ids) / len(ix)
    return dict(dataset=dataset, batch=batch, job=job["id"], checkpoint_sha256=sha(path),
                checkpoint_step=start_step, epoch_steps=math.ceil(len(train.ids) / batch),
                estimated_train_seconds=train_seconds, estimated_val_seconds=val_seconds,
                estimated_epoch_seconds=train_seconds+val_seconds,
                train_token_rate=token_rate, ordinary_docs_per_second=sum(r["documents"] for r in ordinary) / sum(r["seconds"] for r in ordinary),
                stress_tokens_per_second=stress["tokens"]/stress["seconds"], peak_allocated_gib=peak_allocated,
                peak_reserved_gib=peak_reserved, stress=stress, encoder_max_abs_update=delta, times=times,
                encoder_token_budget=encoder_budget)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dataset", choices=JOBS)
    p.add_argument("--batch", type=int)
    p.add_argument("--encoder-budget", type=int, default=2048)
    p.add_argument("--ceiling", action="store_true")
    args = p.parse_args()
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[k] = "1"
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.dataset:
        if (args.batch, args.encoder_budget) not in (CEILING_CASES if args.ceiling else [(b, 2048) for b in BATCHES]):
            p.error("unsupported batch and encoder budget")
        try:
            row = measure(args.dataset, args.batch, args.output, args.encoder_budget, args.ceiling)
        except Exception as e:
            import torch
            if not isinstance(e, torch.cuda.OutOfMemoryError):
                raise
            row = dict(oom=True, batch=args.batch, encoder_token_budget=args.encoder_budget)
            print(f"{args.dataset} B{args.batch} budget {args.encoder_budget}: CUDA OOM", flush=True)
        write(args.output / f"{args.dataset}_b{args.batch}.json", row)
        return
    rows = {}
    for ds in JOBS:
        rows[ds] = {}
        for batch, encoder_budget in CEILING_CASES if args.ceiling else [(b, 2048) for b in BATCHES]:
            path = args.output / f"{ds}_b{batch}.json"
            rc = 0 if path.exists() else subprocess.call(
                [sys.executable, "-u", __file__, "--output", str(args.output),
                 "--dataset", ds, "--batch", str(batch), "--encoder-budget", str(encoder_budget)]
                + (["--ceiling"] if args.ceiling else []), stderr=subprocess.STDOUT)
            rows[ds][batch] = json.loads(path.read_text()) if not rc else dict(returncode=rc)
            if (rc or rows[ds][batch].get("oom")) and (args.ceiling or batch == 32):
                break
            if args.ceiling and rows[ds][batch].get("peak_reserved_gib", 0) > 13.5:
                print(f"{ds}: pressure test reached the memory safety ceiling; skipping larger batches", flush=True)
                break
        base = rows[ds][96 if args.ceiling else 32]
        for row in rows[ds].values():
            if "estimated_epoch_seconds" in base and "estimated_epoch_seconds" in row:
                if row["checkpoint_sha256"] != base["checkpoint_sha256"]:
                    raise RuntimeError("Checkpoint changed during benchmark")
                row["estimated_epoch_speedup"] = base["estimated_epoch_seconds"] / row["estimated_epoch_seconds"]
                row["token_speedup"] = row["train_token_rate"] / base["train_token_rate"]
    write(args.output / "summary.json", rows)


if __name__ == "__main__":
    main()
