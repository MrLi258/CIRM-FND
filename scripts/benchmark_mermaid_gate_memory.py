"""Compare activation retention from the saved MERMAID gate checkpoint."""

from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fulltext_memory_policy import retain_activations
from finetune_fulltext.runtime import CAMPAIGN, RUNS, load_archive

OUT = CAMPAIGN / "mermaid_gate_memory_20261114"
JOB = "007_weibo21_mermaid_disasters_2021"
CASES = (0, 8192, 12288)


def run(limit):
    import torch
    load_archive()
    from common.checkpoint import restore_rng
    from common.io import sha
    from finetune_fulltext.plan import job_identity, load_plan
    from finetune_fulltext.train import Model, Split, Stages, optimizer, seed, update, write_status

    plan = load_plan()
    job = next(j for j in plan["jobs"] if j["id"] == JOB)
    cfg = job["cfg"]
    path = RUNS / JOB / "last.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if ck["identity"] != job_identity(plan, job) or ck["stage"] not in ("gate_domain", "gate_joint") or ck["optimizer"] is None:
        raise RuntimeError("Expected a complete gate epoch checkpoint")
    ck_sha = sha(path)
    device = torch.device("cuda:0")
    if torch.cuda.mem_get_info(device)[0] < 10 * 2**30:
        raise RuntimeError("GPU must be isolated from formal training")
    seed(cfg)
    model = Model(cfg, ck["identity"]["encoder"]).to(device)
    model.load_state_dict(ck["model"], strict=True)
    data = Split(cfg, "source_train", model.encoder)
    engine = Stages(model, cfg, data, device)
    stage = ck["stage"]
    trainable = engine.configure(stage, None, ck["assets"])
    assert trainable
    opt = optimizer(model, cfg)
    opt.load_state_dict(ck["optimizer"])
    engine.local.setstate(ck["local"])
    restore_rng(ck["rng"], engine.sampler, engine.donor, engine.alpha)
    checkpoint_step = ck["total"]
    del ck
    witness = model.encoder.encoder.encoder.layer[0].attention.self.query.weight
    initial = witness.detach().clone()
    ids = [engine.choose(stage, None) for _ in range(18)]
    heavy = ids[-1].copy()
    longest_by_domain = {}
    for i, d in enumerate(data.d.tolist()):
        if d not in longest_by_domain or len(data.ids[i]) > len(data.ids[longest_by_domain[d]]):
            longest_by_domain[d] = i
    for d, i in longest_by_domain.items():
        heavy[next(k for k, old in enumerate(heavy) if data.d[old].item() == d)] = i
    counts = Counter()
    timings = []
    torch.cuda.reset_peak_memory_stats(device)
    for n, samples in enumerate(ids + [heavy, heavy]):
        ctx = retain_activations(limit, 4.5, counts) if limit else nullcontext()
        torch.cuda.synchronize()
        tick = time.perf_counter()
        with ctx:
            stat = update(model, engine, data, samples, device, stage, None, 1.0, opt, True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - tick
        assert stat["tokens"] == sum(len(data.ids[i]) + model.encoder.special for i in samples)
        if n >= 2:
            timings.append(dict(seconds=seconds, stress=n >= len(ids), **stat))
    delta = (witness.detach() - initial).abs().max().item()
    assert delta > 0
    write_status(OUT / f"retention_{limit}.json",
                 dict(stage=stage, checkpoint_step=checkpoint_step, checkpoint_sha256=ck_sha,
                      limit=limit, peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30,
                      peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
                      encoder_update=delta, counters=counts, timings=timings))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) == 2:
        run(int(sys.argv[1]))
        return
    outputs = {}
    for limit in CASES:
        print(f"MERMAID gate retention limit: {limit}", flush=True)
        rc = subprocess.call([sys.executable, "-u", __file__, str(limit)], stderr=subprocess.STDOUT)
        if rc:
            outputs[limit] = {"returncode": rc}
            if limit == 0:
                break
        else:
            outputs[limit] = json.loads((OUT / f"retention_{limit}.json").read_text())
    baseline = outputs.get(0, {})
    for row in outputs.values():
        if "timings" not in row:
            continue
        assert row["checkpoint_sha256"] == baseline["checkpoint_sha256"]
        for label, stress in (("ordinary", False), ("stress", True)):
            before = sum(x["seconds"] for x in baseline["timings"] if x["stress"] == stress)
            after = sum(x["seconds"] for x in row["timings"] if x["stress"] == stress)
            row[label + "_speedup"] = before / after
        for name in ("total", "gradient_norm"):
            row["max_delta_" + name] = max(abs(a[name]-b[name]) for a, b in zip(row["timings"], baseline["timings"], strict=True))
    accepted = [row for limit, row in outputs.items() if limit and row.get("ordinary_speedup", 0) >= 1.05
                and row.get("stress_speedup", 0) >= .98 and row["peak_reserved_gib"] <= 11
                and row["max_delta_total"] <= 5e-4 and row["max_delta_gradient_norm"] <= 1e-3]
    result = {"job": JOB, "dataset": "weibo21", "model": "mermaid",
              "chosen": min(accepted, key=lambda row: row["limit"])["limit"] if accepted else 0,
              "cases": {k: {n: v for n, v in row.items() if n != "timings"} for k, row in outputs.items()}}
    path = OUT / "summary.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
