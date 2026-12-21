"""One bounded two-update probe per cell on the same disasters source batches."""

import gc
import importlib.metadata as md
import os
import random
import sys
import threading
import time

import torch
from issue10.data import build_tokenized_split
from issue10.model import load_base_encoder
from issue10.resources import OFFLINE_ENV, check_storage, queue_ownership, atomic_torch_save
from issue10.status_io import write_json, now
from issue10.stage2b_model import ClassDomainCentroidTracker
from issue10.stage2b_runner import (
    sampler_for,
    lexicon_for,
    optimizer_for,
    seed_all,
    frozen_snapshot,
    verify_freeze,
)
from . import stage_roots
from .model import build_model, counts
from .plan import hashes, matrix
from .runner import train_step


def probe(roots, job, tr, lex, batches):
    cfg = job["cfg"]
    device = torch.device("cuda:0")
    enc, tok, _, _ = load_base_encoder(roots.asset / job["encoder_lock"]["path"], local_files_only=True)
    seed_all(2021)
    model = build_model(enc, tok, cfg, device)
    frozen = frozen_snapshot(model)
    opt = optimizer_for(model, cfg)
    tracker = ClassDomainCentroidTracker(8, model.hidden_size, 0.95)
    rng = random.Random(4048)
    rows = []
    for step, ix in enumerate(batches, 1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        stats, _ = train_step(model, opt, tr, ix, tok, lex, tracker, rng, cfg, device, 2, 1.0)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        free = torch.cuda.mem_get_info()[0] / 2**30
        peak = torch.cuda.max_memory_allocated() / 2**30
        if peak > 13.5 or free < 0.8 or stats["grad_norm"] <= 0:
            raise RuntimeError("Memory or gradient gate failed")
        rows.append(
            dict(
                step=step,
                seconds=elapsed,
                samples_s=32 / elapsed,
                allocated_gib=peak,
                free_gib=free,
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                tokens=sum(tr.body_lengths[i] for i in ix),
                **stats,
            )
        )
    if not all(p.grad is not None and torch.isfinite(p).all() for p in model.parameters() if p.requires_grad):
        raise RuntimeError("Missing gradient or nonfinite update")
    if not torch.count_nonzero(model.attn_adapters[0].lora_b.weight):
        raise RuntimeError("No LoRA update")
    frozen_check = verify_freeze(model, frozen)
    docs = [tr.doc_chunks[i] for i in batches[0][:4]]
    model.eval()
    with torch.no_grad():
        logits = model.forward_chunks(docs, device).logits
        path = roots.out / "smoke.pt"
        atomic_torch_save(path, model.trainable_state_dict(), roots)
        model.load_trainable_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if not torch.equal(logits, model.forward_chunks(docs, device).logits):
            raise ValueError("Reload mismatch")
        path.unlink()
    return dict(cell=cfg["cell"], rows=rows, params=counts(model), **frozen_check, reload_equal=True)


def main():
    roots = stage_roots()
    with queue_ownership(roots):
        path = roots.report / "preflight.json"
        if path.exists() or (roots.report / "run_plan.json").exists():
            raise FileExistsError("No repeat smoke")
        jobs, refs = matrix(roots)
        lock = jobs[0]["encoder_lock"]
        enc, tok, _, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
        del enc
        tr = build_tokenized_split(
            roots.asset,
            "weibo21",
            "weibo21_lodo_v1",
            "disasters",
            "source_train",
            tok,
            capacity=cap,
            allow_target=False,
        )
        lex = lexicon_for(tr, tok, jobs[3]["cfg"])
        if (
            tr.split_info != jobs[0]["source_splits"][0]
            or lex["lexicon_sha256"] != refs["disasters"]["lexicon_sha256"]
        ):
            raise ValueError("Source mismatch")
        sampler = sampler_for(tr, jobs[0]["cfg"])
        batches = [sampler.next(), sampler.next()]
        result = dict(
            source_hashes=hashes(roots.code),
            g1=refs,
            storage=check_storage(roots, 600 * 2**20),
            offline=OFFLINE_ENV,
            local_files_only=True,
            encoder=lock,
            python=sys.executable,
            packages={
                k: md.version(k)
                for k in ("torch", "transformers", "numpy", "scikit-learn", "pandas", "psutil")
            },
            started_at=now(),
            status="in_progress",
            results=[],
            max_seconds=600,
            split="disasters/source_train",
        )
        write_json(path, result)
        start = time.perf_counter()
        timer = threading.Timer(600, os._exit, (75,))
        timer.daemon = True
        timer.start()
        try:
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("CUDA BF16 required")
            result.update(device=torch.cuda.get_device_name(), cuda=torch.version.cuda)
            for job in jobs[:4]:
                cell = probe(roots, job, tr, lex, batches)
                result["results"].append(cell)
                print(cell, flush=True)
                write_json(path, result)
                gc.collect()
                torch.cuda.empty_cache()
            if len({c["params"]["ffn_lora_active_per_token"] for c in result["results"]}) != 1:
                raise RuntimeError("Active capacity mismatch")
            result["status"] = "passed"
        finally:
            timer.cancel()
            result.update(seconds=time.perf_counter() - start, ended_at=now())
            if result["status"] != "passed":
                result["status"] = "failed"
            write_json(path, result)
            print(result["status"], result["seconds"])


if __name__ == "__main__":
    main()
