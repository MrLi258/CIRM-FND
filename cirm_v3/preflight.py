"""One bounded two-update probe per cell including the 59-window business source stress case."""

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
from issue10.resources import OFFLINE_ENV, queue_ownership
from .runner import check_storage, atomic_torch_save
from issue10.status_io import sha
from types import SimpleNamespace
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
    tracker = ClassDomainCentroidTracker(cfg["num_domains"], model.hidden_size, 0.95)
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
        if peak >= 14.5 or free < 0.8 or stats["grad_norm"] <= 0:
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
    if model.attn_adapters and not torch.count_nonzero(model.attn_adapters[0].lora_b.weight):
        raise RuntimeError("No LoRA update")
    ft = cfg["cell"] == "FT_ERM"
    if ft and not all(
        any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.parameters())
        for layer in [enc.embeddings, *enc.encoder.layer]
    ):
        raise ValueError("Missing encoder gradients")
    frozen_check = dict(emb_delta=None, base_encoder_max_delta=None) if ft else verify_freeze(model, frozen)
    docs = [tr.doc_chunks[i] for i in batches[0][:4]]
    model.eval()
    with torch.no_grad():
        path = roots.out / "smoke.pt"
        state = model.trainable_state_dict()
        if ft and any(t.dtype != torch.bfloat16 for t in state.values()):
            raise ValueError("Wrong checkpoint precision")
        atomic_torch_save(path, state, roots)
        model.load_trainable_state_dict(state)
        logits = model.forward_chunks(docs, device).logits
        params = counts(model)
        del model, opt, enc, state, frozen
        gc.collect()
        torch.cuda.empty_cache()
        fresh, tok, _, _ = load_base_encoder(roots.asset / job["encoder_lock"]["path"], local_files_only=True)
        reloaded = build_model(fresh, tok, cfg, device, grad_checkpointing=False)
        reloaded.load_trainable_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        diff = float((logits - reloaded.eval().forward_chunks(docs, device).logits).abs().max())
        if diff != 0:
            raise RuntimeError("Fresh reload mismatch")
        path.unlink()
    return dict(
        cell=cfg["cell"],
        dataset=cfg["dataset"],
        rows=rows,
        params=params,
        **frozen_check,
        reload_max_abs_logit_diff=diff,
        batch1_first_body_tokens=tr.body_lengths[batches[0][0]],
        batch1_first_windows=len(docs[0]),
    )


def prepare(roots, jobs, refs):
    cfg = jobs[-1]["cfg"]
    enc, tok, _, cap = load_base_encoder(roots.asset / jobs[0]["encoder_lock"]["path"], local_files_only=True)
    del enc

    def load(split):
        return build_tokenized_split(
            roots.asset,
            cfg["dataset"],
            cfg["protocol"],
            cfg["target_domain"],
            split,
            tok,
            capacity=cap,
            allow_target=False,
        )

    tr = load("source_train")
    if tr.split_info != jobs[0]["source_splits"][0]:
        raise ValueError("Source mismatch")
    lex = lexicon_for(tr, tok, cfg)
    if lex["mode"] != cfg["cf_mode"] or not lex["items"]:
        raise ValueError("Lexicon mismatch")
    sampler = sampler_for(tr, cfg)
    batches = [sampler.next(), sampler.next()]
    stress = None
    if cfg["dataset"] == "finefake":
        va = load("source_val")
        i = max(range(len(va.records)), key=va.body_lengths.__getitem__)
        if va.split_info != jobs[0]["source_splits"][1] or (va.body_lengths[i], len(va.doc_chunks[i])) != (
            29919,
            59,
        ):
            raise ValueError("Missing longest business source document")
        stress = dict(
            split="source_val", sample_id=va.records[i]["sample_id"], tokens=29919, windows=59, batch=1
        )
        batches[0][0] = len(tr.records)
        # Disposable stress inputs only. Lexicon and sampler above are already fixed on train.
        tr = SimpleNamespace(
            **{k: getattr(tr, k) + [getattr(va, k)[i]] for k in ("doc_chunks", "body_lengths", "d", "y")}
        )
    elif lex["lexicon_sha256"] != refs["disasters"]["G1"]["lexicon_sha256"]:
        raise ValueError("CF mismatch")
    return tr, lex, batches, stress


def main():
    roots = stage_roots()
    with queue_ownership(roots):
        path = roots.report / "preflight.json"
        if path.exists() or (roots.report / "run_plan.json").exists():
            raise FileExistsError(path)
        jobs, refs = matrix(roots)
        groups = [jobs[:3], jobs[27:31]]
        data = [prepare(roots, g, refs) for g in groups]
        result = dict(
            source_hashes=hashes(roots.code),
            controls=refs,
            storage=check_storage(roots, 2**30),
            offline=OFFLINE_ENV,
            local_files_only=True,
            python=sys.executable,
            packages={
                k: md.version(k)
                for k in ("torch", "transformers", "numpy", "scikit-learn", "pandas", "psutil")
            },
            started_at=now(),
            status="in_progress",
            results=[],
            max_seconds=900,
            stress=data[1][-1],
            pid=os.getpid(),
        )
        write_json(path, result)
        start = time.perf_counter()
        timer = threading.Timer(900, os._exit, (75,))
        timer.daemon = True
        timer.start()
        try:
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("CUDA BF16 required")
            result.update(device=torch.cuda.get_device_name(), cuda=torch.version.cuda)
            for group, (tr, lex, batches, stress) in zip(groups, data):
                for job in group:
                    print("PROBE", job["id"], flush=True)
                    cell = probe(roots, job, tr, lex, batches)
                    result["results"].append(cell)
                    print(cell["cell"], [round(r["allocated_gib"], 3) for r in cell["rows"]], flush=True)
                    write_json(path, result)
                    gc.collect()
                    torch.cuda.empty_cache()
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
