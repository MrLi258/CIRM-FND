"""Source-only offline preflight. Measure checkpointing on/off on identical batches."""

from __future__ import annotations
import os
from .resources import OFFLINE_ENV, atomic_torch_save, check_storage, queue_ownership

os.environ.update(OFFLINE_ENV)
import gc
import math
import random
import sys
import time
import threading
import subprocess
import traceback
import importlib.metadata as md
from pathlib import Path
import torch
from .arg_cn_data import check_arg_cn
from .data import load_split_records, verify_encoder_lock, build_tokenized_split
from .model import load_base_encoder, length_buckets
from .stage2b_runner import (
    stage2b_roots,
    FOLDS,
    VARIANTS,
    seed_all,
    build_stage2b_model,
    evaluate_stage2b_split,
    sampler_for,
    lexicon_for,
    optimizer_for,
    train_step,
    frozen_snapshot,
    verify_freeze,
    ClassDomainCentroidTracker,
)
from .status_io import now, sha, read_json, write_json, append_jsonl, read_jsonl


def config(cell, fold):
    return dict(
        cell=cell,
        variant_id=VARIANTS[cell],
        parent_variant="cirm_v2_final_loramoe_v1" if cell == "G1" else VARIANTS["G1"],
        seed=2021,
        split_seed=2021,
        dataset="weibo21",
        protocol="weibo21_lodo_v1",
        target_domain=fold,
        num_domains=8,
        moe_start_layer=4,
        num_experts=4,
        top_k=2,
        r_attn=16,
        alpha_attn=32.0,
        r_expert=16,
        alpha_expert=32.0,
        lora_dropout=0.10,
        router_noise_std=0.1,
        drop_expert_prob=0.1,
        mix_layers=8,
        dropout=0.1,
        unfreeze_top_layers=0 if cell == "G1" else 3,
        base_top_lr=1.5e-5,
        llrd_decay=0.85,
        adapter_lr=2.5e-4,
        weight_decay=0.01,
        warmup_ratio=0.08,
        cosine_epochs=18,
        min_lr_ratio=0.05,
        grad_clip=1.0,
        use_bf16=True,
        sampler_gamma=0.0,
        sampler="DampedDomainSampler one global pool, cyclic natural shuffle",
        domain_loss_mode="sample_mean",
        l2sp_weight=0.0 if cell == "G1" else 0.02,
        anchor_drop_prob=0.0,
        adapter_drop=0.0,
        tr_weight=0.005,
        bal_weight=0.01,
        orth_weight=0.01,
        label_smoothing=0.01,
        logit_l2=5e-5,
        view2_sub_frac=0.25,
        rdrop_pred_weight=0.15,
        rdrop_route_weight=0.05,
        temperature=1.5,
        cf_lexicon_top_k=150,
        cf_lexicon_min_df=12,
        cf_lexicon_max_df_frac=0.45,
        cf_lexicon_min_log_odds=1.2,
        cf_p_mask=0.5,
        cf_max_frac=0.25,
        ortho_w_weight=0.30,
        momentum=0.95,
        batch_size=32,
        encoder_token_budget=8192,
        grad_checkpointing=False,
        long_checkpoint_tokens=0,
        max_epochs=24,
        patience=6,
        min_delta=5e-4,
        soup=[3, 5],
        threshold=0.5,
        optimizer="fused AdamW",
    )


def hashes(root):
    paths = [
        *root.glob("issue10/*.py"),
        *root.glob("scripts/*issue10_stage2b*.ps1"),
        root / "tests/test_issue10_stage2b.py",
        root / "requirements-lock.txt",
    ]
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(paths)}


def inventory(roots, lock):
    jobs = []
    splits = {}
    for fold in FOLDS:
        data = [
            load_split_records(roots.asset, "weibo21", "weibo21_lodo_v1", fold, s)
            for s in ("source_train", "source_val")
        ]
        tr, va = data
        if (
            len(tr[1]) != 8
            or tr[1] != va[1]
            or read_json(Path(tr[2]["split_dir"]) / "manifest.json")["split_seed"] != 2021
        ):
            raise ValueError(f"Split mismatch {fold}")
        if {r["sample_id"] for r in tr[0]} & {r["sample_id"] for r in va[0]}:
            raise ValueError(f"Overlapping source splits {fold}")
        splits[fold] = [d[2] for d in data]
    for cell in VARIANTS:
        for fold in FOLDS:
            jobs.append(
                dict(
                    id=f"issue-10_s2b_weibo21_{fold}_{cell}_s2021_r01",
                    cfg=config(cell, fold),
                    source_splits=splits[fold],
                    encoder_lock=lock,
                    status="pending",
                )
            )
    return jobs


def padding(docs, budget):
    lengths = [len(c) for doc in docs for c in doc]
    padded = sum(len(b) * lengths[b[0]] for b in length_buckets(lengths, budget))
    return padded - sum(lengths), padded


def probe(roots, cfg, lock, tr, va, lex, batches):
    device = torch.device("cuda:0")
    seed_all(2021)
    enc, tok, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    seed_all(2021)
    model = build_stage2b_model(enc, tok, cfg, device, grad_checkpointing=cfg["grad_checkpointing"])
    model.probe_memory_guard = True
    frozen = frozen_snapshot(model)
    opt = optimizer_for(model, cfg)
    tracker = ClassDomainCentroidTracker(8, model.hidden_size, 0.95)
    rng = random.Random(4048)
    rows = []
    for j, ix in enumerate(batches):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        docs = [tr.doc_chunks[i] for i in ix]
        prepared = time.perf_counter()
        stats, v2 = train_step(model, opt, tr, ix, tok, lex, tracker, rng, cfg, device, 2, 1.0)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        allocated = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        free = torch.cuda.mem_get_info()[0] / 2**30
        pad = [padding(ds, cfg["encoder_token_budget"]) for ds in (docs, v2)]
        rows.append(
            dict(
                step=j + 1,
                kind="warmup" if j < 2 else "long" if j == len(batches) - 1 else "ordinary",
                tokens=sum(tr.body_lengths[i] for i in ix),
                seconds=elapsed,
                cached_lookup_s=prepared - start,
                padding_tokens=sum(a for a, b in pad),
                padded_tokens=sum(b for a, b in pad),
                allocated_gib=allocated,
                reserved_gib=reserved,
                free_gib=free,
                **stats,
            )
        )
        if allocated > 13.5 or free < 0.8:
            return dict(status="memory_limit", rows=rows)
    freeze = verify_freeze(model, frozen)
    if not torch.count_nonzero(model.moe_adapters[0].lora_b) or (
        cfg["cell"] == "G2" and not model.l2sp_loss() > 0
    ):
        raise RuntimeError("No trainable update")
    t0 = time.perf_counter()
    _, preds, _ = evaluate_stage2b_split(model, va, device)
    val_time = time.perf_counter() - t0
    p = roots.out / "smoke.pt"
    t0 = time.perf_counter()
    atomic_torch_save(p, dict(state=model.trainable_state_dict(), optimizer=opt.state_dict()), roots)
    save_time = time.perf_counter() - t0
    del model, opt, enc, tracker, frozen
    gc.collect()
    torch.cuda.empty_cache()
    fresh, tok, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    model = build_stage2b_model(fresh, tok, cfg, device, grad_checkpointing=False)
    model.load_trainable_state_dict(torch.load(p, map_location="cpu", weights_only=True)["state"])
    _, reload_preds, _ = evaluate_stage2b_split(model, va, device)
    if preds != reload_preds:
        raise RuntimeError("Reload gate failed")
    p.unlink()
    normal = rows[2:-1]
    seconds = sum(r["seconds"] for r in normal)
    return dict(
        status="passed",
        rows=rows,
        **freeze,
        reload_max_abs_logit_diff=0.0,
        samples_s=len(normal) * 32 / seconds,
        tokens_s=sum(r["tokens"] for r in normal) / seconds,
        mean_step_s=seconds / len(normal),
        source_val_s=val_time,
        save_s=save_time,
        projected_epoch_s=math.ceil(len(tr.records) / 32) * seconds / len(normal) + val_time + save_time,
        peak_gib=max(r["allocated_gib"] for r in rows),
        min_free_gib=min(r["free_gib"] for r in rows),
    )


def main():
    roots = stage2b_roots()
    os.environ.update(HF_HOME=str(roots.out / "hf"), TORCH_HOME=str(roots.out / "torch"))
    with queue_ownership(roots):
        report = roots.report
        report.mkdir(parents=True, exist_ok=True)
        if (report / "run_plan.json").exists():
            raise RuntimeError("Plan already sealed")
        storage = check_storage(roots, 600 * 2**20)
        lock = verify_encoder_lock(roots.asset, "weibo21")
        track_b = check_arg_cn(roots.asset)
        jobs = inventory(roots, lock)
        write_json(
            report / "offline_assets.json",
            dict(
                as_of=now(),
                track_b=track_b,
                local_files_only=True,
                offline=OFFLINE_ENV,
                encoder_lock=lock,
                source_splits={j["cfg"]["target_domain"]: j["source_splits"] for j in jobs},
            ),
        )
        if track_b["status"] == "ready":
            raise RuntimeError("ARG-CN changed since intake, prepare Track B before sealing")
        enc, tok, _, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
        del enc
        tr, va = [
            build_tokenized_split(
                roots.asset,
                "weibo21",
                "weibo21_lodo_v1",
                "disasters",
                split,
                tok,
                capacity=cap,
                allow_target=False,
            )
            for split in ("source_train", "source_val")
        ]
        lex = lexicon_for(tr, tok, jobs[0]["cfg"])
        assert lex["mode"] == "cjk_bigram"
        sampler = sampler_for(tr, jobs[0]["cfg"])
        batches = [sampler.next() for _ in range(8)]
        batches.append(sorted(range(len(tr.records)), key=tr.body_lengths.__getitem__, reverse=True)[:32])
        hist = report / "preflight_attempts.jsonl"
        past = read_jsonl(hist) if hist.exists() else []
        charged = sum(r["seconds"] for r in past)
        if charged >= 1200:
            raise RuntimeError("Preflight limit")
        timer = threading.Timer(1200 - charged, os._exit, (75,))
        timer.daemon = True
        timer.start()
        start = time.monotonic()
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        measures = []

        def measure(cell, cp, budget, threshold):
            if len(past) + len(measures) >= 8:
                raise RuntimeError("Preflight candidate cap")
            cfg = dict(
                config(cell, "disasters"),
                grad_checkpointing=cp,
                encoder_token_budget=budget,
                long_checkpoint_tokens=threshold,
            )
            print("Probe", cell, cp, budget, threshold, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            t = time.monotonic()
            try:
                result = probe(roots, cfg, lock, tr, va, lex, batches)
            except (torch.cuda.OutOfMemoryError, MemoryError) as e:
                result = dict(
                    status="oom" if isinstance(e, torch.cuda.OutOfMemoryError) else "memory_limit",
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    error=str(e),
                )
            except Exception:
                append_jsonl(
                    hist,
                    dict(
                        at=now(),
                        cfg=cfg,
                        seconds=time.monotonic() - t,
                        status="failed",
                        traceback=traceback.format_exc(),
                    ),
                )
                raise
            result.update(at=now(), cfg=cfg, seconds=time.monotonic() - t)
            append_jsonl(hist, result)
            measures.append(result)
            print({k: v for k, v in result.items() if k not in ("cfg", "rows")}, flush=True)
            return result["status"] == "passed"

        for cell in VARIANTS:
            if not measure(cell, True, 4096, 0):
                raise RuntimeError("Checkpoint control failed")
        # Identical memory policy for both candidates. Only long inputs can trigger fallback.
        for budget, threshold in [(4096, 0), (4096, 8000), (4096, 6000)]:
            if all([measure(cell, False, budget, threshold) for cell in VARIANTS]):
                break
        else:
            raise RuntimeError("No safe matched recipe")
        for job in jobs:
            job["cfg"].update(encoder_token_budget=budget, long_checkpoint_tokens=threshold)
        elapsed = charged + time.monotonic() - start
        timer.cancel()
        write_json(
            report / "performance_lock.json",
            dict(
                charged_s=elapsed,
                measures=measures,
                ordinary_steps=6,
                warmup_steps=2,
                long_steps=1,
                storage=storage,
                cached_inputs="CPU pre-tokenized, zero loader workers",
                target_access=False,
            ),
        )
        ref = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        plan = dict(
            attempt_id="issue-10",
            stage="stage2b",
            task_revision=5,
            status="locked",
            created_at=now(),
            execution_code_ref=ref,
            source_hashes=hashes(roots.code),
            governance_main_commit="e8f4e6888d1f9eec6f9f1384c485fa48fe671afe",
            code_base_commit="ddd6a02a8f423e5359091a91808e7dc23d4474d1",
            authorization="Direct local user instruction Stage 2B revision 5, Codex transcription in Issue 10 #issuecomment-7849995858",
            engineering_spec_ref="issue10_stage2b_convergence_engineering_spec.md",
            engineering_spec_sha256="d3acf5bc370b4ab72be77eaae099b9e787389f6127a1397338e85868d028189f",
            execution_mode="launch_and_handoff",
            mode="COMPUTATIONAL_AI",
            track_b=track_b,
            jobs=jobs,
            protocol_scope="exploratory, single seed, source-only selection",
            training_budget_seconds=47520,
            gpu_budget_seconds=50400,
            postprocessing_seconds=2880,
            preflight_charged_seconds=elapsed,
            max_retries_per_run=1,
            disk_cap_gib=15,
            free_floor_gib=25,
            python=sys.version,
            packages={
                n: md.version(n)
                for n in (
                    "torch",
                    "transformers",
                    "scikit-learn",
                    "numpy",
                    "psutil",
                    "tokenizers",
                    "safetensors",
                )
            },
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(),
            offline=OFFLINE_ENV,
            performance_sha256=sha(report / "performance_lock.json"),
        )
        write_json(report / "run_plan.json", plan)
        write_json(
            report / "launch_lock.json",
            dict(
                task_revision=5,
                plan_sha256=sha(report / "run_plan.json"),
                execution_code_ref=ref,
                created_at=now(),
            ),
        )
        print("SEALED", sha(report / "run_plan.json"), elapsed, flush=True)


if __name__ == "__main__":
    main()
