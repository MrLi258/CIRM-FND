"""Stage 1 offline verification, GPU throughput/smoke check, and sealed run_plan builder."""
from __future__ import annotations

import gc
import math
import os
import random
import subprocess
import time
from pathlib import Path

from .data import DampedDomainSampler, build_tokenized_split, load_split_records, verify_encoder_lock
from .model import load_base_encoder
from .resources import OFFLINE_ENV, check_storage
from .runner import seed_all
from .stage1_cf import build_source_domain_lexicon, mask_domain_tokens
from .stage1_model import CIRMv2Stage1Model, compute_stage1_loss
from .stage1_runner import STAGE1_GPU_SECONDS, build_stage1_model, evaluate_stage1_split, stage1_roots
from .status_io import now, sha, write_json

os.environ.update(OFFLINE_ENV)

# Stage 1 priority execution order: Weibo21 3 folds first (~1.8h), then En-3 politifact & gossipcop, then covid.
STAGE1_FOLDS = [
    ("weibo21", "weibo21_lodo_v1", "entertainment", 8),
    ("weibo21", "weibo21_lodo_v1", "disasters", 8),
    ("weibo21", "weibo21_lodo_v1", "finance", 8),
    ("en3", "en3_m3fend_lodo_v1", "politifact", 2),
    ("en3", "en3_m3fend_lodo_v1", "gossipcop", 2),
    ("en3", "en3_m3fend_lodo_v1", "covid", 2),
]

# Reused exact matched Stage 0 M0 anchors (zero extra GPU hours!)
STAGE0_REUSED_M0 = {
    ("weibo21", "disasters"): "reports/issue-10/issue-10_s0_weibo21_disasters_S0_plain_s2021_r01/run_manifest.json",
    ("weibo21", "finance"): "reports/issue-10/issue-10_s0_weibo21_finance_S0_plain_s2021_r01/run_manifest.json",
    ("en3", "covid"): "reports/issue-10/issue-10_s0_en3_covid_S0_plain_s2021_r01/run_manifest.json",
    ("en3", "gossipcop"): "reports/issue-10/issue-10_s0_en3_gossipcop_S0_plain_s2021_r01/run_manifest.json",
    ("en3", "politifact"): "reports/issue-10/issue-10_s0_en3_politifact_S0_plain_s2021_r01/run_manifest.json",
}

# Matched recipe locked identically to Stage 0 (same logical batch_size & update budget;
# weibo21 micro-bucket encoder_token_budget=8192 preserves exact B=128 gradients with >=4 GiB free VRAM under CF-Mask)
LOCKED_DATASET_RECIPE = {
    "weibo21": {
        "batch_size": 128,
        "encoder_token_budget": 8192,
        "grad_checkpointing": True,
        "max_epochs": 20,
        "patience": 5,
        "max_steps_per_epoch": None,
    },
    "en3": {
        "batch_size": 64,
        "encoder_token_budget": 8192,
        "grad_checkpointing": True,
        "max_epochs": 12,
        "patience": 4,
        "max_steps_per_epoch": 128,
    },
}


def stage1_source_hashes(code_root: Path) -> dict[str, str]:
    rels = [
        "issue10/__init__.py",
        "issue10/status_io.py",
        "issue10/resources.py",
        "issue10/data.py",
        "issue10/model.py",
        "issue10/runner.py",
        "issue10/stage1_cf.py",
        "issue10/stage1_model.py",
        "issue10/stage1_runner.py",
        "issue10/stage1_preflight.py",
        "issue10/stage1_console.py",
        "START_ISSUE10_STAGE1.cmd",
        "scripts/run_issue10_stage1_console.ps1",
        "scripts/start_issue10_stage1_from_explorer.ps1",
        "CIRM-FND/variants/cirm_v2_loramoe_anchor_v1/METHOD.md",
        "CIRM-FND/variants/cirm_v2_cfmask_v1/METHOD.md",
        "CIRM-FND/variants/cirm_v2_full_v1/METHOD.md",
        "requirements-lock.txt",
    ]
    return {rel: sha(code_root / rel) for rel in rels if (code_root / rel).is_file()}


def _base_cfg(ds: str, proto: str, dom: str, num_domains: int) -> dict:
    rec = LOCKED_DATASET_RECIPE[ds]
    return {
        "seed": 2021,
        "split_seed": 2021,
        "dataset": ds,
        "protocol": proto,
        "target_domain": dom,
        "num_domains": num_domains,
        "lora_start_layer": 6,
        "mix_layers": 6,
        "dropout": 0.1,
        "lora_dropout": 0.1,
        "lr": 2e-4,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "grad_clip": 1.0,
        "use_bf16": True,
        "sampler_gamma": 0.0,  # Exact 1:1 balanced domain sampling (validated in Stage 0 S0_plain)
        **rec,
    }


def cell_configs(ds: str, proto: str, dom: str, num_domains: int) -> dict[str, dict]:
    b = _base_cfg(ds, proto, dom, num_domains)
    m0 = {
        **b,
        "cell": "M0_plain",
        "variant_id": "cirm_v2_s0_plain_v1",
        "arch": "stage0_plain",
        "lora_r": 24,
        "lora_alpha": 48.0,
    }
    m1_base = {
        **b,
        "arch": "stage1_loramoe",
        "r_attn": 8,
        "alpha_attn": 16.0,
        "num_experts": 4,
        "top_k": 2,
        "r_expert": 12,
        "alpha_expert": 24.0,
        "router_noise_std": 0.1,
        "drop_expert_prob": 0.10,
        "adapter_drop_prob": 0.25,
        "bal_weight": 0.01,
        "orth_weight": 0.01,
        "tr_weight": 0.05,
        "use_cf_mask": False,
        "cf_pred_weight": 0.0,
        "cf_route_weight": 0.0,
        "vrex_weight": 0.0,
        "vrex_warmup_epochs": 2,
        "label_smoothing": 0.0,
        "logit_l2": 0.0,
    }
    m1 = {**m1_base, "cell": "M1_loramoe", "variant_id": "cirm_v2_loramoe_anchor_v1"}
    m2 = {
        **m1_base,
        "cell": "M2_cfmask",
        "variant_id": "cirm_v2_cfmask_v1",
        "use_cf_mask": True,
        "cf_lexicon_top_k": 400,
        "cf_lexicon_min_df": 15,
        "cf_lexicon_max_df_frac": 0.55,
        "cf_sub_frac": 0.25,
        "cf_p_mask": 0.45,
        "cf_in_mask": 0.10,
        "cf_max_frac": 0.35,
        "cf_pred_weight": 0.30,
        "cf_route_weight": 0.10,
    }
    m3 = {
        **m2,
        "cell": "M3_full",
        "variant_id": "cirm_v2_full_v1",
        "vrex_weight": 0.50,
        "vrex_warmup_epochs": 2,
        "label_smoothing": 0.02,
        "logit_l2": 1e-4,
    }
    return {"M0_plain": m0, "M1_loramoe": m1, "M2_cfmask": m2, "M3_full": m3}


def _smoke_and_measure(roots, ds: str, proto: str, dom: str, num_domains: int, device) -> dict:
    import torch

    lock = verify_encoder_lock(roots.asset, ds)
    enc, tok, _, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    tr = build_tokenized_split(roots.asset, ds, proto, dom, "source_train", tok, capacity=cap, allow_target=False)
    va = build_tokenized_split(roots.asset, ds, proto, dom, "source_val", tok, capacity=cap, allow_target=False)
    lex = build_source_domain_lexicon(tr, tok, top_k=400, min_df=15, max_global_df_frac=0.55)
    dom_set = set(lex["token_ids"])
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    mask_id = int(tok.mask_token_id)

    cfgs = cell_configs(ds, proto, dom, num_domains)
    out_summary = {"dataset": ds, "probe_fold": dom, "lexicon_top15": [x["token"] for x in lex["top40_preview"][:15]], "cells": {}}

    # Smoke M1 (no CF) and M3 (full: MoE + CF-Mask + VREx + calibration)
    for cell_key in ("M1_loramoe", "M3_full"):
        cfg = cfgs[cell_key]
        seed_all(2021)
        enc_c, _, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
        model = build_stage1_model(enc_c, tok, cfg, device, grad_checkpointing=True)
        w_layer = cfg["lora_start_layer"]
        base_w = model.encoder.encoder.layer[w_layer].intermediate.dense.base.weight.detach().cpu().clone()
        lora_w = model.encoder.encoder.layer[w_layer].intermediate.dense.lora_b.detach().cpu().clone()

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
        sampler = DampedDomainSampler(tr.records, tr.domain_mapping, batch_size=cfg["batch_size"], seed=2021, gamma=0.0)
        cf_rng = random.Random(2021 + 1337)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        step_times = []
        for step in range(4):
            st0 = time.perf_counter()
            ix = sampler.next()
            opt.zero_grad(set_to_none=True)
            raw_chunks = [tr.doc_chunks[i] for i in ix]
            d_list = [tr.d[i] for i in ix]
            y_t = torch.tensor([tr.y[i] for i in ix], device=device)
            d_t = torch.tensor(d_list, device=device)
            drop_now = (step == 3)  # Exercise both active (steps 0-2) and dropped (step 3) paths!
            out = model.forward_chunks(raw_chunks, device, drop_adapters=drop_now)
            cf_out, cf_idx = None, None
            if cfg["use_cf_mask"] and not drop_now:
                cand_pos = list(range(0, len(ix), 4))
                masked_sub, hit, _ = mask_domain_tokens(
                    [raw_chunks[p] for p in cand_pos],
                    dom_set,
                    mask_token_id=mask_id,
                    special_ids=special_ids,
                    p_mask=cfg["cf_p_mask"],
                    max_frac=cfg["cf_max_frac"],
                    rng=cf_rng,
                )
                hits = [k for k, h in enumerate(hit) if h]
                if hits:
                    cf_out = model.forward_chunks([masked_sub[k] for k in hits], device, drop_adapters=False)
                    cf_idx = torch.tensor([cand_pos[k] for k in hits], device=device, dtype=torch.long)
            loss, _ = compute_stage1_loss(
                out,
                y_t,
                d_t,
                num_domains,
                label_smoothing=cfg["label_smoothing"],
                logit_l2=cfg["logit_l2"],
                bal_weight=cfg["bal_weight"],
                orth_weight=cfg["orth_weight"],
                tr_weight=cfg["tr_weight"],
                vrex_weight=cfg["vrex_weight"],
                cf_out=cf_out,
                cf_subset_idx=cf_idx,
                cf_pred_weight=cfg["cf_pred_weight"],
                cf_route_weight=cfg["cf_route_weight"],
            )
            assert torch.isfinite(loss), f"Nonfinite smoke loss on {ds}/{cell_key}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            step_times.append(time.perf_counter() - st0)

        base_delta = float((model.encoder.encoder.layer[w_layer].intermediate.dense.base.weight.detach().cpu() - base_w).abs().max().item())
        lora_delta = float((model.encoder.encoder.layer[w_layer].intermediate.dense.lora_b.detach().cpu() - lora_w).abs().max().item())
        assert base_delta == 0.0 and lora_delta > 0.0

        # Reload check on first 128 source_val samples
        va_sub = type(va)(
            records=va.records[:128],
            doc_chunks=va.doc_chunks[:128],
            y=va.y[:128],
            d=va.d[:128],
            body_lengths=va.body_lengths[:128],
            domain_mapping=va.domain_mapping,
            split_info=va.split_info,
        )
        _, p1, routing = evaluate_stage1_split(model, va_sub, device)
        saved = model.trainable_state_dict()
        enc_r, _, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
        model_r = build_stage1_model(enc_r, tok, cfg, device, grad_checkpointing=False)
        model_r.load_trainable_state_dict(saved)
        _, p2, _ = evaluate_stage1_split(model_r, va_sub, device)
        reload_diff = max(abs(a["logit"] - b["logit"]) for a, b in zip(p1, p2, strict=True))
        assert reload_diff <= 1e-4, f"Smoke reload diff too high: {reload_diff}"

        peak_alloc = torch.cuda.max_memory_allocated(device) / (2**30)
        free_b, total_b = torch.cuda.mem_get_info(device)
        mean_step = sum(step_times[1:]) / len(step_times[1:])
        raw_steps = math.ceil(len(tr.records) / cfg["batch_size"])
        steps_ep = min(raw_steps, cfg["max_steps_per_epoch"]) if cfg["max_steps_per_epoch"] else raw_steps
        est_ep_s = mean_step * steps_ep

        out_summary["cells"][cell_key] = {
            "param_counts": model.parameter_counts(),
            "mean_step_seconds": round(mean_step, 3),
            "steps_per_epoch": steps_ep,
            "est_epoch_seconds": round(est_ep_s, 1),
            "peak_allocated_gib": round(peak_alloc, 2),
            "free_gib": round(free_b / (2**30), 2),
            "total_gib": round(total_b / (2**30), 2),
            "base_delta": base_delta,
            "lora_delta": round(lora_delta, 6),
            "reload_max_diff": reload_diff,
            "routing_smoke": routing,
        }
        print(
            f"[stage1-smoke] {ds:7s} {cell_key:10s} | step={mean_step:.2f}s est_ep={est_ep_s:.0f}s "
            f"| peak={peak_alloc:.2f}GiB | effE={routing['mean_effective_experts']:.2f}/4 "
            f"| reload={reload_diff:.2e} | trainable={model.parameter_counts()['trainable']/1e6:.2f}M",
            flush=True,
        )
        del model, model_r, enc_c, enc_r, opt
        gc.collect()
        torch.cuda.empty_cache()

    del enc
    gc.collect()
    torch.cuda.empty_cache()
    return out_summary


def main() -> int:
    import torch

    roots = stage1_roots()
    roots.out.mkdir(parents=True, exist_ok=True)
    roots.report.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(roots.out.parent / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out.parent / "cache/torch")
    storage = check_storage(roots)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 required for Stage 1 preflight")
    device = torch.device("cuda:0")

    # 1) Offline verification of all 6 folds & encoders
    locks = {"weibo21": verify_encoder_lock(roots.asset, "weibo21"), "en3": verify_encoder_lock(roots.asset, "en3")}
    fold_manifests = {}
    for ds, proto, dom, _ in STAGE1_FOLDS:
        _, _, tr_info = load_split_records(roots.asset, ds, proto, dom, "source_train", allow_target=False)
        _, _, va_info = load_split_records(roots.asset, ds, proto, dom, "source_val", allow_target=False)
        fold_manifests[(ds, dom)] = {
            "source_train_manifest_sha256": tr_info["manifest_sha256"],
            "source_val_manifest_sha256": va_info["manifest_sha256"],
        }

    # 2) Real GPU smoke & throughput check on representative weibo21/disasters and en3/politifact
    t_pre = time.perf_counter()
    w_smoke = _smoke_and_measure(roots, "weibo21", "weibo21_lodo_v1", "disasters", 8, device)
    e_smoke = _smoke_and_measure(roots, "en3", "en3_m3fend_lodo_v1", "politifact", 2, device)
    preflight_sec = time.perf_counter() - t_pre

    # Estimate typical total GPU hours across all 19 runs (1 M0 entertainment + 6 M1 + 6 M2 + 6 M3)
    w_m1 = w_smoke["cells"]["M1_loramoe"]["est_epoch_seconds"]
    w_m3 = w_smoke["cells"]["M3_full"]["est_epoch_seconds"]
    e_m1 = e_smoke["cells"]["M1_loramoe"]["est_epoch_seconds"]
    e_m3 = e_smoke["cells"]["M3_full"]["est_epoch_seconds"]
    # Typical epochs: Weibo21 ~11 ep, En-3 ~9.5 ep; en3/covid is ~1.6x longer than politifact due to gossipcop+politifact docs
    est_typical_sec = (
        preflight_sec
        + 10 * 50.0  # M0 entertainment (~10 ep * 50s)
        + 3 * 11 * (w_m1 + 2 * w_m3)
        + 9.5 * (1.0 + 0.75 + 1.55) * (e_m1 + 2 * e_m3)
    )

    perf_doc = {
        "attempt_id": "issue-10",
        "stage": "stage1",
        "measured_at": now(),
        "gpu_name": torch.cuda.get_device_name(0),
        "preflight_charged_seconds": preflight_sec,
        "storage": storage,
        "weibo21_smoke": w_smoke,
        "en3_smoke": e_smoke,
        "estimated_typical_hours": round(est_typical_sec / 3600.0, 2),
        "authorized_stage1_gpu_budget_hours": STAGE1_GPU_SECONDS / 3600.0,
    }
    write_json(roots.report / "performance_lock.json", perf_doc)

    # 3) Seal run_plan.json (19 jobs: M0 on entertainment + M1, M2, M3 across all 6 folds)
    exec_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=roots.code, text=True).strip()
    jobs = []
    order = 0
    for fidx, (ds, proto, dom, nd) in enumerate(STAGE1_FOLDS):
        cfgs = cell_configs(ds, proto, dom, nd)
        cells = ["M0_plain", "M1_loramoe", "M2_cfmask", "M3_full"] if (ds, dom) not in STAGE0_REUSED_M0 else ["M1_loramoe", "M2_cfmask", "M3_full"]
        for ck in cells:
            c = cfgs[ck]
            rid = f"issue-10_s1_{ds}_{dom}_{ck}_s2021_r01"
            jobs.append(
                {
                    "id": rid,
                    "order": order,
                    "fold_index": fidx,
                    "action": "train",
                    "cfg": c,
                    "encoder_lock": locks[ds],
                    **fold_manifests[(ds, dom)],
                }
            )
            order += 1

    plan = {
        "attempt_id": "issue-10",
        "stage": "stage1",
        "task_revision": 2,
        "status": "locked",
        "created_at": now(),
        "execution_code_ref": exec_sha,
        "source_hashes": stage1_source_hashes(roots.code),
        "gpu_budget_seconds": STAGE1_GPU_SECONDS,
        "preflight_charged_seconds": preflight_sec,
        "max_retries_per_run": 1,
        "reused_stage0_m0_anchors": {f"{k[0]}/{k[1]}": v for k, v in STAGE0_REUSED_M0.items()},
        "offline_queue_stages": ["training", "source_validation", "routing_audit", "checkpoint_acceptance"],
        "deferred_until_user_resume": ["target_evaluation", "stage1_ablation_and_mechanism_analysis", "registry_update"],
        "jobs": jobs,
    }
    plan_path = roots.report / "run_plan.json"
    write_json(plan_path, plan)
    plan_sha = sha(plan_path)
    write_json(
        roots.report / "launch_lock.json",
        {
            "attempt_id": "issue-10",
            "stage": "stage1",
            "task_revision": 2,
            "locked_at": now(),
            "execution_code_ref": exec_sha,
            "plan_sha256": plan_sha,
            "total_jobs": len(jobs),
            "gpu_budget_hours": STAGE1_GPU_SECONDS / 3600.0,
        },
    )
    print(
        f"\n[DONE] Stage 1 preflight ({preflight_sec:.1f}s) | {len(jobs)} jobs sealed | "
        f"est_typical={est_typical_sec/3600:.2f}h / {STAGE1_GPU_SECONDS/3600:.2f}h | plan_sha={plan_sha[:16]}...",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
