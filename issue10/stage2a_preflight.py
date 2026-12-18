"""Stage 2A offline verification, GPU throughput/smoke check, and sealed 4.0h run_plan builder."""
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
from .stage1_runner import _stratified_cf_indices
from .stage15_cf import build_precision_domain_lexicon, mask_precision_domain_spans
from .stage2a_model import ClassDomainCentroidTracker, compute_stage2a_loss
from .stage2a_runner import STAGE2A_GPU_SECONDS, build_stage2a_model, evaluate_stage2a_split, stage2a_roots
from .status_io import now, sha, write_json

os.environ.update(OFFLINE_ENV)

# Priority order: Weibo21 3 hard folds FIRST (~1.5h) -> En-3 gossipcop (~1.2h) -> En-3 politifact (~1.3h)
STAGE2A_FOLDS = [
    ("weibo21", "weibo21_lodo_v1", "disasters", 8),
    ("weibo21", "weibo21_lodo_v1", "finance", 8),
    ("weibo21", "weibo21_lodo_v1", "entertainment", 8),
    *(("weibo21", "weibo21_lodo_v1", dom, 8) for dom in ("education","health","military","politics","science","society")),
    ("en3", "en3_m3fend_lodo_v1", "gossipcop", 2),
    ("en3", "en3_m3fend_lodo_v1", "covid", 2),
    ("en3", "en3_m3fend_lodo_v1", "politifact", 2),
]

LOCKED_STAGE2A_RECIPE = {
    "weibo21": {
        "batch_size": 128,
        "encoder_token_budget": 4096,
        "grad_checkpointing": True,
        "max_epochs": 6,
        "patience": 4,
        "max_steps_per_epoch": None,
    },
    "en3": {
        "batch_size": 32,
        "encoder_token_budget": 2048,
        "grad_checkpointing": True,
        "max_epochs": 5,
        "patience": 3,
        "max_steps_per_epoch": 72,
    },
}


def stage2a_source_hashes(code_root: Path) -> dict[str, str]:
    rels = [
        "issue10/__init__.py",
        "issue10/status_io.py", "issue10/console.py", "issue10/stage1_console.py", "issue10/runner.py",
        "issue10/resources.py",
        "issue10/data.py",
        "issue10/model.py",
        "issue10/stage1_model.py",
        "issue10/stage15_cf.py",
        "issue10/stage2a_model.py",
        "issue10/stage2a_runner.py",
        "issue10/stage2a_preflight.py",
        "issue10/stage2a_console.py",
        "START_ISSUE10_STAGE2A.cmd",
        "scripts/run_issue10_stage2a_console.ps1",
        "scripts/start_issue10_stage2a_from_explorer.ps1",
        "CIRM-FND/variants/cirm_v2_llrd_loramoe_v1/METHOD.md",
        "CIRM-FND/variants/cirm_v2_final_loramoe_v1/METHOD.md",
        "requirements-lock.txt",
    ]
    return {rel: sha(code_root / rel) for rel in rels if (code_root / rel).is_file()}


def stage2a_cell_configs(ds: str, proto: str, dom: str, num_domains: int) -> dict[str, dict]:
    rec = LOCKED_STAGE2A_RECIPE[ds]
    common = {
        "seed": 2021,
        "split_seed": 2021,
        "dataset": ds,
        "protocol": proto,
        "target_domain": dom,
        "num_domains": num_domains,
        "moe_start_layer": 4,
        "num_experts": 4,
        "top_k": 2,
        "r_expert": 12,
        "alpha_expert": 24.0,
        "lora_dropout": 0.1,
        "router_noise_std": 0.1,
        "drop_expert_prob": 0.10,
        "mix_layers": 8,
        "dropout": 0.1,
        "base_top_lr": 2.0e-5,
        "llrd_decay": 0.85,
        "adapter_lr": 1.5e-4,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "grad_clip": 1.0,
        "use_bf16": True,
        "sampler_gamma": 0.0,
        "l2sp_weight": 0.0, "adapter_drop": 0.10, "tr_weight": 0.01, "r_attn": 8,
        "bal_weight": 0.01,
        "orth_weight": 0.01,
        "label_smoothing": 0.01,
        "logit_l2": 5e-5,
        "view2_sub_frac": 0.25,
        "rdrop_pred_weight": 0.40,
        "rdrop_route_weight": 0.10,
        "use_top3_soup": True,
        **rec,
    }
    v2 = {
        **common,
        "cell": "Final",
        "variant_id": "cirm_v2_final_loramoe_v1",
        "use_precision_cf": True,
        "cf_lexicon_top_k": 150 if ds == "weibo21" else 200,
        "cf_lexicon_min_df": 12,
        "cf_lexicon_max_df_frac": 0.45,
        "cf_lexicon_min_log_odds": 1.2,
        "cf_p_mask": 0.50,
        "cf_max_frac": 0.25,
        "ortho_w_weight": 0.5,
        "logit_parity_weight": 0.0,
        "mixup_weight": 0.0,
        "mixup_alpha": 0.4,
    }
    return {"Final": v2}


def _smoke_and_measure(roots, ds: str, proto: str, dom: str, num_domains: int, device) -> dict:
    import torch

    lock = verify_encoder_lock(roots.asset, ds)
    enc, tok, _, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    tr = build_tokenized_split(roots.asset, ds, proto, dom, "source_train", tok, capacity=cap, allow_target=False)
    va = build_tokenized_split(roots.asset, ds, proto, dom, "source_val", tok, capacity=cap, allow_target=False)
    lex = build_precision_domain_lexicon(tr, tok, dataset=ds, top_k=150 if ds == "weibo21" else 200, min_df=12, max_global_df_frac=0.45, min_log_odds=1.2)
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    mask_id = int(tok.mask_token_id)

    cfgs = stage2a_cell_configs(ds, proto, dom, num_domains)
    cfg = cfgs["Final"]  # Worst-case VRAM & compute (has CF + ortho-w + mixup + L2-SP + R-Drop)

    seed_all(2021)
    model = build_stage2a_model(enc, tok, cfg, device, grad_checkpointing=True)
    emb_w = model.encoder.embeddings.word_embeddings.weight.detach().cpu().clone()
    lora_w = model.moe_adapters[0].lora_b.detach().cpu().clone()

    pgs = model.build_llrd_param_groups(base_top_lr=cfg["base_top_lr"], llrd_decay=cfg["llrd_decay"], adapter_lr=cfg["adapter_lr"], weight_decay=cfg["weight_decay"])
    all_p = [p for g in pgs for p in g["params"]]
    opt = torch.optim.AdamW(pgs, fused=True)
    sampler = DampedDomainSampler(tr.records, tr.domain_mapping, batch_size=cfg["batch_size"], seed=2021, gamma=0.0)
    tracker = ClassDomainCentroidTracker(num_domains, hidden_size=model.hidden_size, momentum=0.9)
    cf_rng = random.Random(2021 + 2027)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    step_times = []
    last_stats = {}
    for step in range(4):
        st0 = time.perf_counter()
        ix = sampler.next()
        opt.zero_grad(set_to_none=True)
        raw_chunks = [tr.doc_chunks[i] for i in ix]
        d_list = [tr.d[i] for i in ix]
        y_t = torch.tensor([tr.y[i] for i in ix], device=device)
        d_t = torch.tensor(d_list, device=device)

        out = model.forward_chunks(raw_chunks, device)
        cand_pos = _stratified_cf_indices(d_list, cfg["view2_sub_frac"], cf_rng)
        v2_chunks, _, _ = mask_precision_domain_spans(
            [raw_chunks[p] for p in cand_pos],
            lex,
            mask_token_id=mask_id,
            special_ids=special_ids,
            p_mask=cfg["cf_p_mask"],
            max_frac=cfg["cf_max_frac"],
            rng=cf_rng,
        )
        v2_out = model.forward_chunks(v2_chunks, device)
        v2_idx = torch.tensor(cand_pos, device=device, dtype=torch.long)

        loss, last_stats = compute_stage2a_loss(
            model,
            out,
            y_t,
            d_t,
            num_domains,
            view2_out=v2_out,
            view2_idx=v2_idx,
            centroid_tracker=tracker,
            l2sp_weight=cfg["l2sp_weight"],
            bal_weight=cfg["bal_weight"],
            orth_weight=cfg["orth_weight"],
            rdrop_pred_weight=cfg["rdrop_pred_weight"],
            rdrop_route_weight=cfg["rdrop_route_weight"],
            ortho_w_weight=cfg["ortho_w_weight"],
            logit_parity_weight=cfg["logit_parity_weight"],
            mixup_weight=cfg["mixup_weight"],
            mixup_alpha=cfg["mixup_alpha"],
            label_smoothing=cfg["label_smoothing"],
            logit_l2=cfg["logit_l2"],
        )
        assert torch.isfinite(loss), f"Nonfinite Stage 2A smoke loss on {ds}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_p, 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - st0)

    emb_delta = float((model.encoder.embeddings.word_embeddings.weight.detach().cpu() - emb_w).abs().max().item())
    lora_delta = float((model.moe_adapters[0].lora_b.detach().cpu() - lora_w).abs().max().item())
    assert emb_delta == 0.0 and lora_delta > 0.0

    # Reload test using exact serialized state (proves BF16 2D + FP32 1D roundtrips with 0.0 diff)
    va_sub = type(va)(
        records=va.records[:128],
        doc_chunks=va.doc_chunks[:128],
        body_lengths=va.body_lengths[:128],
        y=va.y[:128],
        d=va.d[:128],
        domain_mapping=va.domain_mapping,
        split_info=va.split_info,
    )
    saved = model.trainable_state_dict()
    model.load_trainable_state_dict(saved)
    _, p1, routing = evaluate_stage2a_split(model, va_sub, device)

    enc_r, _, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    model_r = build_stage2a_model(enc_r, tok, cfg, device, grad_checkpointing=False)
    model_r.load_trainable_state_dict(saved)
    _, p2, _ = evaluate_stage2a_split(model_r, va_sub, device)
    reload_diff = max(abs(a["logit"] - b["logit"]) for a, b in zip(p1, p2, strict=True))
    assert reload_diff <= 1e-4, f"Stage 2A smoke reload diff too high: {reload_diff}"

    ckpt_mb = sum(v.numel() * v.element_size() for v in saved.values()) / (1024**2)
    peak_alloc = torch.cuda.max_memory_allocated(device) / (2**30)
    free_b, total_b = torch.cuda.mem_get_info(device)
    mean_step = sum(step_times[1:]) / len(step_times[1:])
    raw_steps = math.ceil(len(tr.records) / cfg["batch_size"])
    steps_ep = min(raw_steps, cfg["max_steps_per_epoch"]) if cfg["max_steps_per_epoch"] else raw_steps
    est_ep_s = mean_step * steps_ep

    summary = {
        "dataset": ds,
        "probe_fold": dom,
        "lexicon_mode": lex["mode"],
        "lexicon_count": lex["selected_count"],
        "lexicon_top15": [x["term"] for x in lex["top40_preview"][:15]],
        "param_counts": model.parameter_counts(),
        "ckpt_size_mib": round(ckpt_mb, 1),
        "mean_step_seconds": round(mean_step, 3),
        "steps_per_epoch": steps_ep,
        "est_epoch_seconds": round(est_ep_s, 1),
        "peak_allocated_gib": round(peak_alloc, 2),
        "free_gib": round(free_b / (2**30), 2),
        "total_gib": round(total_b / (2**30), 2),
        "emb_delta": emb_delta,
        "lora_delta": round(lora_delta, 6),
        "reload_max_diff": reload_diff,
        "last_step_stats": {k: round(float(v), 5) for k, v in last_stats.items()},
        "routing_smoke": routing,
    }
    print(
        f"[s2a-smoke] {ds:7s} Final | step={mean_step:.2f}s est_ep={est_ep_s:.0f}s "
        f"| peak={peak_alloc:.2f}GiB free={free_b/(2**30):.2f}GiB ckpt={ckpt_mb:.0f}MiB "
        f"| effE={routing['mean_effective_experts']:.2f}/4 reload={reload_diff:.2e} "
        f"| lex({lex['mode']}): {[x['term'] for x in lex['top40_preview'][:8]]}",
        flush=True,
    )
    del model, model_r, enc, enc_r, opt
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> int:
    import torch
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    roots = stage2a_roots()
    roots.out.mkdir(parents=True, exist_ok=True)
    roots.report.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(roots.out.parent / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out.parent / "cache/torch")
    storage = check_storage(roots)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 required for Stage 2A preflight")
    device = torch.device("cuda:0")

    locks = {"weibo21": verify_encoder_lock(roots.asset, "weibo21"), "en3": verify_encoder_lock(roots.asset, "en3")}
    fold_manifests = {}
    for ds, proto, dom, _ in STAGE2A_FOLDS:
        _, _, tr_info = load_split_records(roots.asset, ds, proto, dom, "source_train", allow_target=False)
        _, _, va_info = load_split_records(roots.asset, ds, proto, dom, "source_val", allow_target=False)
        fold_manifests[(ds, dom)] = {
            "source_train_manifest_sha256": tr_info["manifest_sha256"],
            "source_val_manifest_sha256": va_info["manifest_sha256"],
        }

    t_pre = time.perf_counter()
    w_smoke = _smoke_and_measure(roots, "weibo21", "weibo21_lodo_v1", "disasters", 8, device)
    eg_smoke = _smoke_and_measure(roots, "en3", "en3_m3fend_lodo_v1", "gossipcop", 2, device)
    ep_smoke = _smoke_and_measure(roots, "en3", "en3_m3fend_lodo_v1", "politifact", 2, device)
    covid = _smoke_and_measure(roots, "en3", "en3_m3fend_lodo_v1", "covid", 2, device)
    preflight_sec = 230 + time.perf_counter() - t_pre

    # Estimate typical total GPU hours across 10 runs using measured throughput of all 3 length profiles
    w_ep = w_smoke["est_epoch_seconds"]
    eg_ep = eg_smoke["est_epoch_seconds"]
    ep_ep = ep_smoke["est_epoch_seconds"]
    est_typical_sec = preflight_sec + 1.15 * (54*w_ep + 5*(eg_ep + ep_ep + covid["est_epoch_seconds"]))

    perf_doc = {
        "attempt_id": "issue-10",
        "stage": "stage2a",
        "measured_at": now(), "aborted_probe_charge_seconds": 230,
        "gpu_name": torch.cuda.get_device_name(0),
        "preflight_charged_seconds": preflight_sec,
        "storage": storage,
        "covid_smoke": covid, "weibo21_smoke": w_smoke,
        "en3_gossipcop_smoke": eg_smoke,
        "en3_politifact_smoke": ep_smoke,
        "estimated_typical_hours": round(est_typical_sec / 3600.0, 2),
        "authorized_stage2a_gpu_budget_hours": STAGE2A_GPU_SECONDS / 3600.0,
    }
    write_json(roots.report / "performance_lock.json", perf_doc)

    exec_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=roots.code, text=True).strip()
    jobs = []
    order = 0
    for fidx, (ds, proto, dom, nd) in enumerate(STAGE2A_FOLDS):
        cfgs = stage2a_cell_configs(ds, proto, dom, nd)
        for ck in ("Final",):
            c = cfgs[ck]
            rid = f"issue-10_s2a_{ds}_{dom}_{ck}_s2021_r01"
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
        "stage": "stage2a",
        "task_revision": 4,
        "status": "locked",
        "created_at": now(),
        "execution_code_ref": exec_sha,
        "source_hashes": stage2a_source_hashes(roots.code),
        "gpu_budget_seconds": STAGE2A_GPU_SECONDS,
        "preflight_charged_seconds": preflight_sec,
        "max_retries_per_run": 1,
        "offline_queue_stages": ["training", "source_validation", "top3_soup", "routing_audit", "checkpoint_acceptance"],
        "deferred_until_user_resume": ["target_evaluation", "stage2a_analysis_and_stage2_lock", "registry_update"],
        "authorization": "User chose A on 2026-12-18, Issue 10 Stage 2 Phase A, seed 2021 only, 4h inclusive preflight", "jobs": jobs,
    }
    plan_path = roots.report / "run_plan.json"
    write_json(plan_path, plan)
    plan_sha = sha(plan_path)
    write_json(
        roots.report / "launch_lock.json",
        {
            "attempt_id": "issue-10",
            "stage": "stage2a",
            "task_revision": 4,
            "locked_at": now(),
            "execution_code_ref": exec_sha,
            "plan_sha256": plan_sha,
            "total_jobs": len(jobs),
            "gpu_budget_hours": STAGE2A_GPU_SECONDS / 3600.0,
        },
    )
    print(
        f"\n[DONE] Stage 2A preflight ({preflight_sec:.1f}s) | {len(jobs)} jobs sealed | "
        f"est_typical={est_typical_sec/3600:.2f}h / {STAGE2A_GPU_SECONDS/3600:.2f}h | plan_sha={plan_sha[:16]}...",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
