"""Finite offline Stage 1 queue and single-run worker for Issue #10 (Scheme B LoRA-MoE)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

from .data import (
    DampedDomainSampler,
    build_tokenized_split,
    compute_metrics,
    verify_encoder_lock,
)
from .model import CIRMv2Model, compute_stage0_loss, load_base_encoder
from .resources import (
    OFFLINE_ENV,
    BudgetStop,
    GPULedger,
    Roots,
    WorkerGuard,
    atomic_torch_save,
    check_storage,
    process_identity,
    queue_ownership,
)
from .runner import capture_rng, cosine_lr_multiplier, evaluate_split, restore_rng, seed_all
from .stage1_cf import build_source_domain_lexicon, mask_domain_tokens
from .stage1_model import CIRMv2Stage1Model, compute_stage1_loss, routing_health_summary
from .status_io import append_jsonl, now, read_json, sha, write_json, write_jsonl

os.environ.update(OFFLINE_ENV)

STAGE1_GPU_SECONDS = int(9.5 * 3600)  # Authorized Stage 1 GPU cap: 9.5 hours (within Issue #10 6-10h plan)


def stage1_roots() -> Roots:
    base = Roots.create()
    return Roots(
        code=base.code,
        asset=base.asset,
        out=base.out / "stage1",
        report=base.report / "stage1",
    )


def build_stage1_model(enc, tok, cfg: dict, device, *, grad_checkpointing: bool):
    if cfg["arch"] == "stage0_plain":
        return CIRMv2Model(
            enc,
            pad_token_id=tok.pad_token_id,
            lora_start_layer=cfg["lora_start_layer"],
            lora_r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            mix_layers=cfg["mix_layers"],
            head_type="linear",
            logit_init_scale=8.0,
            dropout=cfg["dropout"],
            encoder_token_budget=cfg["encoder_token_budget"],
            use_bf16=cfg["use_bf16"],
            grad_checkpointing=grad_checkpointing,
        ).to(device)
    if cfg["arch"] == "stage1_loramoe":
        return CIRMv2Stage1Model(
            enc,
            pad_token_id=tok.pad_token_id,
            lora_start_layer=cfg["lora_start_layer"],
            r_attn=cfg["r_attn"],
            alpha_attn=cfg["alpha_attn"],
            num_experts=cfg["num_experts"],
            top_k=cfg["top_k"],
            r_expert=cfg["r_expert"],
            alpha_expert=cfg["alpha_expert"],
            lora_dropout=cfg["lora_dropout"],
            router_noise_std=cfg["router_noise_std"],
            drop_expert_prob=cfg["drop_expert_prob"],
            mix_layers=cfg["mix_layers"],
            dropout=cfg["dropout"],
            encoder_token_budget=cfg["encoder_token_budget"],
            use_bf16=cfg["use_bf16"],
            grad_checkpointing=grad_checkpointing,
        ).to(device)
    raise ValueError(f"Unsupported Stage 1 arch: {cfg['arch']!r}")


@__import__("torch").no_grad()
def evaluate_stage1_split(model, split_data, device, eval_batch: int = 32) -> tuple[dict, list[dict], dict | None]:
    """Pure single-text zero-shot inference (do(D), fixed 0.5 threshold) + MoE routing audit."""
    if not isinstance(model, CIRMv2Stage1Model):
        metrics, preds = evaluate_split(model, split_data, device, eval_batch=eval_batch)
        return metrics, preds, None

    model.eval()
    logits_all: list[float] = []
    layer_gates_sum = None
    n_batches = 0
    n = len(split_data.records)
    for pos in range(0, n, eval_batch):
        chunks = split_data.doc_chunks[pos : pos + eval_batch]
        out = model.forward_chunks(chunks, device, drop_adapters=False)
        logits_all.extend(out.logits.float().cpu().tolist())
        lg = out.layer_gates.detach().float().cpu()
        layer_gates_sum = lg if layer_gates_sum is None else (layer_gates_sum + lg)
        n_batches += 1

    metrics = compute_metrics(split_data.records, logits_all)
    routing = routing_health_summary(layer_gates_sum, n_batches) if layer_gates_sum is not None else None
    preds = []
    for r, lg, bl in zip(split_data.records, logits_all, split_data.body_lengths, strict=True):
        pf = 1.0 / (1.0 + math.exp(-lg)) if lg >= 0 else math.exp(lg) / (1.0 + math.exp(lg))
        preds.append(
            {
                "sample_id": r["sample_id"],
                "domain": r["domain"],
                "label": int(r["class_id"]),
                "logit": float(lg),
                "p_fake": float(pf),
                "prediction": int(lg >= 0.0),
                "body_tokens": int(bl),
            }
        )
    return metrics, preds, routing


def _stratified_cf_indices(domains: list[int], frac: float, rng: random.Random) -> list[int]:
    """Pick a domain-balanced subset of batch positions for counterfactual domain-token masking."""
    by_dom: dict[int, list[int]] = {}
    for pos, d in enumerate(domains):
        by_dom.setdefault(d, []).append(pos)
    target_n = max(len(by_dom), int(round(len(domains) * frac)))
    per_dom = max(1, target_n // max(1, len(by_dom)))
    picked: list[int] = []
    for d in sorted(by_dom):
        pool = list(by_dom[d])
        rng.shuffle(pool)
        picked.extend(pool[:per_dom])
    return sorted(picked)


def resolve_stage1_authorized_budget(roots: Roots, plan: dict, plan_sha: str) -> tuple[float, dict | None]:
    """Return authorized cumulative Stage 1 GPU budget, honoring sealed continuation lock if present."""
    cont_path = roots.report / "stage1_continuation_lock.json"
    if not cont_path.exists():
        return float(plan["gpu_budget_seconds"]), None
    cont = read_json(cont_path)
    if cont.get("status") != "locked":
        raise RuntimeError("Stage 1 continuation lock exists but is not locked")
    if cont.get("base_plan_sha256") != plan_sha:
        raise RuntimeError("Stage 1 continuation lock base_plan_sha256 does not match run_plan.json")
    total_sec = float(cont["authorized_total_gpu_seconds"])
    if total_sec < float(plan["gpu_budget_seconds"]):
        raise RuntimeError("Stage 1 continuation budget cannot be smaller than base plan budget")
    return total_sec, cont


def run_worker(run_id: str, claim_id: str, retry_id: int, deadline: float) -> int:
    import torch

    roots = stage1_roots()
    os.environ["HF_HOME"] = str(roots.out.parent / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out.parent / "cache/torch")
    plan_path = roots.report / "run_plan.json"
    plan_sha = sha(plan_path)
    expected_sha = os.environ.get("CIRM_ISSUE10_STAGE1_PLAN_SHA256")
    if expected_sha and expected_sha != plan_sha:
        raise RuntimeError("Sealed Stage 1 plan SHA-256 mismatch in worker")

    plan = read_json(plan_path)
    job = next((j for j in plan["jobs"] if j["id"] == run_id), None)
    if job is None:
        raise RuntimeError(f"Unknown Stage 1 run_id {run_id}")
    cfg = job["cfg"]

    rd = roots.report / run_id
    od = roots.out / run_id
    rd.mkdir(parents=True, exist_ok=True)
    od.mkdir(parents=True, exist_ok=True)

    guard = WorkerGuard(deadline, roots)
    guard.check()

    ident = {
        **process_identity(),
        "run_id": run_id,
        "claim": claim_id,
        "retry_id": retry_id,
        "code": str(Path(__file__).resolve()),
        "output": str(od),
        "started_at": now(),
    }
    write_json(rd / "worker_identity.json", ident)

    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 required")

    lock = verify_encoder_lock(roots.asset, cfg["dataset"])
    if lock != job["encoder_lock"]:
        raise RuntimeError("Encoder lock changed after Stage 1 plan freeze")

    enc, tok, window, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    tr = build_tokenized_split(roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"], "source_train", tok, capacity=cap, allow_target=False)
    va = build_tokenized_split(roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"], "source_val", tok, capacity=cap, allow_target=False)
    if tr.split_info["manifest_sha256"] != job["source_train_manifest_sha256"]:
        raise RuntimeError("Source split manifest changed after Stage 1 plan freeze")

    # Source-only label-stratified domain lexicon (built strictly from source_train when CF masking enabled)
    lexicon_meta = None
    domain_token_set: set[int] = set()
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    mask_token_id = int(tok.mask_token_id)
    if cfg.get("use_cf_mask", False):
        lexicon_meta = build_source_domain_lexicon(
            tr,
            tok,
            top_k=int(cfg.get("cf_lexicon_top_k", 400)),
            min_df=int(cfg.get("cf_lexicon_min_df", 15)),
            max_global_df_frac=float(cfg.get("cf_lexicon_max_df_frac", 0.55)),
        )
        domain_token_set = set(lexicon_meta["token_ids"])
        # Persist compact audit metadata (without bloating manifest with full 400 IDs twice)
        write_json(rd / "source_domain_lexicon.json", lexicon_meta)

    seed_all(cfg["seed"])
    model = build_stage1_model(enc, tok, cfg, device, grad_checkpointing=cfg["grad_checkpointing"])

    w_layer = cfg["lora_start_layer"]
    if isinstance(model, CIRMv2Stage1Model):
        base_witness = model.encoder.encoder.layer[w_layer].intermediate.dense.base.weight.detach().cpu().clone()
        lora_witness = model.encoder.encoder.layer[w_layer].intermediate.dense.lora_b.detach().cpu().clone()
    else:
        base_witness = model.encoder.encoder.layer[w_layer].attention.self.query.base.weight.detach().cpu().clone()
        lora_witness = model.encoder.encoder.layer[w_layer].attention.self.query.lora_b.weight.detach().cpu().clone()

    decay_p, nodecay_p = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or name.endswith("bias")
            or "norm" in name.lower()
            or "logits" in name
            or "scale_logit" in name
            or "gamma" in name
        ):
            nodecay_p.append(param)
        else:
            decay_p.append(param)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": cfg["weight_decay"]}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=cfg["lr"],
        fused=True,
    )

    sampler = DampedDomainSampler(
        tr.records, tr.domain_mapping, batch_size=cfg["batch_size"], seed=cfg["seed"], gamma=cfg["sampler_gamma"]
    )
    cf_rng = random.Random(cfg["seed"] + 1337)
    drop_rng = random.Random(cfg["seed"] + 4242)

    raw_steps_ep = max(1, math.ceil(len(tr.records) / cfg["batch_size"]))
    cap_steps = cfg.get("max_steps_per_epoch")
    steps_per_epoch = min(raw_steps_ep, int(cap_steps)) if cap_steps else raw_steps_ep
    max_steps = cfg["max_epochs"] * steps_per_epoch
    warmup_steps = max(1, int(round(max_steps * cfg["warmup_ratio"])))

    identity = {
        "attempt_id": "issue-10",
        "stage": "stage1",
        "task_revision": 2,
        "execution_code_ref": plan["execution_code_ref"],
        "plan_sha256": plan_sha,
        "run_id": run_id,
        "variant_id": cfg["variant_id"],
        "encoder_lock": lock,
        "source_train_manifest_sha256": tr.split_info["manifest_sha256"],
        "source_val_manifest_sha256": va.split_info["manifest_sha256"],
        "source_hashes": plan["source_hashes"],
    }

    manifest_path = rd / "run_manifest.json"
    manifest = (
        read_json(manifest_path)
        if manifest_path.exists()
        else {
            "run_id": run_id,
            "identity": identity,
            "cfg": cfg,
            "param_counts": model.parameter_counts(),
            "sampler_allocation": sampler.allocation,
            "source_train_coverage": tr.coverage_stats(window),
            "source_val_coverage": va.coverage_stats(window),
            "source_domain_lexicon_sha256": lexicon_meta["lexicon_sha256"] if lexicon_meta else None,
            "source_domain_lexicon_top15": [x["token"] for x in lexicon_meta["top40_preview"][:15]] if lexicon_meta else None,
            "selection_rule": "source_val_domain_macro_f1_then_neg_bce_then_earlier",
            "attempts": [],
        }
    )
    _, cont_lock = resolve_stage1_authorized_budget(roots, plan, plan_sha)
    attempt_rec = {
        "retry_id": retry_id,
        "claim": claim_id,
        "worker": ident,
        "started_at": now(),
        "status": "running",
        "resumed_from_epoch": 0,
        "resumed_from_step": 0,
    }
    if cont_lock is not None:
        attempt_rec["continuation_revision"] = cont_lock["continuation_revision"]
        attempt_rec["continuation_code_ref"] = cont_lock.get("continuation_code_ref")
        attempt_rec["continuation_authorization"] = cont_lock.get("authorization_source")
    manifest["status"] = "running"
    manifest["attempts"].append(attempt_rec)

    start_epoch = 0
    global_step = 0
    best_score = (-1.0, float("-inf"))
    best_epoch = 0
    best_step = 0
    stale = 0
    last_ckpt = od / "last.pt"
    if last_ckpt.exists():
        prev = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if prev["identity"] != identity:
            raise RuntimeError("Stage 1 resume checkpoint identity mismatch")
        model.load_trainable_state_dict(prev["trainable_state"])
        opt.load_state_dict(prev["optimizer"])
        sampler.load_state_dict(prev["sampler"])
        restore_rng(prev["rng"])
        if prev.get("cf_rng"):
            cf_rng.setstate(prev["cf_rng"])
        if prev.get("drop_rng"):
            drop_rng.setstate(prev["drop_rng"])
        start_epoch = int(prev["epoch"])
        global_step = int(prev["step"])
        best_score = tuple(prev["best_score"])
        best_epoch = int(prev["best_epoch"])
        best_step = int(prev["best_step"])
        stale = int(prev["stale"])
        attempt_rec["resumed_from_epoch"] = start_epoch
        attempt_rec["resumed_from_step"] = global_step
        print(
            f"[{run_id}] RESUMED from last.pt: epoch={start_epoch} step={global_step} "
            f"best={best_score[0]*100:.2f}%@ep{best_epoch} stale={stale}/{cfg['patience']}",
            flush=True,
        )

    write_json(manifest_path, manifest)
    torch.cuda.reset_peak_memory_stats(device)
    t_run_start = time.perf_counter()

    adapter_drop_prob = float(cfg.get("adapter_drop_prob", 0.0))
    use_cf_mask = bool(cfg.get("use_cf_mask", False))
    cf_sub_frac = float(cfg.get("cf_sub_frac", 0.25))
    cf_p_mask = float(cfg.get("cf_p_mask", 0.45))
    cf_in_mask = float(cfg.get("cf_in_mask", 0.10))
    cf_max_frac = float(cfg.get("cf_max_frac", 0.35))
    vrex_target = float(cfg.get("vrex_weight", 0.0))
    vrex_warmup_epochs = int(cfg.get("vrex_warmup_epochs", 2))

    for epoch in range(start_epoch + 1, cfg["max_epochs"] + 1):
        model.train()
        ep_losses = []
        ep_t0 = time.perf_counter()
        # Linearly warm up VREx across early epochs (0 on ep 1, ramps to full target by ep 1+vrex_warmup_epochs)
        if vrex_target > 0.0:
            if vrex_warmup_epochs <= 0:
                cur_vrex = vrex_target
            else:
                cur_vrex = vrex_target * min(1.0, max(0.0, float(epoch - 1) / float(vrex_warmup_epochs)))
        else:
            cur_vrex = 0.0

        for step_in_ep in range(1, steps_per_epoch + 1):
            guard.check()
            mult = cosine_lr_multiplier(global_step, max_steps, warmup_steps)
            cur_lr = cfg["lr"] * mult
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            ix = sampler.next()
            opt.zero_grad(set_to_none=True)
            raw_chunks = [tr.doc_chunks[i] for i in ix]
            d_list = [tr.d[i] for i in ix]
            y_t = torch.tensor([tr.y[i] for i in ix], device=device)
            d_t = torch.tensor(d_list, device=device)

            if cfg["arch"] == "stage0_plain":
                out = model.forward_chunks(raw_chunks, device)
                loss, stats = compute_stage0_loss(
                    out.logits,
                    y_t,
                    d_t,
                    cfg["num_domains"],
                    prior_adjust=False,
                    tau_prior=0.0,
                    domain_logit_offsets=None,
                    label_smoothing=0.0,
                    equal_domain_loss=False,
                )
            else:
                # Never drop adapters on the very first step so LoRA-MoE gradients are guaranteed active
                drop_now = (global_step > 0) and (adapter_drop_prob > 0.0) and (drop_rng.random() < adapter_drop_prob)

                # Optional light stochastic domain-token masking on 30% of main batch when CF is enabled
                main_chunks = raw_chunks
                if use_cf_mask and cf_in_mask > 0.0 and domain_token_set:
                    if cf_rng.random() < 0.30:
                        main_chunks, _, _ = mask_domain_tokens(
                            raw_chunks,
                            domain_token_set,
                            mask_token_id=mask_token_id,
                            special_ids=special_ids,
                            p_mask=cf_in_mask,
                            max_frac=cf_max_frac,
                            rng=cf_rng,
                        )

                out = model.forward_chunks(main_chunks, device, drop_adapters=drop_now)

                cf_out = None
                cf_idx_t = None
                if use_cf_mask and (not drop_now) and domain_token_set:
                    cand_pos = _stratified_cf_indices(d_list, cf_sub_frac, cf_rng)
                    sub_chunks = [raw_chunks[p] for p in cand_pos]
                    masked_sub, was_masked, _ = mask_domain_tokens(
                        sub_chunks,
                        domain_token_set,
                        mask_token_id=mask_token_id,
                        special_ids=special_ids,
                        p_mask=cf_p_mask,
                        max_frac=cf_max_frac,
                        rng=cf_rng,
                    )
                    hit_local = [k for k, hit in enumerate(was_masked) if hit]
                    if hit_local:
                        cf_chunks = [masked_sub[k] for k in hit_local]
                        cf_batch_pos = [cand_pos[k] for k in hit_local]
                        cf_out = model.forward_chunks(cf_chunks, device, drop_adapters=False)
                        cf_idx_t = torch.tensor(cf_batch_pos, device=device, dtype=torch.long)

                loss, stats = compute_stage1_loss(
                    out,
                    y_t,
                    d_t,
                    cfg["num_domains"],
                    label_smoothing=float(cfg.get("label_smoothing", 0.0)),
                    logit_l2=float(cfg.get("logit_l2", 0.0)),
                    bal_weight=float(cfg.get("bal_weight", 0.01)),
                    orth_weight=float(cfg.get("orth_weight", 0.01)),
                    tr_weight=float(cfg.get("tr_weight", 0.05)),
                    vrex_weight=cur_vrex,
                    cf_out=cf_out,
                    cf_subset_idx=cf_idx_t,
                    cf_pred_weight=float(cfg.get("cf_pred_weight", 0.0)),
                    cf_route_weight=float(cfg.get("cf_route_weight", 0.0)),
                )

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch={epoch} step={global_step+1}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(decay_p + nodecay_p, cfg["grad_clip"], error_if_nonfinite=True).item())
            opt.step()

            global_step += 1
            ep_losses.append(stats["loss"])
            if global_step == 1 or global_step % 10 == 0 or step_in_ep == steps_per_epoch:
                step_row = {
                    "at": now(),
                    "run_id": run_id,
                    "retry_id": retry_id,
                    "epoch": epoch,
                    "step": global_step,
                    "step_in_epoch": step_in_ep,
                    "steps_per_epoch": steps_per_epoch,
                    "lr": cur_lr,
                    "grad_norm": grad_norm,
                    "samples": len(ix),
                    "tokens": sum(tr.body_lengths[i] for i in ix),
                    **stats,
                }
                append_jsonl(rd / "steps.jsonl", step_row)
                write_json(rd / "live.json", step_row)

        # End-of-epoch source validation (strictly do(D) inference, adapters active)
        val_metrics, val_preds, routing_info = evaluate_stage1_split(model, va, device)
        score = (val_metrics["domain_macro_f1"], -val_metrics["bce"])
        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_step = global_step
            stale = 0
            atomic_torch_save(
                od / "best.pt",
                {
                    "checkpoint_role": "best",
                    "source_kind": "single_epoch",
                    "selected_on": "source_val",
                    "identity": identity,
                    "cfg": cfg,
                    "epoch": epoch,
                    "step": global_step,
                    "validation": val_metrics,
                    "routing_source_val": routing_info,
                    "trainable_state": model.trainable_state_dict(),
                },
                roots,
            )
            write_json(
                rd / "metrics_source_val.json",
                {"epoch": epoch, "step": global_step, "source_kind": "single_epoch", "routing": routing_info, **val_metrics},
            )
            write_jsonl(rd / "predictions_source_val.jsonl", val_preds)
        else:
            stale += 1

        ep_sec = time.perf_counter() - ep_t0
        curve_row = {
            "at": now(),
            "epoch": epoch,
            "step": global_step,
            "train_loss_mean": sum(ep_losses) / max(1, len(ep_losses)),
            "val_domain_macro_f1": val_metrics["domain_macro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_auroc": val_metrics["auroc"],
            "val_bce": val_metrics["bce"],
            "val_ece": val_metrics["ece"],
            "val_logit_std": val_metrics["logit_std"],
            "mean_eff_experts": routing_info["mean_effective_experts"] if routing_info else None,
            "max_expert_share": routing_info["max_single_expert_share"] if routing_info else None,
            "improved": improved,
            "stale": stale,
            "epoch_seconds": ep_sec,
        }
        append_jsonl(rd / "learning_curve.jsonl", curve_row)

        atomic_torch_save(
            last_ckpt,
            {
                "checkpoint_role": "last",
                "identity": identity,
                "epoch": epoch,
                "step": global_step,
                "best_score": list(best_score),
                "best_epoch": best_epoch,
                "best_step": best_step,
                "stale": stale,
                "trainable_state": model.trainable_state_dict(),
                "optimizer": opt.state_dict(),
                "sampler": sampler.state_dict(),
                "rng": capture_rng(),
                "cf_rng": cf_rng.getstate(),
                "drop_rng": drop_rng.getstate(),
            },
            roots,
        )
        eff_str = f" effE={routing_info['mean_effective_experts']:.2f}/{routing_info['num_experts']}" if routing_info else ""
        print(
            f"[{run_id}] ep {epoch:02d}/{cfg['max_epochs']} step={global_step} "
            f"tr_loss={curve_row['train_loss_mean']:.4f} val_domF1={val_metrics['domain_macro_f1']*100:.2f}% "
            f"val_AUC={val_metrics['auroc']*100:.2f}% val_ECE={val_metrics['ece']:.4f}{eff_str} "
            f"best={best_score[0]*100:.2f}%@ep{best_epoch} stale={stale}/{cfg['patience']} ({ep_sec:.1f}s)",
            flush=True,
        )
        if stale >= cfg["patience"]:
            break

    # Audit frozen base invariance & adapter updates
    if isinstance(model, CIRMv2Stage1Model):
        base_delta = float((model.encoder.encoder.layer[w_layer].intermediate.dense.base.weight.detach().cpu() - base_witness).abs().max().item())
        lora_delta = float((model.encoder.encoder.layer[w_layer].intermediate.dense.lora_b.detach().cpu() - lora_witness).abs().max().item())
    else:
        base_delta = float((model.encoder.encoder.layer[w_layer].attention.self.query.base.weight.detach().cpu() - base_witness).abs().max().item())
        lora_delta = float((model.encoder.encoder.layer[w_layer].attention.self.query.lora_b.weight.detach().cpu() - lora_witness).abs().max().item())
    if base_delta != 0.0 or not (lora_delta > 0.0):
        raise RuntimeError(f"Final Stage 1 weight audit failed: base_delta={base_delta}, lora_delta={lora_delta}")

    # Independent fresh-model reload verification on full source_val
    best_path = od / "best.pt"
    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    del opt, model, enc
    gc.collect()
    torch.cuda.empty_cache()

    enc_r, tok_r, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    model_r = build_stage1_model(enc_r, tok_r, cfg, device, grad_checkpointing=False)
    model_r.load_trainable_state_dict(best_payload["trainable_state"])
    _, reloaded_preds, reloaded_routing = evaluate_stage1_split(model_r, va, device)
    saved_preds = [json.loads(line) for line in (rd / "predictions_source_val.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if [p["sample_id"] for p in saved_preds] != [p["sample_id"] for p in reloaded_preds]:
        raise RuntimeError("Stage 1 reload source_val sample_id order mismatch")
    reload_max_diff = max(abs(a["logit"] - b["logit"]) for a, b in zip(saved_preds, reloaded_preds, strict=True))
    if reload_max_diff > 1e-4:
        raise RuntimeError(f"Stage 1 reload check failed: max_abs_logit_diff={reload_max_diff}")

    last_ckpt.unlink(missing_ok=True)
    elapsed = time.perf_counter() - t_run_start
    best_sha = sha(best_path)
    attempt_rec.update(status="completed", ended_at=now(), elapsed_seconds=elapsed, final_step=global_step)
    manifest.update(
        status="completed",
        completed_at=now(),
        selected_epoch=best_epoch,
        selected_step=best_step,
        selected_source_kind=best_payload["source_kind"],
        selected_val_domain_macro_f1=best_score[0],
        selected_val_bce=-best_score[1],
        selected_routing_source_val=reloaded_routing,
        base_param_max_delta=base_delta,
        lora_param_max_delta=lora_delta,
        reload_max_abs_logit_diff=reload_max_diff,
        peak_allocated_gib=torch.cuda.max_memory_allocated(device) / (2**30),
        peak_reserved_gib=torch.cuda.max_memory_reserved(device) / (2**30),
        best={"path": str(best_path), "sha256": best_sha, "size_bytes": best_path.stat().st_size, "status": "retained_local", "backed_up": False},
    )
    write_json(manifest_path, manifest)
    print(
        f"[{run_id}] COMPLETED ({elapsed/60:.1f}m) | best_val_domF1={best_score[0]*100:.2f}% "
        f"| reload_diff={reload_max_diff:.2e} | best={best_sha[:12]}",
        flush=True,
    )
    return 0


def run_queue() -> int:
    roots = stage1_roots()
    plan_path = roots.report / "run_plan.json"
    plan_sha = sha(plan_path)
    expected_sha = os.environ.get("CIRM_ISSUE10_STAGE1_PLAN_SHA256")
    if expected_sha and expected_sha != plan_sha:
        raise RuntimeError("Sealed Stage 1 plan SHA-256 mismatch in queue")
    plan = read_json(plan_path)
    if plan.get("status") != "locked":
        raise RuntimeError("Stage 1 run plan must be locked before queue execution")

    with queue_ownership(roots):
        check_storage(roots)
        auth_budget_seconds, cont_lock = resolve_stage1_authorized_budget(roots, plan, plan_sha)
        ledger = GPULedger(
            roots,
            preflight_seconds=float(plan.get("preflight_charged_seconds", 0.0)),
            budget_seconds=auth_budget_seconds,
        )
        owner = process_identity()
        qlog = roots.out / "queue.log"
        qstate_path = roots.out / "queue_state.json"

        def log_line(msg: str) -> None:
            line = f"[{now()}] {msg}"
            print(line, flush=True)
            with qlog.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()

        started_at = now()
        for m in ("TRAINING_COMPLETE", "FAILED", "BUDGET_STOPPED"):
            (roots.out / m).unlink(missing_ok=True)

        cont_note = f", cont_rev={cont_lock['continuation_revision']}" if cont_lock else ""
        log_line(
            f"Stage 1 queue started: {len(plan['jobs'])} jobs, plan_sha={plan_sha[:12]}, "
            f"budget={auth_budget_seconds/3600:.2f}h (spent={ledger.spent()/3600:.2f}h, rem={ledger.remaining()/3600:.2f}h{cont_note})"
        )
        completed_ids: list[str] = []

        for job in plan["jobs"]:
            run_id = job["id"]
            manifest_path = roots.report / run_id / "run_manifest.json"
            if manifest_path.exists() and read_json(manifest_path).get("status") == "completed":
                completed_ids.append(run_id)
                log_line(f"SKIP already completed: {run_id}")
                continue

            max_retries = int(plan.get("max_retries_per_run", 1))
            succeeded = False
            for retry_id in range(0, max_retries + 1):
                claim_id = f"claim-{run_id}-r{retry_id}-{uuid.uuid4().hex[:8]}"
                try:
                    active = ledger.claim("train", run_id, claim_id)
                except BudgetStop as exc:
                    log_line(f"BUDGET_STOPPED before {run_id}: {exc}")
                    marker = {"status": "BUDGET_STOPPED", "stage": "stage1_train", "plan_sha256": plan_sha, "started_at": started_at, "ended_at": now(), "completed": completed_ids, "reason": str(exc)}
                    write_json(roots.out / "BUDGET_STOPPED", marker)
                    write_json(qstate_path, {**marker, "owner": owner})
                    return 75

                write_json(
                    qstate_path,
                    {
                        "status": "running",
                        "stage": "stage1_train",
                        "task_revision": 2,
                        "plan_sha256": plan_sha,
                        "owner": owner,
                        "active_run": run_id,
                        "retry_id": retry_id,
                        "claim": claim_id,
                        "completed": completed_ids,
                        "total_jobs": len(plan["jobs"]),
                        "updated_at": now(),
                    },
                )
                wlog = roots.report / run_id / "worker.log"
                wlog.parent.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, CIRM_ISSUE10_STAGE1_PLAN_SHA256=plan_sha)
                cmd = [
                    sys.executable, "-B", "-u", "-m", "issue10.stage1_runner", "worker",
                    "--run-id", run_id, "--claim", claim_id, "--retry-id", str(retry_id),
                    "--deadline", str(active["deadline"]),
                ]
                log_line(f"START {run_id} (retry={retry_id}, rem={ledger.remaining()/3600:.2f}h)")
                with wlog.open("a", encoding="utf-8") as lf:
                    proc = subprocess.Popen(cmd, cwd=roots.code, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                    assert proc.stdout is not None
                    for out_line in proc.stdout:
                        sys.stdout.write(out_line)
                        sys.stdout.flush()
                        lf.write(out_line)
                        lf.flush()
                    rc = proc.wait()

                if rc == 0:
                    ledger.finish("completed")
                    completed_ids.append(run_id)
                    succeeded = True
                    log_line(f"DONE {run_id} ({len(completed_ids)}/{len(plan['jobs'])}, spent={ledger.spent()/3600:.2f}h)")
                    break
                elif rc == 75:
                    ledger.finish("budget_stopped")
                    log_line(f"BUDGET_STOPPED during {run_id}")
                    marker = {"status": "BUDGET_STOPPED", "stage": "stage1_train", "plan_sha256": plan_sha, "started_at": started_at, "ended_at": now(), "completed": completed_ids, "active_run": run_id}
                    write_json(roots.out / "BUDGET_STOPPED", marker)
                    write_json(qstate_path, {**marker, "owner": owner})
                    return 75
                else:
                    ledger.finish("failed")
                    log_line(f"FAIL {run_id} (retry={retry_id}, exit={rc})")
                    if retry_id == max_retries:
                        marker = {"status": "FAILED", "stage": "stage1_train", "plan_sha256": plan_sha, "started_at": started_at, "ended_at": now(), "completed": completed_ids, "failed_run": run_id, "exit_code": rc}
                        write_json(roots.out / "FAILED", marker)
                        write_json(qstate_path, {**marker, "owner": owner})
                        return rc

            if not succeeded:
                return 1

        marker = {
            "status": "TRAINING_COMPLETE",
            "stage": "stage1_train",
            "plan_sha256": plan_sha,
            "started_at": started_at,
            "ended_at": now(),
            "completed": completed_ids,
            "total_jobs": len(plan["jobs"]),
            "gpu_spent_seconds": ledger.spent(),
        }
        write_json(roots.out / "TRAINING_COMPLETE", marker)
        write_json(qstate_path, {**marker, "owner": owner})
        log_line(f"TRAINING_COMPLETE: {len(completed_ids)}/{len(plan['jobs'])} runs finished in {ledger.spent()/3600:.2f}h GPU")
        return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("queue")
    w = sub.add_parser("worker")
    w.add_argument("--run-id", required=True)
    w.add_argument("--claim", required=True)
    w.add_argument("--retry-id", type=int, default=0)
    w.add_argument("--deadline", type=float, required=True)
    args = p.parse_args()
    if args.cmd == "queue":
        return run_queue()
    try:
        return run_worker(args.run_id, args.claim, args.retry_id, args.deadline)
    except BudgetStop as exc:
        print(f"[worker] BUDGET_STOP: {exc}", flush=True)
        return 75
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
