"""Finite offline Stage 0 queue and single-run worker for Issue #10."""
from __future__ import annotations

import argparse
import gc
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
    compute_source_priors,
    verify_encoder_lock,
)
from .intake import execution_sources
from .model import (
    CIRMv2Model,
    TrainableEMA,
    average_state_dicts,
    compute_stage0_loss,
    load_base_encoder,
)
from .resources import (
    OFFLINE_ENV,
    STAGE0_GPU_SECONDS,
    BudgetStop,
    GPULedger,
    Roots,
    WorkerGuard,
    atomic_torch_save,
    check_storage,
    process_identity,
    queue_ownership,
)
from .status_io import append_jsonl, now, read_json, sha, write_json, write_jsonl

os.environ.update(OFFLINE_ENV)


def seed_all(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def capture_rng() -> dict:
    import numpy as np
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@__import__("torch").no_grad()
def evaluate_split(model: CIRMv2Model, split_data, device, eval_batch: int = 32) -> tuple[dict, list[dict]]:
    """Pure single-text zero-shot inference (do(D): no domain ID or prior offset)."""
    model.eval()
    logits_all: list[float] = []
    n = len(split_data.records)
    for pos in range(0, n, eval_batch):
        chunks = split_data.doc_chunks[pos : pos + eval_batch]
        out = model.forward_chunks(chunks, device)
        logits_all.extend(out.logits.float().cpu().tolist())
    metrics = compute_metrics(split_data.records, logits_all)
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
    return metrics, preds


def resolve_authorized_budget(roots: Roots, plan: dict, plan_sha: str) -> tuple[float, dict | None]:
    """Return authorized cumulative GPU budget, honoring sealed Stage 0 continuation lock if present."""
    cont_path = roots.report / "stage0_continuation_lock.json"
    if not cont_path.exists():
        return float(plan["gpu_budget_seconds"]), None
    cont = read_json(cont_path)
    if cont.get("status") != "locked":
        raise RuntimeError("Continuation lock exists but is not locked")
    if cont.get("base_plan_sha256") != plan_sha:
        raise RuntimeError("Continuation lock base_plan_sha256 does not match run_plan.json")
    total_sec = float(cont["authorized_total_gpu_seconds"])
    if total_sec < float(plan["gpu_budget_seconds"]):
        raise RuntimeError("Continuation budget cannot be smaller than base plan budget")
    return total_sec, cont


def run_worker(run_id: str, claim_id: str, retry_id: int, deadline: float) -> int:
    import torch

    roots = Roots.create()
    os.environ["HF_HOME"] = str(roots.out / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out / "cache/torch")
    plan_path = roots.report / "run_plan.json"
    plan_sha = sha(plan_path)
    expected_sha = os.environ.get("CIRM_ISSUE10_PLAN_SHA256")
    if expected_sha and expected_sha != plan_sha:
        raise RuntimeError("Sealed plan SHA-256 mismatch in worker")

    plan = read_json(plan_path)
    job = next((j for j in plan["jobs"] if j["id"] == run_id), None)
    if job is None:
        raise RuntimeError(f"Unknown run_id {run_id}")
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
        raise RuntimeError("Encoder lock changed after plan freeze")

    enc, tok, window, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    tr = build_tokenized_split(roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"], "source_train", tok, capacity=cap, allow_target=False)
    va = build_tokenized_split(roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"], "source_val", tok, capacity=cap, allow_target=False)
    if tr.split_info["manifest_sha256"] != job["source_train_manifest_sha256"]:
        raise RuntimeError("Source split manifest changed after plan freeze")

    priors = compute_source_priors(tr.records, tr.domain_mapping, label_smoothing=cfg["label_smoothing"])
    offsets_t = torch.tensor(priors["logit_offsets"], device=device, dtype=torch.float32)

    seed_all(cfg["seed"])
    model = CIRMv2Model(
        enc,
        pad_token_id=tok.pad_token_id,
        lora_start_layer=cfg["lora_start_layer"],
        lora_r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        mix_layers=cfg["mix_layers"],
        head_type=cfg["head_type"],
        logit_init_scale=cfg["logit_init_scale"],
        dropout=cfg["dropout"],
        encoder_token_budget=cfg["encoder_token_budget"],
        use_bf16=cfg["use_bf16"],
        grad_checkpointing=cfg["grad_checkpointing"],
    ).to(device)

    w_layer = cfg["lora_start_layer"]
    base_witness = model.encoder.encoder.layer[w_layer].attention.self.query.base.weight.detach().cpu().clone()
    lora_witness = model.encoder.encoder.layer[w_layer].attention.self.query.lora_b.weight.detach().cpu().clone()

    # Separate weight decay (no decay on biases / 1D norm / scale params)
    decay_p, nodecay_p = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith("bias") or "norm" in name.lower() or "logits" in name or "scale_logit" in name or "gamma" in name:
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
    ema = TrainableEMA(model, decay=cfg["ema_decay"]) if cfg["use_ema"] else None

    raw_steps_ep = max(1, math.ceil(len(tr.records) / cfg["batch_size"]))
    cap_steps = cfg.get("max_steps_per_epoch")
    steps_per_epoch = min(raw_steps_ep, int(cap_steps)) if cap_steps else raw_steps_ep
    max_steps = cfg["max_epochs"] * steps_per_epoch
    warmup_steps = max(1, int(round(max_steps * cfg["warmup_ratio"])))

    identity = {
        "attempt_id": "issue-10",
        "stage": "stage0",
        "task_revision": 1,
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
    manifest = read_json(manifest_path) if manifest_path.exists() else {
        "run_id": run_id,
        "identity": identity,
        "cfg": cfg,
        "param_counts": model.parameter_counts(),
        "sampler_allocation": sampler.allocation,
        "source_priors": priors,
        "source_train_coverage": tr.coverage_stats(window),
        "source_val_coverage": va.coverage_stats(window),
        "selection_rule": "source_val_domain_macro_f1_then_neg_bce_then_earlier",
        "attempts": [],
    }
    _, cont_lock = resolve_authorized_budget(roots, plan, plan_sha)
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

    # Check recoverable last.pt (supports both in-queue retry and authorized continuation after BUDGET_STOPPED)
    start_epoch = 0
    global_step = 0
    best_score = (-1.0, float("-inf"))
    best_epoch = 0
    best_step = 0
    stale = 0
    top3_records: list[dict] = []  # [{"score": [f1, -bce], "epoch": e, "step": s, "path": str}]
    last_ckpt = od / "last.pt"
    if last_ckpt.exists():
        prev = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if prev["identity"] != identity:
            raise RuntimeError("Resume checkpoint identity mismatch")
        model.load_trainable_state_dict(prev["trainable_state"])
        opt.load_state_dict(prev["optimizer"])
        sampler.load_state_dict(prev["sampler"])
        if ema is not None and prev.get("ema") is not None:
            ema.load_state_dict(prev["ema"], device)
        restore_rng(prev["rng"])
        start_epoch = int(prev["epoch"])
        global_step = int(prev["step"])
        best_score = tuple(prev["best_score"])
        best_epoch = int(prev["best_epoch"])
        best_step = int(prev["best_step"])
        stale = int(prev["stale"])
        top3_records = list(prev.get("top3_records", []))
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

    def eval_candidate_state(state_cpu: dict[str, torch.Tensor]) -> tuple[dict, list[dict]]:
        backup = model.trainable_state_dict()
        model.load_trainable_state_dict(state_cpu)
        try:
            return evaluate_split(model, va, device)
        finally:
            model.load_trainable_state_dict(backup)

    for epoch in range(start_epoch + 1, cfg["max_epochs"] + 1):
        model.train()
        ep_losses = []
        ep_t0 = time.perf_counter()
        for step_in_ep in range(1, steps_per_epoch + 1):
            guard.check()
            mult = cosine_lr_multiplier(global_step, max_steps, warmup_steps)
            cur_lr = cfg["lr"] * mult
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            ix = sampler.next()
            opt.zero_grad(set_to_none=True)
            chunks = [tr.doc_chunks[i] for i in ix]
            y_t = torch.tensor([tr.y[i] for i in ix], device=device)
            d_t = torch.tensor([tr.d[i] for i in ix], device=device)
            out = model.forward_chunks(chunks, device)
            loss, stats = compute_stage0_loss(
                out.logits,
                y_t,
                d_t,
                cfg["num_domains"],
                prior_adjust=cfg["prior_adjust"],
                tau_prior=cfg["tau_prior"],
                domain_logit_offsets=offsets_t,
                label_smoothing=cfg["label_smoothing"],
                equal_domain_loss=cfg["equal_domain_loss"],
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch={epoch} step={global_step+1}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(decay_p + nodecay_p, cfg["grad_clip"], error_if_nonfinite=True).item())
            opt.step()
            if ema is not None:
                ema.update(model)

            global_step += 1
            ep_losses.append(stats["loss"])
            if global_step == 1 or global_step % 10 == 0 or step_in_ep == steps_per_epoch:
                step_row = {
                    "at": now(),
                    "run_id": run_id,
                    "retry_id": retry_id,
                    "source_split": "source_train",
                    "epoch": epoch,
                    "step": global_step,
                    "step_in_epoch": step_in_ep,
                    "steps_per_epoch": steps_per_epoch,
                    "lr": cur_lr,
                    "loss": stats["loss"],
                    "raw_inv_bce": stats["raw_inv_bce"],
                    "inv_logit_std": stats["inv_logit_std"],
                    "gradient_norm": grad_norm,
                    "samples": len(ix),
                    "tokens": sum(tr.body_lengths[i] for i in ix),
                }
                append_jsonl(rd / "steps.jsonl", step_row)
                write_json(rd / "live.json", step_row)

        # End-of-epoch source validation (strictly do(D) inference)
        eval_state = ema.cpu_state_dict() if ema is not None else model.trainable_state_dict()
        val_metrics, val_preds = eval_candidate_state(eval_state)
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
                    "source_kind": "single_epoch_ema" if ema is not None else "single_epoch",
                    "selected_on": "source_val",
                    "identity": identity,
                    "cfg": cfg,
                    "epoch": epoch,
                    "step": global_step,
                    "validation": val_metrics,
                    "trainable_state": eval_state,
                },
                roots,
            )
            write_json(rd / "metrics_source_val.json", {"epoch": epoch, "step": global_step, "source_kind": "single_epoch_ema" if ema is not None else "single_epoch", **val_metrics})
            write_jsonl(rd / "predictions_source_val.jsonl", val_preds)
        else:
            stale += 1

        # Maintain Top-3 epoch states for Model Soup (S0_deconf only; tiny ~24 MiB each)
        if cfg["use_top3_soup"]:
            cand_path = od / f"top_ep{epoch:02d}.pt"
            entry = {"score": [score[0], score[1]], "epoch": epoch, "step": global_step, "path": str(cand_path)}
            merged = sorted(top3_records + [entry], key=lambda x: (x["score"][0], x["score"][1], -x["epoch"]), reverse=True)
            keep = merged[:3]
            drop = merged[3:]
            if any(k["path"] == str(cand_path) for k in keep):
                atomic_torch_save(cand_path, {"epoch": epoch, "step": global_step, "trainable_state": eval_state}, roots)
            for d_item in drop:
                Path(d_item["path"]).unlink(missing_ok=True)
            top3_records = keep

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
            "improved": improved,
            "stale": stale,
            "epoch_seconds": ep_sec,
        }
        append_jsonl(rd / "learning_curve.jsonl", curve_row)

        # Save recoverable last.pt at epoch boundary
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
                "top3_records": top3_records,
                "trainable_state": model.trainable_state_dict(),
                "optimizer": opt.state_dict(),
                "sampler": sampler.state_dict(),
                "ema": ema.state_dict() if ema is not None else None,
                "rng": capture_rng(),
            },
            roots,
        )
        print(
            f"[{run_id}] ep {epoch:02d}/{cfg['max_epochs']} step={global_step} "
            f"tr_loss={curve_row['train_loss_mean']:.4f} val_domF1={val_metrics['domain_macro_f1']*100:.2f}% "
            f"val_AUC={val_metrics['auroc']*100:.2f}% val_ECE={val_metrics['ece']:.4f} "
            f"best={best_score[0]*100:.2f}%@ep{best_epoch} stale={stale}/{cfg['patience']} ({ep_sec:.1f}s)",
            flush=True,
        )
        if stale >= cfg["patience"]:
            break

    # Optional Top-3 Source-Val Model Soup (strictly source-only selection!)
    soup_info = {"attempted": False, "adopted": False}
    if cfg["use_top3_soup"] and len(top3_records) >= 2:
        soup_states = [torch.load(r["path"], map_location="cpu", weights_only=True)["trainable_state"] for r in top3_records]
        soup_state = average_state_dicts(soup_states)
        soup_metrics, soup_preds = eval_candidate_state(soup_state)
        soup_score = (soup_metrics["domain_macro_f1"], -soup_metrics["bce"])
        adopted = soup_score > best_score
        soup_info = {
            "attempted": True,
            "adopted": adopted,
            "member_epochs": [r["epoch"] for r in top3_records],
            "soup_val_domain_macro_f1": soup_metrics["domain_macro_f1"],
            "soup_val_bce": soup_metrics["bce"],
            "single_best_val_domain_macro_f1": best_score[0],
            "single_best_val_bce": -best_score[1],
        }
        if adopted:
            best_score = soup_score
            atomic_torch_save(
                od / "best.pt",
                {
                    "checkpoint_role": "best",
                    "source_kind": "top3_source_val_soup",
                    "member_epochs": [r["epoch"] for r in top3_records],
                    "selected_on": "source_val",
                    "identity": identity,
                    "cfg": cfg,
                    "epoch": best_epoch,
                    "step": best_step,
                    "validation": soup_metrics,
                    "trainable_state": soup_state,
                },
                roots,
            )
            write_json(rd / "metrics_source_val.json", {"epoch": best_epoch, "step": best_step, "source_kind": "top3_source_val_soup", "member_epochs": [r["epoch"] for r in top3_records], **soup_metrics})
            write_jsonl(rd / "predictions_source_val.jsonl", soup_preds)
            print(
                f"[{run_id}] Top-3 Soup ADOPTED on source_val: {soup_metrics['domain_macro_f1']*100:.2f}% > {soup_info['single_best_val_domain_macro_f1']*100:.2f}%",
                flush=True,
            )

    # Audit frozen base invariance & LoRA updates
    base_delta = float((model.encoder.encoder.layer[w_layer].attention.self.query.base.weight.detach().cpu() - base_witness).abs().max().item())
    lora_delta = float((model.encoder.encoder.layer[w_layer].attention.self.query.lora_b.weight.detach().cpu() - lora_witness).abs().max().item())
    if base_delta != 0.0 or not (lora_delta > 0.0):
        raise RuntimeError(f"Final weight audit failed: base_delta={base_delta}, lora_delta={lora_delta}")

    # Independent fresh-model reload verification on full source_val
    best_path = od / "best.pt"
    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    del opt, model, enc
    gc.collect()
    torch.cuda.empty_cache()

    enc_r, tok_r, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    model_r = CIRMv2Model(
        enc_r,
        pad_token_id=tok_r.pad_token_id,
        lora_start_layer=cfg["lora_start_layer"],
        lora_r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        mix_layers=cfg["mix_layers"],
        head_type=cfg["head_type"],
        logit_init_scale=cfg["logit_init_scale"],
        dropout=cfg["dropout"],
        encoder_token_budget=cfg["encoder_token_budget"],
        use_bf16=cfg["use_bf16"],
        grad_checkpointing=False,
    ).to(device)
    model_r.load_trainable_state_dict(best_payload["trainable_state"])
    _, reloaded_preds = evaluate_split(model_r, va, device)
    saved_preds = [__import__("json").loads(line) for line in (rd / "predictions_source_val.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if [p["sample_id"] for p in saved_preds] != [p["sample_id"] for p in reloaded_preds]:
        raise RuntimeError("Reload source_val sample_id order mismatch")
    reload_max_diff = max(abs(a["logit"] - b["logit"]) for a, b in zip(saved_preds, reloaded_preds, strict=True))
    if reload_max_diff > 1e-4:
        raise RuntimeError(f"Reload check failed: max_abs_logit_diff={reload_max_diff}")

    # Cleanup recoverable last.pt & temporary top-3 snapshots after verified best.pt
    last_ckpt.unlink(missing_ok=True)
    for r in top3_records:
        Path(r["path"]).unlink(missing_ok=True)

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
        soup=soup_info,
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
        f"({best_payload['source_kind']}) | reload_diff={reload_max_diff:.2e} | best={best_sha[:12]}",
        flush=True,
    )
    return 0


def run_queue() -> int:
    roots = Roots.create()
    plan_path = roots.report / "run_plan.json"
    plan_sha = sha(plan_path)
    expected_sha = os.environ.get("CIRM_ISSUE10_PLAN_SHA256")
    if expected_sha and expected_sha != plan_sha:
        raise RuntimeError("Sealed plan SHA-256 mismatch in queue")
    plan = read_json(plan_path)
    if plan.get("status") != "locked":
        raise RuntimeError("Run plan must be locked before queue execution")

    with queue_ownership(roots):
        check_storage(roots)
        auth_budget_seconds, cont_lock = resolve_authorized_budget(roots, plan, plan_sha)
        ledger = GPULedger(roots, preflight_seconds=float(plan.get("preflight_charged_seconds", 0.0)), budget_seconds=auth_budget_seconds)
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
            f"Stage 0 queue started: {len(plan['jobs'])} jobs, plan_sha={plan_sha[:12]}, "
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
                    marker = {"status": "BUDGET_STOPPED", "stage": "stage0_train", "plan_sha256": plan_sha, "started_at": started_at, "ended_at": now(), "completed": completed_ids, "reason": str(exc)}
                    write_json(roots.out / "BUDGET_STOPPED", marker)
                    write_json(qstate_path, {**marker, "owner": owner})
                    return 75

                write_json(
                    qstate_path,
                    {
                        "status": "running",
                        "stage": "stage0_train",
                        "task_revision": 1,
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
                env = dict(os.environ, CIRM_ISSUE10_PLAN_SHA256=plan_sha)
                cmd = [
                    sys.executable, "-B", "-u", "-m", "issue10.runner", "worker",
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
                    marker = {"status": "BUDGET_STOPPED", "stage": "stage0_train", "plan_sha256": plan_sha, "started_at": started_at, "ended_at": now(), "completed": completed_ids, "active_run": run_id}
                    write_json(roots.out / "BUDGET_STOPPED", marker)
                    write_json(qstate_path, {**marker, "owner": owner})
                    return 75
                else:
                    ledger.finish("failed")
                    log_line(f"FAIL {run_id} (retry={retry_id}, exit={rc})")
                    if retry_id == max_retries:
                        marker = {"status": "FAILED", "stage": "stage0_train", "plan_sha256": plan_sha, "started_at": started_at, "ended_at": now(), "completed": completed_ids, "failed_run": run_id, "exit_code": rc}
                        write_json(roots.out / "FAILED", marker)
                        write_json(qstate_path, {**marker, "owner": owner})
                        return rc

            if not succeeded:
                return 1

        marker = {
            "status": "TRAINING_COMPLETE",
            "stage": "stage0_train",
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
