"""Issue 10 Stage 2B. Source-only finite queue."""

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

from .data import DampedDomainSampler, build_tokenized_split, compute_metrics, verify_encoder_lock
from .model import average_state_dicts, load_base_encoder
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
from .runner import capture_rng, restore_rng, seed_all
from .stage1_model import routing_health_summary
from .stage1_runner import _stratified_cf_indices
from .stage15_cf import build_precision_domain_lexicon, mask_precision_domain_spans
from .stage2b_model import CIRMv2Stage2BModel, ClassDomainCentroidTracker, compute_stage2b_loss
from .status_io import append_jsonl, now, read_json, sha, write_json, write_jsonl

os.environ.update(OFFLINE_ENV)

import torch
from .stage2b_schedule import cosine_to_floor_multiplier, audit_convergence, rank
from .stage2b_model import is_adapter

FOLDS = "disasters finance entertainment education health military politics science society".split()
VARIANTS = {"G1": "cirm_v2_b32_anchored_r16_v1", "G2": "cirm_v2_b32_top3_hybrid_r16_v1"}


def stage2b_roots() -> Roots:
    base = Roots.create()
    return Roots(
        code=base.code,
        asset=base.code.parents[1] / "experiments",
        out=base.out / "stage2b",
        report=base.report / "stage2b",
    )


def build_stage2b_model(enc, tok, cfg: dict, device, *, grad_checkpointing: bool) -> CIRMv2Stage2BModel:
    return CIRMv2Stage2BModel(
        enc,
        pad_token_id=tok.pad_token_id,
        moe_start_layer=cfg["moe_start_layer"],
        num_experts=cfg["num_experts"],
        top_k=cfg["top_k"],
        unfreeze_top_layers=cfg["unfreeze_top_layers"],
        r_attn=cfg["r_attn"],
        tr_weight=cfg["tr_weight"],
        long_checkpoint_tokens=cfg["long_checkpoint_tokens"],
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


@__import__("torch").no_grad()
def evaluate_stage2b_split(
    model: CIRMv2Stage2BModel, split_data, device, eval_batch: int = 32
) -> tuple[dict, list[dict], dict]:
    """Pure single-text zero-shot inference (do(D), fixed 0.5 threshold) + MoE routing audit."""
    model.eval()
    logits_all: list[float] = []
    layer_gates_sum = None
    n_batches = 0
    n = len(split_data.records)
    for pos in range(0, n, eval_batch):
        chunks = split_data.doc_chunks[pos : pos + eval_batch]
        out = model.forward_chunks(chunks, device)
        logits_all.extend(out.logits.float().cpu().tolist())
        lg = out.layer_gates.detach().float().cpu()
        layer_gates_sum = lg if layer_gates_sum is None else (layer_gates_sum + lg)
        n_batches += 1

    metrics = compute_metrics(split_data.records, logits_all)
    routing = routing_health_summary(layer_gates_sum, n_batches)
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


def sampler_for(tr, cfg):
    # gamma=0 is uniform over pools. A single pool gives natural sample frequencies.
    return DampedDomainSampler(
        [{"domain": "all"}] * len(tr.records),
        {"all": 0},
        cfg["batch_size"],
        cfg["seed"],
        gamma=cfg["sampler_gamma"],
    )


def stratified_indices(domains, frac, rng):
    idx = _stratified_cf_indices(domains, frac, rng)
    size = round(len(domains) * frac)
    available = [i for i in range(len(domains)) if i not in idx]
    return sorted(idx + rng.sample(available, size - len(idx)))


def lexicon_for(tr, tok, cfg):
    return build_precision_domain_lexicon(
        tr,
        tok,
        dataset=cfg["dataset"],
        top_k=cfg["cf_lexicon_top_k"],
        min_df=cfg["cf_lexicon_min_df"],
        max_global_df_frac=cfg["cf_lexicon_max_df_frac"],
        min_log_odds=cfg["cf_lexicon_min_log_odds"],
    )


def frozen_snapshot(model):
    return {
        n: p.detach().cpu().clone()
        for n, p in model.encoder.named_parameters()
        if not p.requires_grad and not is_adapter(n)
    }


def verify_freeze(model, witness):
    params = dict(model.encoder.named_parameters())
    if any(not torch.equal(p, params[n].detach().cpu()) for n, p in witness.items()):
        raise RuntimeError("Frozen parameters changed")
    return dict(
        emb_delta=0.0,
        lower9_max_delta=0.0,
        base_encoder_max_delta=0.0 if not model.unfreeze_top_layers else None,
    )


def optimizer_for(model, cfg):
    groups = model.build_llrd_param_groups(
        **{k: cfg[k] for k in ("base_top_lr", "llrd_decay", "adapter_lr", "weight_decay")}
    )
    return torch.optim.AdamW(groups, fused=True)


def train_step(model, opt, tr, ix, tok, lexicon, tracker, cf_rng, cfg, device, epoch, mult):
    model.train()
    for pg in opt.param_groups:
        pg["lr"] = pg["base_lr"] * mult
    opt.zero_grad(set_to_none=True)
    chunks = [tr.doc_chunks[i] for i in ix]
    domains = [tr.d[i] for i in ix]
    y = torch.tensor([tr.y[i] for i in ix], device=device)
    d = torch.tensor(domains, device=device)
    model.set_drop_adapters(False)
    out = model.forward_chunks(chunks, device)
    idx = stratified_indices(domains, cfg["view2_sub_frac"], cf_rng)
    masked, _, mask_stats = mask_precision_domain_spans(
        [chunks[i] for i in idx],
        lexicon,
        mask_token_id=tok.mask_token_id,
        special_ids=set(tok.all_special_ids),
        p_mask=cfg["cf_p_mask"],
        max_frac=cfg["cf_max_frac"],
        rng=cf_rng,
    )
    model.set_drop_adapters(False)
    primary_cp = model._long_batch
    second = model.forward_chunks(masked, device)
    loss, stats = compute_stage2b_loss(
        model,
        out,
        y,
        d,
        cfg["num_domains"],
        view2_out=second,
        view2_idx=torch.tensor(idx, device=device),
        centroid_tracker=tracker,
        ortho_w_weight=cfg["ortho_w_weight"] * min(1.0, max(0.0, epoch - 1)),
        **{
            k: cfg[k]
            for k in (
                "l2sp_weight",
                "tr_weight",
                "bal_weight",
                "orth_weight",
                "rdrop_pred_weight",
                "rdrop_route_weight",
                "domain_loss_mode",
                "label_smoothing",
                "logit_l2",
            )
        },
    )
    if not all(math.isfinite(value) for value in stats.values()):
        raise FloatingPointError("Nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
    opt.step()
    return {
        **stats,
        **mask_stats,
        "grad_norm": float(norm),
        "view2_n": len(idx),
        "checkpoint_long_view1": primary_cp,
        "checkpoint_long_view2": model._long_batch,
    }, masked


def verify_code(roots, plan):
    for rel, wanted in plan["source_hashes"].items():
        if sha(roots.code / rel) != wanted:
            raise RuntimeError(f"Code changed: {rel}")


def run_worker(run_id: str, claim_id: str, retry_id: int, deadline: float) -> int:
    import torch

    roots = stage2b_roots()
    os.environ["HF_HOME"] = str(roots.out.parent / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out.parent / "cache/torch")
    plan_path = roots.report / "run_plan.json"
    plan_sha = sha(plan_path)
    expected_sha = os.environ.get("CIRM_ISSUE10_STAGE2B_PLAN_SHA256")
    if expected_sha != plan_sha:
        raise RuntimeError("Sealed Stage 2B plan SHA-256 mismatch in worker")

    plan = read_json(plan_path)
    verify_code(roots, plan)
    active = read_json(roots.out / "gpu_ledger.json")["active"]
    if not active or (active["claim"], active["run_id"], active["deadline"]) != (claim_id, run_id, deadline):
        raise RuntimeError("Invalid worker claim")
    job = next((j for j in plan["jobs"] if j["id"] == run_id), None)
    if job is None:
        raise RuntimeError(f"Unknown Stage 2B run_id {run_id}")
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
        raise RuntimeError("Encoder lock changed after Stage 2B plan freeze")

    enc, tok, window, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    tr = build_tokenized_split(
        roots.asset,
        cfg["dataset"],
        cfg["protocol"],
        cfg["target_domain"],
        "source_train",
        tok,
        capacity=cap,
        allow_target=False,
    )
    va = build_tokenized_split(
        roots.asset,
        cfg["dataset"],
        cfg["protocol"],
        cfg["target_domain"],
        "source_val",
        tok,
        capacity=cap,
        allow_target=False,
    )
    if [tr.split_info, va.split_info] != job["source_splits"]:
        raise RuntimeError("Source asset drift")
    lexicon = lexicon_for(tr, tok, cfg)
    write_json(rd / "source_domain_lexicon.json", lexicon)
    seed_all(cfg["seed"])
    model = build_stage2b_model(enc, tok, cfg, device, grad_checkpointing=cfg["grad_checkpointing"])
    frozen = frozen_snapshot(model)
    opt = optimizer_for(model, cfg)
    sampler = sampler_for(tr, cfg)
    cf_rng = random.Random(cfg["seed"] + 2027)
    tracker = ClassDomainCentroidTracker(cfg["num_domains"], model.hidden_size, cfg["momentum"])
    steps_per_epoch = math.ceil(len(tr.records) / cfg["batch_size"])
    cosine_steps = cfg["cosine_epochs"] * steps_per_epoch
    warmup_steps = math.ceil(cosine_steps * cfg["warmup_ratio"])
    identity = {
        "attempt_id": "issue-10",
        "stage": "stage2b",
        "task_revision": 5,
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
            "source_domain_lexicon_mode": lexicon["mode"] if lexicon else None,
            "source_domain_lexicon_sha256": lexicon["lexicon_sha256"] if lexicon else None,
            "source_domain_lexicon_top15": (
                [x["term"] for x in lexicon["top40_preview"][:15]] if lexicon else None
            ),
            "selection_rule": "source_val_domain_macro_f1_then_neg_bce_then_earlier",
            "attempts": [],
        }
    )
    attempt_rec = {
        "retry_id": retry_id,
        "claim": claim_id,
        "worker": ident,
        "started_at": now(),
        "status": "running",
        "resumed_from_epoch": 0,
        "resumed_from_step": 0,
    }
    manifest["status"] = "running"
    manifest["attempts"].append(attempt_rec)

    if manifest["identity"] != identity:
        raise RuntimeError("Manifest identity changed")
    last_ckpt = od / "last.pt"
    curve, top = [], []
    stale, reference = 0, -1.0
    if last_ckpt.exists():
        prev = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if prev["identity"] != identity:
            raise RuntimeError("Resume identity mismatch")
        model.load_trainable_state_dict(prev["trainable_state"])
        opt.load_state_dict(prev["optimizer"])
        sampler.load_state_dict(prev["sampler"])
        restore_rng(prev["rng"])
        cf_rng.setstate(prev["cf_rng"])
        tracker.load_state_dict(prev["tracker"])
        curve, top, stale, reference = (prev[k] for k in ("curve", "top", "stale", "reference"))
        attempt_rec.update(
            resumed_from_epoch=prev["epoch"], resumed_from_step=prev["step"], resume_sha256=sha(last_ckpt)
        )
        del prev
    write_json(manifest_path, manifest)
    torch.cuda.reset_peak_memory_stats(device)
    global_step = len(curve) * steps_per_epoch
    for epoch in range(len(curve) + 1, cfg["max_epochs"] + 1):
        if stale >= cfg["patience"]:
            break
        started = time.perf_counter()
        losses = []
        for step_in_ep in range(1, steps_per_epoch + 1):
            if step_in_ep % 10 == 1:
                guard.check()
            mult = cosine_to_floor_multiplier(
                global_step + 1, cosine_steps, warmup_steps, cfg["min_lr_ratio"]
            )
            ix = sampler.next()
            stats, _ = train_step(model, opt, tr, ix, tok, lexicon, tracker, cf_rng, cfg, device, epoch, mult)
            global_step += 1
            losses.append(stats["loss"])
            if global_step == 1 or global_step % 10 == 0 or step_in_ep == steps_per_epoch:
                step_row = {
                    "at": now(),
                    "run_id": run_id,
                    "retry_id": retry_id,
                    "epoch": epoch,
                    "step": global_step,
                    "step_in_epoch": step_in_ep,
                    "steps_per_epoch": steps_per_epoch,
                    "lr_adapter": cfg["adapter_lr"] * mult,
                    "lr_base_top": cfg["base_top_lr"] * mult,
                    "samples": len(ix),
                    "tokens": sum(tr.body_lengths[i] for i in ix),
                    **stats,
                }
                append_jsonl(rd / "steps.jsonl", step_row)
                write_json(rd / "live.json", step_row)
                print(
                    f"[{run_id}] ep {epoch} {step_in_ep}/{steps_per_epoch} step={global_step} loss={stats['loss']:.5f}",
                    flush=True,
                )
        guard.check()
        metrics, _, _ = evaluate_stage2b_split(model, va, device)
        row = dict(
            epoch=epoch,
            step=global_step,
            domain_macro_f1=metrics["domain_macro_f1"],
            bce=metrics["bce"],
            lr_adapter=cfg["adapter_lr"] * mult,
            mean_loss=sum(losses) / len(losses),
            elapsed_s=time.perf_counter() - started,
        )
        curve.append(row)
        # Patience counts meaningful F1 improvements. Checkpoint rank always uses raw F1/BCE.
        if row["domain_macro_f1"] >= reference + cfg["min_delta"]:
            reference, stale = row["domain_macro_f1"], 0
        else:
            stale += 1
        state = model.trainable_state_dict()
        top = sorted(top + [row], key=rank, reverse=True)[:5]
        if row in top:
            atomic_torch_save(od / f"top_ep{epoch:02}.pt", state, roots)
        check_storage(roots, extra_bytes=600 * 2**20)
        atomic_torch_save(
            last_ckpt,
            dict(
                identity=identity,
                epoch=epoch,
                step=global_step,
                trainable_state=state,
                optimizer=opt.state_dict(),
                sampler=sampler.state_dict(),
                rng=capture_rng(),
                cf_rng=cf_rng.getstate(),
                tracker=tracker.state_dict(),
                curve=curve,
                top=top,
                stale=stale,
                reference=reference,
            ),
            roots,
        )
        # Only evict after the new resume record is durable.
        keep = {f"top_ep{r['epoch']:02}.pt" for r in top}
        for p in od.glob("top_ep??.pt"):
            if p.name not in keep:
                p.unlink()
        write_json(rd / "learning_curve.json", curve)
        print(
            f"[{run_id}] epoch {epoch} val F1={rank(row)[0]:.5f} BCE={row['bce']:.5f} stale={stale}/{cfg['patience']}",
            flush=True,
        )
    reason = "early_stopped" if stale >= cfg["patience"] else "max_epochs"
    freeze = verify_freeze(model, frozen)
    audit = audit_convergence(curve, dict(cfg, stop_reason=reason))
    states = [
        torch.load(od / f"top_ep{r['epoch']:02}.pt", map_location="cpu", weights_only=True) for r in top
    ]
    choices = []
    for k in (1, 3, 5):
        guard.check()
        candidate = states[0] if k == 1 else average_state_dicts(states[:k])
        model.load_trainable_state_dict(candidate)
        metrics, preds, routing = evaluate_stage2b_split(model, va, device)
        if k == 1 and rank(metrics) != rank(top[0]):
            raise RuntimeError("Single epoch reload mismatch")
        choices.append(dict(k=k, epochs=[r["epoch"] for r in top[:k]], metrics=metrics))
        if k == 1 or rank(metrics) > rank(selected["validation"]):
            selected = dict(
                identity=identity,
                cfg=cfg,
                checkpoint_role="best",
                selected_on="source_val",
                source_kind="single_epoch" if k == 1 else f"top{k}_soup",
                epochs=choices[-1]["epochs"],
                validation=metrics,
                trainable_state=candidate,
                routing_source_val=routing,
            )
            saved_preds = preds
    best_path = od / "best.pt"
    atomic_torch_save(best_path, selected, roots)
    del model, enc, opt, states, frozen
    gc.collect()
    torch.cuda.empty_cache()
    fresh, tok, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    reloaded = build_stage2b_model(fresh, tok, cfg, device, grad_checkpointing=False)
    reloaded.load_trainable_state_dict(
        torch.load(best_path, map_location="cpu", weights_only=False)["trainable_state"]
    )
    metrics, preds, _ = evaluate_stage2b_split(reloaded, va, device)
    if preds != saved_preds or rank(metrics) != rank(selected["validation"]):
        raise RuntimeError("Fresh best.pt reload predictions differ")
    best_sha = sha(best_path)
    write_json(
        rd / "metrics_source_val.json",
        dict(metrics, run_id=run_id, plan_sha256=plan_sha, best_sha256=best_sha),
    )
    write_jsonl(rd / "predictions_source_val.jsonl", preds)
    write_json(rd / "learning_curve.json", curve)
    attempt_rec.update(status="completed", ended_at=now(), final_step=global_step)
    manifest.update(
        status="completed",
        ended_at=now(),
        stop_reason=reason,
        convergence=audit,
        best_sha256=best_sha,
        best_epoch=top[0]["epoch"],
        best_step=top[0]["step"],
        best_kind=selected["source_kind"],
        soup_candidates=choices,
        source_val=metrics,
        optimizer_steps=global_step,
        exposures=global_step * cfg["batch_size"],
        steps_per_epoch=steps_per_epoch,
        warmup_steps=warmup_steps,
        cosine_steps=cosine_steps,
        reload_max_abs_logit_diff=0.0,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        **freeze,
    )
    write_json(manifest_path, manifest)
    last_ckpt.unlink(missing_ok=True)
    for p in od.glob("top_ep??.pt"):
        p.unlink()
    return 0


def run_queue() -> int:
    roots = stage2b_roots()
    plan_path = roots.report / "run_plan.json"
    plan_sha = sha(plan_path)
    expected_sha = os.environ.get("CIRM_ISSUE10_STAGE2B_PLAN_SHA256")
    if expected_sha != plan_sha or read_json(roots.report / "launch_lock.json")["plan_sha256"] != plan_sha:
        raise RuntimeError("Sealed Stage 2B plan SHA-256 mismatch in queue")
    plan = read_json(plan_path)
    if plan.get("status") != "locked":
        raise RuntimeError("Stage 2B run plan must be locked before queue execution")

    with queue_ownership(roots):
        check_storage(roots)
        verify_code(roots, plan)
        auth_budget_seconds = plan["training_budget_seconds"]
        if len(plan["jobs"]) != 18 or auth_budget_seconds != 47520:
            raise RuntimeError("Unexpected Track A lock")
        import psutil

        for record in roots.report.glob("*/worker_identity.json"):
            ident = read_json(record)
            if (
                psutil.pid_exists(ident["pid"])
                and psutil.Process(ident["pid"]).create_time() == ident["created_unix"]
            ):
                raise RuntimeError("Active prior worker")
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

        log_line(
            f"Stage 2B queue started: {len(plan['jobs'])} jobs, plan_sha={plan_sha[:12]}, "
            f"budget={auth_budget_seconds/3600:.2f}h (spent={ledger.spent()/3600:.2f}h, rem={ledger.remaining()/3600:.2f}h)"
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
            used = sum(p["run_id"] == run_id for p in ledger.data["phases"])
            if used > max_retries:
                marker = dict(
                    status="BUDGET_STOPPED", failed_run=run_id, reason="resume limit", ended_at=now()
                )
                write_json(roots.out / "BUDGET_STOPPED", marker)
                write_json(qstate_path, marker)
                log_line("BUDGET_STOPPED: resume limit")
                return 75
            for retry_id in range(used, max_retries + 1):
                claim_id = f"claim-{run_id}-r{retry_id}-{uuid.uuid4().hex[:8]}"
                try:
                    active = ledger.claim("train", run_id, claim_id)
                except BudgetStop as exc:
                    log_line(f"BUDGET_STOPPED before {run_id}: {exc}")
                    marker = {
                        "status": "BUDGET_STOPPED",
                        "stage": "stage2b_train",
                        "plan_sha256": plan_sha,
                        "started_at": started_at,
                        "ended_at": now(),
                        "completed": completed_ids,
                        "reason": str(exc),
                    }
                    write_json(roots.out / "BUDGET_STOPPED", marker)
                    write_json(qstate_path, {**marker, "owner": owner})
                    return 75

                write_json(
                    qstate_path,
                    {
                        "status": "running",
                        "stage": "stage2b_train",
                        "task_revision": 5,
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
                env = dict(os.environ, CIRM_ISSUE10_STAGE2B_PLAN_SHA256=plan_sha)
                cmd = [
                    sys.executable,
                    "-B",
                    "-u",
                    "-m",
                    "issue10.stage2b_runner",
                    "worker",
                    "--run-id",
                    run_id,
                    "--claim",
                    claim_id,
                    "--retry-id",
                    str(retry_id),
                    "--deadline",
                    str(active["deadline"]),
                ]
                log_line(f"START {run_id} (retry={retry_id}, rem={ledger.remaining()/3600:.2f}h)")
                with wlog.open("a", encoding="utf-8") as lf:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=roots.code,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    assert proc.stdout is not None
                    for out_line in proc.stdout:
                        sys.stdout.write(out_line)
                        sys.stdout.flush()
                        lf.write(out_line)
                        lf.flush()
                    rc = proc.wait()

                append_jsonl(roots.out / "exit_codes.jsonl", dict(claim=claim_id, at=now(), exit_code=rc))
                if rc != 0 and manifest_path.exists():
                    failed = read_json(manifest_path)
                    if failed["attempts"][-1]["claim"] == claim_id and failed["status"] != "completed":
                        failed["status"] = "budget_stopped" if rc == 75 else "failed"
                        failed["attempts"][-1].update(status=failed["status"], exit_code=rc, ended_at=now())
                        write_json(manifest_path, failed)
                if rc == 0:
                    ledger.finish("completed")
                    completed_ids.append(run_id)
                    succeeded = True
                    log_line(
                        f"DONE {run_id} ({len(completed_ids)}/{len(plan['jobs'])}, spent={ledger.spent()/3600:.2f}h)"
                    )
                    break
                elif rc == 75:
                    ledger.finish("budget_stopped")
                    log_line(f"BUDGET_STOPPED during {run_id}")
                    marker = {
                        "status": "BUDGET_STOPPED",
                        "stage": "stage2b_train",
                        "plan_sha256": plan_sha,
                        "started_at": started_at,
                        "ended_at": now(),
                        "completed": completed_ids,
                        "active_run": run_id,
                    }
                    write_json(roots.out / "BUDGET_STOPPED", marker)
                    write_json(qstate_path, {**marker, "owner": owner})
                    return 75
                else:
                    ledger.finish("failed")
                    log_line(f"FAIL {run_id} (retry={retry_id}, exit={rc})")
                    if retry_id == max_retries or rc == 76:
                        marker = {
                            "status": "FAILED",
                            "stage": "stage2b_train",
                            "plan_sha256": plan_sha,
                            "started_at": started_at,
                            "ended_at": now(),
                            "completed": completed_ids,
                            "failed_run": run_id,
                            "exit_code": rc,
                        }
                        write_json(roots.out / "FAILED", marker)
                        write_json(qstate_path, {**marker, "owner": owner})
                        return rc

            if not succeeded:
                return 1

        marker = {
            "status": "TRAINING_COMPLETE",
            "stage": "stage2b_train",
            "plan_sha256": plan_sha,
            "started_at": started_at,
            "ended_at": now(),
            "completed": completed_ids,
            "total_jobs": len(plan["jobs"]),
            "gpu_spent_seconds": ledger.spent(),
        }
        write_json(roots.out / "TRAINING_COMPLETE", marker)
        write_json(qstate_path, {**marker, "owner": owner})
        log_line(
            f"TRAINING_COMPLETE: {len(completed_ids)}/{len(plan['jobs'])} runs finished in {ledger.spent()/3600:.2f}h GPU"
        )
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
    except (FloatingPointError, ValueError, FileNotFoundError):
        traceback.print_exc()
        return 76
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
