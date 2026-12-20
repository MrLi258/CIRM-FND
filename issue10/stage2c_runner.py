"""Issue 10 Stage 2C. Source-only finite queue."""

from __future__ import annotations

import argparse
import gc
import math
import os
import random
import re
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

from .data import DampedDomainSampler, build_tokenized_split, verify_encoder_lock
from .model import average_state_dicts, length_buckets, load_base_encoder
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
from .stage15_cf import mask_precision_domain_spans
from .stage2b_model import CIRMv2Stage2BModel, ClassDomainCentroidTracker, compute_stage2b_loss
from .status_io import append_jsonl, now, read_json, sha, write_json, write_jsonl

os.environ.update(OFFLINE_ENV)

import torch
from .stage2b_schedule import cosine_to_floor_multiplier, audit_convergence, rank
from .stage2b_model import is_adapter

FOLDS = "disasters finance entertainment education health military politics science society".split()
G1 = "cirm_v2_b32_anchored_r16_v1"
EN_FOLDS = ("gossipcop", "covid", "politifact")
from .stage2b_runner import (
    build_stage2b_model,
    evaluate_stage2b_split,
    frozen_snapshot,
    verify_freeze,
    optimizer_for,
    lexicon_for,
    stratified_indices,
    sampler_for as natural_sampler,
)


def sampler_for(tr, cfg):
    if cfg["dataset"] == "weibo21":
        return natural_sampler(tr, cfg)
    if cfg["dataset"] != "en3" or len(tr.domain_mapping) != 2:
        raise ValueError("Expected two En-3 source domains")
    sampler = DampedDomainSampler(tr.records, tr.domain_mapping, cfg["batch_size"], cfg["seed"], gamma=0.0)
    if sorted(sampler.allocation.values()) != [16, 16]:
        raise ValueError("Unbalanced En-3 batch")
    return sampler


def stage2c_roots() -> Roots:
    base = Roots.create()
    return Roots(
        code=base.code,
        asset=base.code.parents[1] / "experiments",
        out=base.out / "stage2c",
        report=base.report / "stage2c",
    )


def train_step(model, opt, tr, ix, tok, lexicon, tracker, cf_rng, cfg, device, epoch, mult):
    model.train()
    for pg in opt.param_groups:
        pg["lr"] = pg["base_lr"] * mult
    opt.zero_grad(set_to_none=True)
    chunks = [tr.doc_chunks[i] for i in ix]
    domains = [tr.d[i] for i in ix]
    if cfg["dataset"] == "en3" and (domains.count(0), domains.count(1)) != (16, 16):
        raise ValueError("En-3 source allocation drift")
    y = torch.tensor([tr.y[i] for i in ix], device=device)
    d = torch.tensor(domains, device=device)
    model.set_drop_adapters(False)
    out = primary_forward(model, chunks, device, cfg)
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
    if epoch == 1 and not getattr(model, "_first_update_checked", False):
        model._first_update_checked = True
        torch.cuda.synchronize(device)
        if not torch.count_nonzero(model.moe_adapters[0].lora_b):
            raise FloatingPointError("No optimizer update")
    return {
        **stats,
        **mask_stats,
        "grad_norm": float(norm),
        "view2_n": len(idx),
        "checkpoint_long_view1": primary_cp,
        "checkpoint_long_view2": model._long_batch,
    }, masked


CONTINUATION_FILES = {
    "issue10/stage2c_runner.py",
    "issue10/eval_stage2c.py",
    "tests/test_issue10_stage2c.py",
}
MEMORY_OVERRIDE = {"grad_checkpointing": True, "encoder_token_budget": 2048}
CONTINUATION_FILE = "stage2c_continuation_lock.json"


R1 = dict(
    continuation_revision=1,
    sha256="2aa9b926ba4d670d534b5805c530143b2bedd598b0a8f4de1c9ae9502e0c59e1",
    continuation_code_ref="ed6826abbcad7bf18abeb9c86c5331fa6ea752e2",
)
TAIL = "issue-10_s2c_en3_politifact_G1_s2021_r01"


def load_continuation(roots, plan_sha):
    path = roots.report / CONTINUATION_FILE
    if not path.exists():
        return None
    lock = read_json(path)
    rev = lock["continuation_revision"]
    if rev == 2 and (
        lock["prior_continuation_locks"] != [R1]
        or sha(roots.report / "before_r2" / CONTINUATION_FILE) != R1["sha256"]
        or lock["additional_seconds"] != 2700
        or lock["postprocessing_seconds"] != 3600
        or lock["resume_run"] != TAIL
        or lock["politifact_resume_sha256"] != "aa379dce3ba60736924862455197b69576f11d2c6792437927829a7c6baf9eb8"
        or lock["resume_sha256"] != lock["politifact_resume_sha256"]
        or (lock["resume_epoch"], lock["resume_step"], lock["resume_stale"]) != (10, 1200, 3)
    ):
        raise RuntimeError("Invalid tail lock")
    if (
        lock["status"] != "locked"
        or lock["base_plan_sha256"] != plan_sha
        or lock["task_revision"] != 6
        or rev not in (1, 2)
        or lock["authorized_train_budget_seconds"] != (76500 if rev == 2 else 73800)
        or lock["authorized_total_gpu_budget_seconds"] != (80100 if rev == 2 else 77400)
        or lock["en3_execution_memory_override"] != MEMORY_OVERRIDE
        or not re.fullmatch("[a-f0-9]{40}", lock["continuation_code_ref"])
        or not 0 < lock["probe_seconds"] < 12600
    ):
        raise RuntimeError("Invalid Stage 2C continuation lock")
    return lock


def verify_code(roots, plan, cont_lock=None):
    base = plan["source_hashes"]
    expected = cont_lock["source_hashes"] if cont_lock else base
    if expected.keys() != base.keys() or any(
        expected[k] != base[k] for k in base.keys() - CONTINUATION_FILES
    ):
        raise RuntimeError("Continuation changed the sealed file set or unrelated code")
    for rel, wanted in expected.items():
        if sha(roots.code / rel) != wanted:
            raise RuntimeError(f"Code changed: {rel}")
    if cont_lock:
        subprocess.run(
            ["git", "diff", "--quiet", cont_lock["continuation_code_ref"], "--", *sorted(CONTINUATION_FILES)],
            cwd=roots.code, check=True,
        )


def continuation_metadata(roots, lock, cfg):
    if not lock:
        return {}
    return dict(
        continuation_lock_sha256=sha(roots.report / CONTINUATION_FILE),
        continuation_code_ref=lock["continuation_code_ref"],
        execution_memory_override=lock["en3_execution_memory_override"] if cfg["dataset"] == "en3" else None,
    )


def retry_ids(phases, run_id, max_retries):
    prior = [p for p in phases if p["run_id"] == run_id]
    used = sum(p["status"] != "budget_stopped" for p in prior)
    return range(len(prior), len(prior) + max_retries + 1 - used)


def apply_continuation(ledger, lock, digest):
    # GPULedger's constructor sets BOTH its deadline budget and its persisted cap.
    previous = ledger.data.get("continuation_lock_sha256")
    if previous == digest:
        return
    if lock.get("continuation_revision") == 2:
        if previous != R1["sha256"]:
            raise RuntimeError("Missing prior continuation charge")
        # The probe was charged once at the transition to revision 1.
    elif previous:
        raise RuntimeError("Continuation changed since first launch")
    else:
        ledger.data["preflight_seconds"] += lock["probe_seconds"]
    ledger.data["continuation_lock_sha256"] = digest
    ledger.data["charged_seconds"] = ledger.spent()
    write_json(ledger.path, ledger.data)


def primary_forward(model, chunks, device, cfg):
    """Keep the original nonlinear balance statistic across smaller encoder buckets."""
    if model.encoder_token_budget == cfg["encoder_token_budget"] or not cfg["bal_weight"]:
        return model.forward_chunks(chunks, device)

    # The frozen Stage 2B implementation reduces mean(prob) * mean(selected)
    # per bucket. Keep only tiny router outputs, never hidden states. Hooks do
    # no tensor work, so checkpoint recomputation needs no side effects.
    router = []

    def capture(module, inputs, output):
        router.append((module._last_probs, module._last_gates))

    handles = [m.register_forward_hook(capture) for m in model.moe_adapters]
    try:
        out = model.forward_chunks(chunks, device)
    finally:
        for handle in handles:
            handle.remove()

    lengths = [len(c) for doc in chunks for c in doc]
    n = len(handles)
    rows = []
    for b, indices in enumerate(length_buckets(lengths, model.encoder_token_budget)):
        probs, gates = zip(*router[b * n : (b + 1) * n])
        lens = torch.tensor([lengths[i] for i in indices], device=device)
        valid = torch.arange(probs[0].size(1), device=device)[None, :] < lens[:, None]
        prob_sum = (torch.stack(probs) * valid[None, :, :, None]).sum(2)
        count = ((torch.stack(gates) > 0) & valid[None, :, :, None]).sum(2)
        rows.append(torch.stack((prob_sum, count.float())))
    # Both packings use stable descending length order. Regroup by original
    # chunk boundaries before multiplying the two sufficient statistics.
    groups = list(length_buckets(lengths, cfg["encoder_token_budget"]))
    parts = torch.cat(rows, dim=2).split([len(g) for g in groups], dim=2)
    total = sum(lengths)
    balance = 0.0
    for group, part in zip(groups, parts, strict=True):
        tokens = sum(lengths[i] for i in group)
        p, f = part.sum(2).unbind()
        balance = balance + (p * f).sum(-1).mean() / tokens
    out.bal_loss = balance * model.num_experts / (total * model.top_k)
    return out


def run_worker(run_id: str, claim_id: str, retry_id: int, deadline: float) -> int:
    import torch

    roots = stage2c_roots()
    os.environ["HF_HOME"] = str(roots.out.parent / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out.parent / "cache/torch")
    plan_path = roots.report / "run_plan.json"
    plan_sha = sha(plan_path)
    expected_sha = os.environ.get("CIRM_ISSUE10_STAGE2C_PLAN_SHA256")
    if expected_sha != plan_sha:
        raise RuntimeError("Sealed Stage 2C plan SHA-256 mismatch in worker")

    plan = read_json(plan_path)
    cont_lock = load_continuation(roots, plan_sha)
    verify_code(roots, plan, cont_lock)
    active = read_json(roots.out / "gpu_ledger.json")["active"]
    if not active or (active["claim"], active["run_id"], active["deadline"]) != (claim_id, run_id, deadline):
        raise RuntimeError("Invalid worker claim")
    job = next((j for j in plan["jobs"] if j["id"] == run_id), None)
    if job is None:
        raise RuntimeError(f"Unknown Stage 2C run_id {run_id}")
    cfg = job["cfg"]
    if cfg["variant_id"] != G1 or cfg["split_seed"] != 2021:
        raise ValueError("G1 only")

    provenance = continuation_metadata(roots, cont_lock, cfg)
    if provenance.get("continuation_lock_sha256") != read_json(roots.out / "gpu_ledger.json").get(
        "continuation_lock_sha256"
    ):
        raise RuntimeError("Worker continuation lock mismatch")
    override = provenance.get("execution_memory_override")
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
        raise RuntimeError("Encoder lock changed after Stage 2C plan freeze")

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
    execution = override or cfg
    model = build_stage2b_model(enc, tok, cfg, device, grad_checkpointing=execution["grad_checkpointing"])
    model.encoder_token_budget = execution["encoder_token_budget"]
    if not isinstance(model, CIRMv2Stage2BModel) or any(
        p.requires_grad and not is_adapter(n) for n, p in model.encoder.named_parameters()
    ):
        raise ValueError("Unexpected unfrozen base encoder")
    frozen = frozen_snapshot(model)
    opt = optimizer_for(model, cfg)
    sampler = sampler_for(tr, cfg)
    cf_rng = random.Random(cfg["seed"] + 2027)
    tracker = ClassDomainCentroidTracker(cfg["num_domains"], model.hidden_size, cfg["momentum"])
    steps_per_epoch = cfg.get("max_steps_per_epoch", math.ceil(len(tr.records) / cfg["batch_size"]))
    cosine_steps = cfg["cosine_epochs"] * steps_per_epoch
    warmup_steps = math.ceil(cosine_steps * cfg["warmup_ratio"])
    identity = {
        "attempt_id": "issue-10",
        "stage": "stage2c",
        "task_revision": 6,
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
    if manifest["attempts"] and manifest["attempts"][-1]["status"] == "running":
        manifest["attempts"][-1].update(status="interrupted", detected_at=now())
    attempt_rec = {
        **provenance,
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
    # Keep the original epoch-6 files immutable, including after successful completion.
    ckpts = od / "continuation_r1" if override and cfg["target_domain"] == "gossipcop" else od
    tail = cont_lock and cont_lock["continuation_revision"] == 2
    if tail:
        if run_id != TAIL or retry_id != 1:
            raise ValueError("Only the locked PolitiFact continuation is authorized")
        ckpts = od / "continuation_r2"
    ckpts.mkdir(exist_ok=True)
    last_ckpt = ckpts / "last.pt"
    resume = last_ckpt if last_ckpt.exists() else od / "last.pt"

    def top_path(epoch):
        name = f"top_ep{epoch:02}.pt"
        return ckpts / name if (ckpts / name).exists() else od / name

    curve, top = [], []
    stale, reference = 0, -1.0
    if tail and (resume.parent != od or sha(resume) != cont_lock["politifact_resume_sha256"]):
        raise ValueError("Invalid PolitiFact checkpoint")
    if ckpts != od and not resume.exists():
        raise RuntimeError("Required GossipCop resume checkpoint is missing")
    if resume.exists():
        prev = torch.load(resume, map_location="cpu", weights_only=False)
        if tail and (prev["epoch"], prev["step"], prev["stale"]) != (10, 1200, 3):
            raise ValueError("Unexpected PolitiFact resume state")
        if not tail and ckpts != od and resume.parent == od and (
            sha(resume) != cont_lock["resume_sha256"]
            or (prev["epoch"], prev["step"], prev["stale"]) != (6, 720, 1)
        ):
            raise RuntimeError("Unexpected base GossipCop checkpoint")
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
            resumed_from_epoch=prev["epoch"], resumed_from_step=prev["step"], resumed_stale=stale,
            resume_sha256=sha(resume), resume_path=str(resume),
        )
        del prev
    write_json(manifest_path, manifest)
    torch.cuda.reset_peak_memory_stats(device)
    global_step = len(curve) * steps_per_epoch
    for epoch in range(len(curve) + 1, cfg["max_epochs"] + 1):
        if stale >= cfg["patience"]:
            break
        model.encoder_token_budget = execution["encoder_token_budget"]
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
            if override and torch.cuda.memory_reserved(device) >= 14.5 * 2**30:
                torch.cuda.empty_cache()
            global_step += 1
            losses.append(stats["loss"])
            if global_step == 1 or global_step % 10 == 0 or step_in_ep == steps_per_epoch:
                step_row = {
                    "optimizer_step": int(opt.state[model.moe_adapters[0].lora_b]["step"].item()),
                    "source_split": "source_train",
                    "at": now(),
                    "run_id": run_id,
                    "retry_id": retry_id,
                    "epoch": epoch,
                    "step": global_step,
                    "step_in_epoch": step_in_ep,
                    "epoch_elapsed_seconds": time.perf_counter() - started,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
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
        if override:
            torch.cuda.empty_cache()
        # Use the original validation packing for old top epochs and fresh reloads.
        model.encoder_token_budget = cfg["encoder_token_budget"]
        metrics, _, _ = evaluate_stage2b_split(model, va, device, cfg.get("eval_batch", 32))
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
            atomic_torch_save(ckpts / f"top_ep{epoch:02}.pt", state, roots)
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
        for p in ckpts.glob("top_ep??.pt"):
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
        torch.load(top_path(r["epoch"]), map_location="cpu", weights_only=True) for r in top
    ]
    choices = []
    for k in (1, 3, 5):
        guard.check()
        candidate = states[0] if k == 1 else average_state_dicts(states[:k])
        model.load_trainable_state_dict(candidate)
        metrics, preds, routing = evaluate_stage2b_split(model, va, device, cfg.get("eval_batch", 32))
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
    metrics, preds, _ = evaluate_stage2b_split(reloaded, va, device, cfg.get("eval_batch", 32))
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
        source_predictions_sha256=sha(rd / "predictions_source_val.jsonl"),
        last_sha256=sha(last_ckpt),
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
    for p in ckpts.glob("top_ep??.pt"):
        p.unlink()
    return 0


def run_queue() -> int:
    roots = stage2c_roots()
    plan_path = roots.report / "run_plan.json"
    plan_sha = sha(plan_path)
    expected_sha = os.environ.get("CIRM_ISSUE10_STAGE2C_PLAN_SHA256")
    if expected_sha != plan_sha or read_json(roots.report / "launch_lock.json")["plan_sha256"] != plan_sha:
        raise RuntimeError("Sealed Stage 2C plan SHA-256 mismatch in queue")
    plan = read_json(plan_path)
    if plan.get("status") != "locked":
        raise RuntimeError("Stage 2C run plan must be locked before queue execution")

    with queue_ownership(roots):
        check_storage(roots)
        cont_lock = load_continuation(roots, plan_sha)
        verify_code(roots, plan, cont_lock)
        auth_budget_seconds = plan["training_budget_seconds"]
        if (
            len(plan["jobs"]) != 21
            or auth_budget_seconds != 61200
            or plan["max_retries_per_run"] != 1
            or plan["task_revision"] != 6
        ):
            raise RuntimeError("Unexpected Stage 2C lock")
        import psutil

        for record in roots.report.glob("*/worker_identity.json"):
            ident = read_json(record)
            if (
                psutil.pid_exists(ident["pid"])
                and psutil.Process(ident["pid"]).create_time() == ident["created_unix"]
            ):
                raise RuntimeError("Active prior worker")
        if cont_lock:
            auth_budget_seconds = float(cont_lock["authorized_train_budget_seconds"])
            prior = read_json(roots.out / "gpu_ledger.json")
            digest = sha(roots.report / CONTINUATION_FILE)
            is_tail = cont_lock["continuation_revision"] == 2
            previous = R1["sha256"] if is_tail else None
            if is_tail and (prior["active"] or prior.get("continuation_lock_sha256") != previous):
                raise RuntimeError("Tail continuation is single-use")
            if prior.get("continuation_lock_sha256") not in (previous, digest):
                raise RuntimeError("Unexpected continuation ledger")
            if prior.get("continuation_lock_sha256") == previous and (
                prior["active"] or sha(roots.out / "gpu_ledger.json") != cont_lock["base_ledger_sha256"]
            ):
                raise RuntimeError("Missing or changed budget-stop evidence")
        ledger = GPULedger(
            roots,
            preflight_seconds=float(plan.get("preflight_charged_seconds", 0.0)),
            budget_seconds=auth_budget_seconds,
        )
        if cont_lock:
            apply_continuation(ledger, cont_lock, digest)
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
            f"Stage 2C queue started: {len(plan['jobs'])} jobs, plan_sha={plan_sha[:12]}, "
            f"budget={auth_budget_seconds/3600:.2f}h (spent={ledger.spent()/3600:.2f}h, rem={ledger.remaining()/3600:.2f}h)"
        )
        completed_ids: list[str] = []

        for job in plan["jobs"]:
            run_id = job["id"]
            manifest_path = roots.report / run_id / "run_manifest.json"
            if manifest_path.exists() and read_json(manifest_path).get("status") == "completed":
                old = read_json(manifest_path)
                if old["identity"]["plan_sha256"] != plan_sha or old["best_sha256"] != sha(
                    roots.out / run_id / "best.pt"
                ):
                    raise ValueError("Completed item identity mismatch")
                completed_ids.append(run_id)
                log_line(f"SKIP already completed: {run_id}")
                continue

            max_retries = int(plan.get("max_retries_per_run", 1))
            succeeded = False
            if cont_lock and job["cfg"]["dataset"] != "en3":
                raise RuntimeError("Continuation cannot restart Weibo21")
            retries = retry_ids(ledger.data["phases"], run_id, max_retries)
            if cont_lock and is_tail:
                if run_id != TAIL or retries.start != 1 or len(completed_ids) != 20:
                    raise RuntimeError("Unexpected tail job")
                retries = range(1, 2)
            if not retries:
                marker = dict(
                    status="BUDGET_STOPPED", failed_run=run_id, reason="resume limit", ended_at=now()
                )
                write_json(roots.out / "BUDGET_STOPPED", marker)
                write_json(qstate_path, marker)
                log_line("BUDGET_STOPPED: resume limit")
                return 75
            for retry_id in retries:
                claim_id = f"claim-{run_id}-r{retry_id}-{uuid.uuid4().hex[:8]}"
                try:
                    active = ledger.claim("train", run_id, claim_id)
                except BudgetStop as exc:
                    log_line(f"BUDGET_STOPPED before {run_id}: {exc}")
                    marker = {
                        "status": "BUDGET_STOPPED",
                        "stage": "stage2c_train",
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
                        "stage": "stage2c_train",
                        "task_revision": 6,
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
                env = dict(os.environ, CIRM_ISSUE10_STAGE2C_PLAN_SHA256=plan_sha)
                cmd = [
                    sys.executable,
                    "-B",
                    "-u",
                    "-m",
                    "issue10.stage2c_runner",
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
                        "stage": "stage2c_train",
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
                    if retry_id == retries[-1] or rc == 76:
                        marker = {
                            "status": "FAILED",
                            "stage": "stage2c_train",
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
            "stage": "stage2c_train",
            "plan_sha256": plan_sha,
            "started_at": started_at,
            "ended_at": now(),
            "completed": completed_ids,
            "total_jobs": len(plan["jobs"]),
            "gpu_spent_seconds": ledger.spent(),
        }
        write_json(roots.out / "TRAINING_COMPLETE", marker)
        (roots.out / "BUDGET_STOPPED").unlink(missing_ok=True)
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
    except (FloatingPointError, ValueError, FileNotFoundError, torch.cuda.OutOfMemoryError):
        traceback.print_exc()
        return 76
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
