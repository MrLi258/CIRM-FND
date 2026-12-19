"""Finite source-only throughput preflight, real-data smoke verification, and Stage 0 plan locking."""
from __future__ import annotations

import gc
import math
import os
import subprocess
import time

from .data import (
    DampedDomainSampler,
    build_tokenized_split,
    compute_source_priors,
    verify_encoder_lock,
)
from .intake import STAGE0_FOLDS, execution_sources
from .model import CIRMv2Model, TrainableEMA, compute_stage0_loss, load_base_encoder
from .resources import GIB, OFFLINE_ENV, STAGE0_GPU_SECONDS, Roots, check_storage
from .status_io import now, read_json, sha, write_json

os.environ.update(OFFLINE_ENV)

CANDIDATES = {
    "weibo21": [
        {"batch_size": 64, "encoder_token_budget": 16384, "grad_checkpointing": True},
        {"batch_size": 128, "encoder_token_budget": 16384, "grad_checkpointing": True},
        {"batch_size": 128, "encoder_token_budget": 32768, "grad_checkpointing": True},
        {"batch_size": 64, "encoder_token_budget": 8192, "grad_checkpointing": False},
    ],
    "en3": [
        {"batch_size": 64, "encoder_token_budget": 8192, "grad_checkpointing": True},
        {"batch_size": 64, "encoder_token_budget": 16384, "grad_checkpointing": True},
        {"batch_size": 128, "encoder_token_budget": 16384, "grad_checkpointing": True},
        {"batch_size": 64, "encoder_token_budget": 12288, "grad_checkpointing": True},
    ],
}

# Dataset-level matched schedule: En-3 giant folds cap validation cycle at 128 steps (~8,192 docs/cycle)
# with max_epochs=12, patience=4 (up to ~98k doc exposures = ~6 full GossipCop passes) so all 10 Stage 0
# runs complete safely within the 4.0 GPU-hour authorized budget while S0_plain & S0_deconf match identically.
DATASET_SCHEDULE = {
    "weibo21": {"max_epochs": 20, "patience": 5, "max_steps_per_epoch": None},
    "en3": {"max_epochs": 12, "patience": 4, "max_steps_per_epoch": 128},
}

BASE_COMMON_CFG = {
    "seed": 2021,
    "split_seed": 2021,
    "lora_start_layer": 6,
    "lora_r": 24,
    "lora_alpha": 48.0,
    "lora_dropout": 0.1,
    "mix_layers": 6,
    "dropout": 0.1,
    "lr": 2e-4,
    "weight_decay": 0.01,
    "warmup_ratio": 0.10,
    "grad_clip": 1.0,
    "use_bf16": True,
}

VARIANT_SPECS = [
    {
        "cell": "S0_plain",
        "variant_id": "cirm_v2_s0_plain_v1",
        "head_type": "linear",
        "prior_adjust": False,
        "tau_prior": 0.0,
        "label_smoothing": 0.0,
        "equal_domain_loss": False,
        "sampler_gamma": 0.0,
        "use_ema": False,
        "ema_decay": 0.0,
        "use_top3_soup": False,
        "logit_init_scale": 8.0,
    },
    {
        "cell": "S0_deconf",
        "variant_id": "cirm_v2_base_deconf_v1",
        "head_type": "logit_norm",
        "prior_adjust": True,
        "tau_prior": 1.0,
        "label_smoothing": 0.05,
        "equal_domain_loss": True,
        "sampler_gamma": 0.5,
        "use_ema": True,
        "ema_decay": 0.995,
        "use_top3_soup": True,
        "logit_init_scale": 8.0,
    },
]


def seed_all(seed: int) -> None:
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def _effective_steps_per_epoch(n_train: int, batch_size: int, max_steps_per_epoch: int | None) -> int:
    raw = max(1, math.ceil(n_train / batch_size))
    return min(raw, max_steps_per_epoch) if max_steps_per_epoch else raw


def _benchmark_candidate(roots: Roots, dataset: str, lock: dict, tr, tok, cand: dict, device) -> dict:
    import torch

    t0 = time.perf_counter()
    enc, _, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    priors = compute_source_priors(tr.records, tr.domain_mapping, label_smoothing=0.05)
    offsets = torch.tensor(priors["logit_offsets"], device=device, dtype=torch.float32)

    seed_all(2021)
    model = CIRMv2Model(
        enc,
        pad_token_id=tok.pad_token_id,
        lora_start_layer=BASE_COMMON_CFG["lora_start_layer"],
        lora_r=BASE_COMMON_CFG["lora_r"],
        lora_alpha=BASE_COMMON_CFG["lora_alpha"],
        lora_dropout=BASE_COMMON_CFG["lora_dropout"],
        mix_layers=BASE_COMMON_CFG["mix_layers"],
        head_type="logit_norm",
        logit_init_scale=8.0,
        dropout=BASE_COMMON_CFG["dropout"],
        encoder_token_budget=cand["encoder_token_budget"],
        use_bf16=True,
        grad_checkpointing=cand["grad_checkpointing"],
    ).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=BASE_COMMON_CFG["lr"], weight_decay=BASE_COMMON_CFG["weight_decay"], fused=True)
    sampler = DampedDomainSampler(tr.records, tr.domain_mapping, batch_size=cand["batch_size"], seed=2021, gamma=0.5)
    longest_idx = sorted(range(len(tr.records)), key=lambda i: tr.body_lengths[i], reverse=True)[: cand["batch_size"]]

    result = {"candidate": cand, "passed": False, "error": None}
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()

        def run_one(ix):
            opt.zero_grad(set_to_none=True)
            out = model.forward_chunks([tr.doc_chunks[i] for i in ix], device)
            loss, _ = compute_stage0_loss(
                out.logits,
                torch.tensor([tr.y[i] for i in ix], device=device),
                torch.tensor([tr.d[i] for i in ix], device=device),
                len(tr.domain_mapping),
                prior_adjust=True, tau_prior=1.0, domain_logit_offsets=offsets,
                label_smoothing=0.05, equal_domain_loss=True,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss in preflight")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            return sum(tr.body_lengths[i] for i in ix)

        for _ in range(2):
            run_one(sampler.next())
        torch.cuda.synchronize(device)

        timed_tokens = 0
        s0 = time.perf_counter()
        n_timed = 6
        for _ in range(n_timed):
            timed_tokens += run_one(sampler.next())
        torch.cuda.synchronize(device)
        dt_normal = time.perf_counter() - s0

        stress_tokens = run_one(longest_idx)
        torch.cuda.synchronize(device)
        free_after, total_vram = torch.cuda.mem_get_info(device)
        peak_alloc = torch.cuda.max_memory_allocated(device)
        peak_res = torch.cuda.max_memory_reserved(device)

        if free_after < 1.5 * GIB:
            raise RuntimeError(f"Insufficient free VRAM headroom after stress step: {free_after/GIB:.2f} GiB")

        sched = DATASET_SCHEDULE[dataset]
        steps_ep = _effective_steps_per_epoch(len(tr.records), cand["batch_size"], sched["max_steps_per_epoch"])
        step_sec = dt_normal / n_timed
        est_epoch_sec = step_sec * steps_ep
        result.update(
            passed=True,
            normal_step_seconds=step_sec,
            normal_samples_per_second=(cand["batch_size"] * n_timed) / dt_normal,
            normal_body_tokens_per_second=timed_tokens / dt_normal,
            stress_body_tokens=stress_tokens,
            steps_per_epoch=steps_ep,
            estimated_epoch_seconds=est_epoch_sec,
            peak_allocated_gib=peak_alloc / GIB,
            peak_reserved_gib=peak_res / GIB,
            free_vram_after_stress_gib=free_after / GIB,
            total_vram_gib=total_vram / GIB,
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["charged_seconds"] = time.perf_counter() - t0
        del opt, model, enc
        gc.collect()
        torch.cuda.empty_cache()
    return result


def _smoke_verify_pair(roots: Roots, dataset: str, lock: dict, tr, va, tok, selected_cand: dict, device) -> dict:
    import torch

    t0 = time.perf_counter()
    smoke_out = {}
    for spec in VARIANT_SPECS:
        enc, _, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
        priors = compute_source_priors(tr.records, tr.domain_mapping, label_smoothing=spec["label_smoothing"])
        offsets = torch.tensor(priors["logit_offsets"], device=device, dtype=torch.float32)

        seed_all(2021)
        model = CIRMv2Model(
            enc,
            pad_token_id=tok.pad_token_id,
            lora_start_layer=BASE_COMMON_CFG["lora_start_layer"],
            lora_r=BASE_COMMON_CFG["lora_r"],
            lora_alpha=BASE_COMMON_CFG["lora_alpha"],
            lora_dropout=BASE_COMMON_CFG["lora_dropout"],
            mix_layers=BASE_COMMON_CFG["mix_layers"],
            head_type=spec["head_type"],
            logit_init_scale=spec["logit_init_scale"],
            dropout=BASE_COMMON_CFG["dropout"],
            encoder_token_budget=selected_cand["encoder_token_budget"],
            use_bf16=True,
            grad_checkpointing=selected_cand["grad_checkpointing"],
        ).to(device)

        base_witness = model.encoder.encoder.layer[6].attention.self.query.base.weight.detach().cpu().clone()
        lora_witness = model.encoder.encoder.layer[6].attention.self.query.lora_b.weight.detach().cpu().clone()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=BASE_COMMON_CFG["lr"], weight_decay=BASE_COMMON_CFG["weight_decay"], fused=True)
        sampler = DampedDomainSampler(tr.records, tr.domain_mapping, batch_size=selected_cand["batch_size"], seed=2021, gamma=spec["sampler_gamma"])
        ema = TrainableEMA(model, decay=spec["ema_decay"]) if spec["use_ema"] else None

        model.train()
        losses = []
        for _ in range(2):
            ix = sampler.next()
            opt.zero_grad(set_to_none=True)
            out = model.forward_chunks([tr.doc_chunks[i] for i in ix], device)
            loss, _ = compute_stage0_loss(
                out.logits,
                torch.tensor([tr.y[i] for i in ix], device=device),
                torch.tensor([tr.d[i] for i in ix], device=device),
                len(tr.domain_mapping),
                prior_adjust=spec["prior_adjust"],
                tau_prior=spec["tau_prior"],
                domain_logit_offsets=offsets,
                label_smoothing=spec["label_smoothing"],
                equal_domain_loss=spec["equal_domain_loss"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            losses.append(float(loss.detach().item()))

        base_delta = float((model.encoder.encoder.layer[6].attention.self.query.base.weight.detach().cpu() - base_witness).abs().max().item())
        lora_delta = float((model.encoder.encoder.layer[6].attention.self.query.lora_b.weight.detach().cpu() - lora_witness).abs().max().item())
        if base_delta != 0.0 or not (lora_delta > 0.0):
            raise RuntimeError(f"Smoke weight audit failed: base_delta={base_delta}, lora_delta={lora_delta}")

        val_sub = va.doc_chunks[:16]
        model.eval()
        with torch.no_grad():
            orig_logits = model.forward_chunks(val_sub, device).logits.float().cpu().tolist()
        saved = model.trainable_state_dict()
        tmp_ckpt = roots.out / f"preflight_smoke_{dataset}_{spec['cell']}.pt"
        tmp_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, tmp_ckpt)
        ckpt_mb = tmp_ckpt.stat().st_size / (1024**2)

        enc2, _, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
        model2 = CIRMv2Model(
            enc2,
            pad_token_id=tok.pad_token_id,
            lora_start_layer=BASE_COMMON_CFG["lora_start_layer"],
            lora_r=BASE_COMMON_CFG["lora_r"],
            lora_alpha=BASE_COMMON_CFG["lora_alpha"],
            lora_dropout=BASE_COMMON_CFG["lora_dropout"],
            mix_layers=BASE_COMMON_CFG["mix_layers"],
            head_type=spec["head_type"],
            logit_init_scale=spec["logit_init_scale"],
            dropout=BASE_COMMON_CFG["dropout"],
            encoder_token_budget=selected_cand["encoder_token_budget"],
            use_bf16=True,
            grad_checkpointing=False,
        ).to(device)
        model2.load_trainable_state_dict(torch.load(tmp_ckpt, map_location="cpu", weights_only=True))
        model2.eval()
        with torch.no_grad():
            reloaded_logits = model2.forward_chunks(val_sub, device).logits.float().cpu().tolist()
        max_diff = max(abs(a - b) for a, b in zip(orig_logits, reloaded_logits, strict=True))
        tmp_ckpt.unlink(missing_ok=True)
        if max_diff > 1e-5:
            raise RuntimeError(f"Smoke reload diff too large: {max_diff}")

        smoke_out[spec["cell"]] = {
            "losses": losses,
            "base_param_max_delta": base_delta,
            "lora_param_max_delta": lora_delta,
            "reload_max_abs_logit_diff": max_diff,
            "trainable_checkpoint_mib": round(ckpt_mb, 2),
            "param_counts": model.parameter_counts(),
            "passed": True,
        }
        del opt, model, model2, enc, enc2
        gc.collect()
        torch.cuda.empty_cache()

    smoke_out["charged_seconds"] = time.perf_counter() - t0
    return smoke_out


def git_head(roots: Roots) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=roots.code, text=True).strip()


def build_locked_plan(roots: Roots, perf_lock: dict, execution_code_ref: str) -> dict:
    intake = read_json(roots.report / "offline_assets.json")
    jobs = []
    for fold_idx, (dataset, protocol, target_domain) in enumerate(STAGE0_FOLDS):
        sel = perf_lock["datasets"][dataset]["selected"]["candidate"]
        sched = DATASET_SCHEDULE[dataset]
        fold_meta = intake["folds"][f"{dataset}/{target_domain}"]
        for spec in VARIANT_SPECS:
            run_id = f"issue-10_s0_{dataset}_{target_domain}_{spec['cell']}_s2021_r01"
            cfg = {
                **BASE_COMMON_CFG,
                **sched,
                **spec,
                "dataset": dataset,
                "protocol": protocol,
                "target_domain": target_domain,
                "num_domains": fold_meta["num_source_domains"],
                "batch_size": sel["batch_size"],
                "encoder_token_budget": sel["encoder_token_budget"],
                "grad_checkpointing": sel["grad_checkpointing"],
            }
            jobs.append(
                {
                    "id": run_id,
                    "order": len(jobs),
                    "fold_index": fold_idx,
                    "action": "train",
                    "cfg": cfg,
                    "encoder_lock": intake["encoders"][dataset]["lock"],
                    "source_train_manifest_sha256": fold_meta["source_train"]["manifest_sha256"],
                    "source_val_manifest_sha256": fold_meta["source_val"]["manifest_sha256"],
                }
            )
    return {
        "attempt_id": "issue-10",
        "stage": "stage0",
        "task_revision": 1,
        "status": "locked",
        "created_at": now(),
        "execution_code_ref": execution_code_ref,
        "source_hashes": execution_sources(roots),
        "gpu_budget_seconds": STAGE0_GPU_SECONDS,
        "preflight_charged_seconds": perf_lock["total_charged_seconds"],
        "max_retries_per_run": 1,
        "offline_queue_stages": ["training", "source_validation", "checkpoint_acceptance"],
        "deferred_until_user_resume": ["target_evaluation", "stage0_analysis", "registry_update"],
        "jobs": jobs,
    }


def main() -> int:
    import argparse
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal-only", action="store_true")
    args = p.parse_args()

    roots = Roots.create()
    os.environ["HF_HOME"] = str(roots.out / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out / "cache/torch")
    check_storage(roots)

    if args.seal_only:
        perf_lock = read_json(roots.report / "performance_lock.json")
        head = git_head(roots)
        plan = build_locked_plan(roots, perf_lock, execution_code_ref=head)
        plan_path = roots.report / "run_plan.json"
        write_json(plan_path, plan)
        lock = {
            "attempt_id": "issue-10",
            "stage": "stage0",
            "task_revision": 1,
            "execution_code_ref": head,
            "plan_sha256": sha(plan_path),
            "sealed_at": now(),
        }
        write_json(roots.report / "launch_lock.json", lock)
        print(f"[seal] execution_code_ref={head} plan_sha256={lock['plan_sha256']}", flush=True)
        return 0

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support required for Issue #10 Stage 0")
    device = torch.device("cuda:0")
    intake = read_json(roots.report / "offline_assets.json")
    if not intake.get("passed"):
        raise RuntimeError("Run issue10.intake first")

    perf_lock = {
        "attempt_id": "issue-10",
        "stage": "stage0",
        "started_at": now(),
        "device": torch.cuda.get_device_name(0),
        "datasets": {},
    }
    total_sec = 0.0
    rep_folds = {
        "weibo21": ("weibo21", "weibo21_lodo_v1", "disasters"),
        "en3": ("en3", "en3_m3fend_lodo_v1", "covid"),
    }
    for dataset, (ds, proto, td) in rep_folds.items():
        lock = verify_encoder_lock(roots.asset, ds)
        enc_tmp, tok, _, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
        del enc_tmp
        tr = build_tokenized_split(roots.asset, ds, proto, td, "source_train", tok, capacity=cap, allow_target=False)
        va = build_tokenized_split(roots.asset, ds, proto, td, "source_val", tok, capacity=cap, allow_target=False)

        cands_out = []
        for cand in CANDIDATES[dataset]:
            res = _benchmark_candidate(roots, ds, lock, tr, tok, cand, device)
            cands_out.append(res)
            total_sec += res["charged_seconds"]
            print(
                f"[preflight] {dataset} B={cand['batch_size']} tok={cand['encoder_token_budget']} ckpt={cand['grad_checkpointing']} -> "
                f"passed={res['passed']} "
                + (
                    f"cycle≈{res['estimated_epoch_seconds']:.1f}s ({res['normal_samples_per_second']:.1f} samp/s, "
                    f"{res['normal_body_tokens_per_second']:.0f} tok/s, free={res['free_vram_after_stress_gib']:.2f}GiB)"
                    if res["passed"]
                    else f"ERR={res['error']}"
                ),
                flush=True,
            )
        passed = [c for c in cands_out if c["passed"]]
        if not passed:
            raise RuntimeError(f"All preflight candidates failed for {dataset}")
        # Select highest samples/sec (equivalently fastest per-cycle wall time)
        winner = max(passed, key=lambda c: c["normal_samples_per_second"])
        smoke = _smoke_verify_pair(roots, ds, lock, tr, va, tok, winner["candidate"], device)
        total_sec += smoke["charged_seconds"]
        print(
            f"[smoke] {dataset} PASSED: plain_reload={smoke['S0_plain']['reload_max_abs_logit_diff']:.2e}, "
            f"deconf_reload={smoke['S0_deconf']['reload_max_abs_logit_diff']:.2e}, "
            f"ckpt≈{smoke['S0_deconf']['trainable_checkpoint_mib']}MiB",
            flush=True,
        )
        perf_lock["datasets"][dataset] = {
            "representative_fold": f"{ds}/{td}",
            "candidates": cands_out,
            "selected": winner,
            "smoke": smoke,
        }

    # Estimate full 10-run Stage 0 wall time (typical early-stop & worst-case max_epochs)
    est_typical_s = 0.0
    est_max_s = 0.0
    for ds, _, td in STAGE0_FOLDS:
        sel = perf_lock["datasets"][ds]["selected"]
        sched = DATASET_SCHEDULE[ds]
        tr_n = intake["folds"][f"{ds}/{td}"]["source_train"]["n"]
        steps_ep = _effective_steps_per_epoch(tr_n, sel["candidate"]["batch_size"], sched["max_steps_per_epoch"])
        cycle_s = sel["normal_step_seconds"] * steps_ep
        typical_ep = 10 if ds == "weibo21" else 7
        est_typical_s += 2 * cycle_s * typical_ep * 1.15
        est_max_s += 2 * cycle_s * sched["max_epochs"] * 1.15

    perf_lock["total_charged_seconds"] = total_sec
    perf_lock["feasibility"] = {
        "gpu_budget_hours": STAGE0_GPU_SECONDS / 3600.0,
        "preflight_hours": total_sec / 3600.0,
        "estimated_typical_hours": est_typical_s / 3600.0,
        "estimated_worst_max_epochs_hours": est_max_s / 3600.0,
        "fits_4h_budget_typical": (total_sec + est_typical_s) < STAGE0_GPU_SECONDS,
        "fits_4h_budget_worst": (total_sec + est_max_s) < STAGE0_GPU_SECONDS,
    }
    perf_lock["completed_at"] = now()
    write_json(roots.report / "performance_lock.json", perf_lock)

    head = git_head(roots)
    plan = build_locked_plan(roots, perf_lock, execution_code_ref=head)
    plan_path = roots.report / "run_plan.json"
    write_json(plan_path, plan)
    write_json(
        roots.report / "launch_lock.json",
        {
            "attempt_id": "issue-10",
            "stage": "stage0",
            "task_revision": 1,
            "execution_code_ref": head,
            "plan_sha256": sha(plan_path),
            "sealed_at": now(),
        },
    )
    print(
        f"[preflight] LOCKED! preflight={total_sec:.1f}s | est_typical={est_typical_s/3600:.2f}h | "
        f"est_worst={est_max_s/3600:.2f}h (budget=4.00h)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
