"""The finite, paired Issue 3 matrix and immutable source/input manifests."""
from __future__ import annotations

import math
import platform
import subprocess
from pathlib import Path

from .assets import bind_archive, digest, now, read_json, sha, source_identity, verify_inputs, write_json
from .resources import save_checkpoint, check_storage

BASE_COMMIT = "c483208d46bef1f2e6d46e8f4fa29020b446d766"
VARIANTS = ("cirm_mask_uncond_v1", "cirm_dual_uncond_v1", "cirm_mask_cond_v1", "cirm_dual_cond_v1")
DATASETS = (("weibo21", "disasters"), ("en3", "covid"))


def configs(roots):
    jobs = []
    for dataset, target in DATASETS:
        for cell, variant in zip("ABCD", VARIANTS):
            path = roots.code / "CIRM-FND/variants" / variant / "configs" / f"{dataset}_{target}.json"
            cfg = read_json(path)
            expected = f"issue-3_{dataset}_{target}_{cell}_s2021_r01"
            fixed = dict(attempt_id="issue-3", task_revision=1, variant_id=variant, cell=cell,
                         run_id=expected, seed=2021, split_seed=2021, batch_size=32, full_text=True,
                         encoder_trainable=True, max_epochs=20, patience=5, encoder_lr=2e-5,
                         lr=3e-4, weight_decay=.01, clip=1, threshold=.5, counterfactual=False,
                         encoder_token_budget=2048, downstream_token_budget=4096)
            if any(cfg.get(k) != v for k, v in fixed.items()):
                raise RuntimeError(f"Configuration differs from fixed Issue 3 matrix: {path}")
            if cfg["loss"] != dict(domain_specific=.1, domain_adv=.1, route=0, prediction=0, specialization=0):
                raise RuntimeError("Issue 3 objective weights changed")
            jobs.append({"id": expected, "cfg": cfg, "config_path": path.relative_to(roots.code).as_posix(), "config_sha256": sha(path)})
    return jobs


def prepare(roots):
    """CPU only: verify assets, freeze paired head init and all possible sample batches."""
    import numpy as np
    import torch
    from .loader import make_initialization, initialization_summary
    bind_archive(roots)
    from common.data import BalancedSampler, select_records
    path = roots.reports / "run_plan.json"
    if path.exists():
        existing = load_plan(roots, require_locked=False)
        if existing["status"] == "prepared_cpu":
            existing["source"] = source_identity(roots)
            existing["budget"].update(implementation_finalization_reserve_hours=2,
                                      reserve_policy="Stop optimizer work at46h; remaining2h belongs to diagnostics/evaluation within the same48h cap.")
            existing["prepared_source_refreshed_at"] = now()
            write_json(path, existing)
        return existing
    torch.set_num_threads(2)
    jobs = configs(roots)
    inputs, initializations, schedules = {}, {}, {}
    for job in jobs:
        cfg, dataset = job["cfg"], job["cfg"]["dataset"]
        if dataset in inputs:
            continue
        inputs[dataset] = verify_inputs(roots, cfg)
        initialization = make_initialization(cfg["num_domains"], seed=2021)
        init_path = roots.run / "initialization" / f"{dataset}_head.pt"
        save_checkpoint(roots, init_path, initialization)
        initializations[dataset] = {**initialization_summary(initialization), "path": str(init_path), "file_sha256": sha(init_path),
                                   "encoder_source": inputs[dataset]["encoder"], "encoder_not_copied": True}
        records = select_records(cfg, "source_train")
        sampler = BalancedSampler(records, 32, 2021)
        steps_epoch = math.ceil(len(records) / 32)
        order = np.asarray([sampler.next() for _ in range(20 * steps_epoch)], dtype=np.int32)
        order_path = roots.run / "initialization" / f"{dataset}_sample_order.npy"
        np.save(order_path, order, allow_pickle=False)
        id_order = [row["sample_id"] for row in records]
        schedules[dataset] = {"path": str(order_path), "sha256": sha(order_path), "steps_per_epoch": steps_epoch,
                              "max_steps": len(order), "logical_batch": 32, "source_train_order_sha256": digest(id_order),
                              "sampler": "archived common.data.BalancedSampler", "sampler_seed": 2021,
                              "first_batches": [[id_order[i] for i in row] for row in order[:3]],
                              "full_sample_id_order_sha256": digest([[id_order[i] for i in row] for row in order])}
        check_storage(roots)
    plan = {"attempt_id": "issue-3", "task_revision": 1, "base_commit": BASE_COMMIT, "status": "prepared_cpu",
            "created_at": now(), "roots": roots.as_dict(), "jobs": jobs, "inputs": inputs,
            "initialization": initializations, "sampling": schedules, "source": source_identity(roots),
            "execution_code_ref": None, "budget": {"formal_runs": 8, "smoke_steps_per_run": 20, "max_retries_per_run": 1,
            "gpu_hours": 48, "new_asset_gib": 20, "free_disk_floor_gib": 25,
            "implementation_finalization_reserve_hours": 2,
            "reserve_policy": "Stop optimizer work at46h; remaining2h belongs to diagnostics/evaluation within the same48h cap."},
            "selection": "source_val_domain_macro_f1_then_lower_sample_mean_bce_then_earlier_checkpoint",
            "sampling_notes": "Same logical batch members/order across all four variants; length groups restore order before one loss.",
            "determinism_limits": "Identical initialization and sample order; CUDA SDPA/cuDNN/fused AdamW may not be bitwise deterministic."}
    write_json(roots.reports / "initialization_manifest.json", {"created_at": now(), "initializations": initializations,
               "sampling": schedules, "training_rng_reset": {"python": 2021, "numpy": 2021, "torch_cpu": 2021, "torch_cuda": 2021},
               "model_rng_separate": True, "smoke_weights_reused": False})
    write_json(path, plan)
    for job in jobs:
        write_json(roots.reports / job["id"] / "run_manifest.json", {
            "attempt_id": "issue-3", "task_revision": 1, "run_id": job["id"], "variant_id": job["cfg"]["variant_id"],
            "parent_variant": "proposed_v1", "status": "not_run", "stage": "prepared_cpu", "cfg": job["cfg"],
            "input_identity": inputs[job["cfg"]["dataset"]], "checkpoint_status": "not_created", "retry_count": 0})
    write_json(roots.reports / "environment.json", {
        "recorded_at": now(), "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "numpy": np.__version__, "cuda_build": torch.version.cuda,
        "gpu_runtime_inspected": False, "roots": roots.as_dict()})
    return plan


def load_plan(roots, *, require_locked=True, verify_assets=True):
    plan = read_json(roots.reports / "run_plan.json")
    if plan["roots"] != roots.as_dict():
        raise RuntimeError("Root binding differs from plan")
    if plan["jobs"] != configs(roots):
        raise RuntimeError("Fixed configuration files changed")
    if require_locked:
        if plan["status"] != "locked" or not plan["execution_code_ref"]:
            raise RuntimeError("Plan must be locked after all checks/smokes and before formal training")
        if plan["source"] != source_identity(roots):
            raise RuntimeError("Execution source changed after lock")
    for dataset, init in plan["initialization"].items():
        if sha(init["path"]) != init["file_sha256"] or sha(plan["sampling"][dataset]["path"]) != plan["sampling"][dataset]["sha256"]:
            raise RuntimeError("Paired initialization/sampling file changed")
    if verify_assets:
        for dataset, _ in DATASETS:
            job = next(j for j in plan["jobs"] if j["cfg"]["dataset"] == dataset)
            verify_inputs(roots, job["cfg"], plan["inputs"][dataset])
    return plan


def lock_plan(roots):
    plan = load_plan(roots, require_locked=False)
    if plan["status"] == "locked":
        return load_plan(roots)
    for name in ("implementation_checks.json", "gradient_checks.json"):
        report = read_json(roots.reports / name)
        if report.get("passed") is not True:
            raise RuntimeError(f"Required checks not passed: {name}")
        from .loader import source_identity as variant_source
        if report.get("actual_source") != {variant: variant_source(variant) for variant in VARIANTS}:
            raise RuntimeError(f"Required CPU checks refer to different implementation sources: {name}")
        if any(sha(path) != value for path, value in report.get("test_source", {}).items()):
            raise RuntimeError(f"Required CPU test source changed: {name}")
        if report.get("runner_source") and any(sha(path) != value for path, value in report["runner_source"].items()):
            raise RuntimeError(f"Required runner checks refer to changed source: {name}")
    source = source_identity(roots)
    for job in plan["jobs"]:
        smoke = read_json(roots.reports / job["id"] / "smoke.json")
        from .runner import execution_budgets
        if not smoke.get("passed") or smoke["source"] != source or smoke["optimizer_steps_reserved"] > 20:
            raise RuntimeError(f"Smoke missing, exceeded budget or execution source changed: {job['id']}")
        if smoke["execution_budgets"] != execution_budgets(roots, job):
            raise RuntimeError("Execution budgets changed after smoke; remaining smoke allowance must cover validation")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=roots.code, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", *source.keys()], cwd=roots.code, text=True)
    if dirty.strip():
        raise RuntimeError("Commit execution files before locking the formal plan")
    plan.update(status="locked", locked_at=now(), source=source, execution_code_ref=head)
    plan["execution_budgets"] = {job["id"]: execution_budgets(roots, job) for job in plan["jobs"]}
    write_json(roots.reports / "run_plan.json", plan)
    return plan


def job_identity(roots, plan, job):
    dataset = job["cfg"]["dataset"]
    return {"attempt_id": "issue-3", "task_revision": 1, "run_id": job["id"],
            "variant_id": job["cfg"]["variant_id"], "configuration": job["cfg"],
            "config_sha256": job["config_sha256"], "execution_code_ref": plan["execution_code_ref"],
            "source": plan["source"], "input_identity": plan["inputs"][dataset],
            "initialization": plan["initialization"][dataset], "sampling": plan["sampling"][dataset]}
