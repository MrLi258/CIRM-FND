"""Bounded source-only execution; target access requires a separately frozen set.

Usage (from the isolated worktree): python -m cirm_attempts.runner COMMAND
  --asset-root D:/.../experiments [--run-root D:/.../outputs/issue-3]
Commands: prepare, smoke, lock, train, diagnose, lock-target, evaluate-target.
Every GPU command is serial, checks foreign jobs, and uses the shared time ledger.
"""
from __future__ import annotations

import argparse
import functools
import gc
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .assets import Roots, Split, bind_archive, digest, jsonl, now, read_json, sha, source_identity, write_json
from .plan import job_identity, load_plan, lock_plan, prepare
from .resources import GPULedger, BudgetExceeded, check_storage, exclusive, save_checkpoint


def seed_all(value=2021, *, cuda=False):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if cuda:
        torch.cuda.manual_seed_all(value)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def optimizer(model, cfg):
    groups = {}
    registered = set()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if id(parameter) in registered:
                raise RuntimeError("Duplicate optimizer registration")
            registered.add(id(parameter))
            lr = cfg["encoder_lr"] if name.startswith("encoder.") else cfg["lr"]
            decay = cfg["weight_decay"] if parameter.ndim >= 2 and not name.endswith("bias") else 0.
            groups.setdefault((lr, decay), []).append(parameter)
    if len(registered) != sum(1 for p in model.parameters() if p.requires_grad):
        raise RuntimeError("Missing trainable optimizer parameter")
    return torch.optim.AdamW([dict(params=ps, lr=lr, weight_decay=decay)
                             for (lr, decay), ps in groups.items()], betas=(.9, .999), eps=1e-8, fused=True)


def execution_budgets(roots, job):
    path = roots.reports / job["id"] / "execution_budgets.json"
    if path.exists():
        record = read_json(path)
        return record["current"]
    return {"encoder_token_budget": job["cfg"].get("encoder_token_budget", 2048),
            "downstream_token_budget": job["cfg"].get("downstream_token_budget", 4096)}


def record_failure(stage):
    """Persist errors including setup failures when APIs are called without the CLI."""
    def decorate(function):
        @functools.wraps(function)
        def wrapped(roots, plan, job, ledger):
            try:
                return function(roots, plan, job, ledger)
            except BaseException as error:
                path = roots.reports / job["id"] / ("smoke.json" if stage == "smoke" else "run_manifest.json")
                if path.exists():
                    state = read_json(path)
                    if state.get("attempts") and state["attempts"][-1].get("status") == "running":
                        state["attempts"][-1].update(status="failed", ended_at=now(), error=repr(error), error_type=type(error).__name__)
                        if stage == "train":
                            stopped = isinstance(error, BudgetExceeded) and (roots.reports / "attempt_stop.json").exists()
                            state.update(status="budget_stopped" if stopped else ("failed_exhausted" if len(state["attempts"]) == 2 else "failed"), error=repr(error))
                            if stopped:
                                state["attempts"][-1]["status"] = "budget_stopped"
                        write_json(path, state)
                raise
        return wrapped
    return decorate


def apply_budgets(model, budgets):
    model.encoder.token_budget = budgets["encoder_token_budget"]
    model.downstream_token_budget = budgets["downstream_token_budget"]


def lower_budgets(roots, plan, jobs, encoder_budget=None, downstream_budget=None):
    """Only after an observed OOM: reduce internal grouping, preserving science config."""
    if (roots.reports / "target_evaluation_lock.json").exists():
        raise RuntimeError("Target set is locked; execution changes are prohibited")
    oom_evidence = []
    for job in plan["jobs"]:
        for name in ("smoke.json", "run_manifest.json"):
            path = roots.reports / job["id"] / name
            if path.exists() and any(word in path.read_text(encoding="utf-8").lower() for word in ("outofmemoryerror", "out of memory")):
                oom_evidence.append({"path": str(path), "sha256": sha(path)})
    if not oom_evidence:
        raise RuntimeError("Internal budget adjustments require recorded OOM evidence")
    for job in jobs:
        state = read_json(roots.reports / job["id"] / "run_manifest.json")
        if state["status"] == "completed":
            raise RuntimeError("Cannot change completed run execution")
        path = roots.reports / job["id"] / "execution_budgets.json"
        previous = execution_budgets(roots, job)
        current = {"encoder_token_budget": encoder_budget or previous["encoder_token_budget"],
                   "downstream_token_budget": downstream_budget or previous["downstream_token_budget"]}
        if any(not 1 <= current[k] <= previous[k] for k in current) or current == previous:
            raise ValueError("Only a strict positive decrease of internal token budgets is allowed")
        record = read_json(path) if path.exists() else {"run_id": job["id"], "history": []}
        record["history"].append({"recorded_at": now(), "previous": previous, "current": current,
                                  "reason": "OOM_internal_grouping_reduction", "oom_evidence": oom_evidence,
                                  "science_configuration_unchanged": True})
        record["current"] = current
        write_json(path, record)


class Model(nn.Module):
    def __init__(self, roots, plan, job):
        super().__init__()
        from finetune_fulltext.encoding import OnlineEncoder
        from .loader import load_variant
        cfg, dataset = job["cfg"], job["cfg"]["dataset"]
        initialization = torch.load(plan["initialization"][dataset]["path"], map_location="cpu", weights_only=False)
        self.head = load_variant(cfg["variant_id"], cfg["num_domains"], initialization=initialization)
        self.encoder = OnlineEncoder(roots.asset / plan["inputs"][dataset]["encoder"]["path"],
                                     dtype="bfloat16", token_budget=cfg["encoder_token_budget"])
        self.downstream_token_budget = cfg["downstream_token_budget"]
        apply_budgets(self, execution_budgets(roots, job))

    def output(self, docs):
        from .adapter import forward_documents
        return forward_documents(self.head, docs, token_budget=self.downstream_token_budget)


def cuda_device():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Issue 3 requires a BF16-capable CUDA device; CPU is not an alternate protocol")
    return torch.device("cuda:0")


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(value):
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    if value["cuda"]:
        torch.cuda.set_rng_state_all(value["cuda"])


def rng_summary():
    return {"python": digest(str(random.getstate())), "numpy": digest(str(np.random.get_state())),
            "torch": digest(torch.get_rng_state().tolist()),
            "cuda": [digest(v.tolist()) for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else []}


def append_row(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


@torch.no_grad()
def evaluate(model, data, device, guard=None):
    from common.metrics import metrics
    model.eval()
    values = []
    for pos in range(0, len(data.records), 16):
        if guard:
            guard()
        indices = list(range(pos, min(pos + 16, len(data.records))))
        docs, _, _ = data.batch(indices, device, model.encoder)
        values.extend(model.output(docs).logits.float().cpu().tolist())
    predictions = [{"sample_id": row["sample_id"], "domain": row["domain"], "label": row["class_id"],
                    "logit": value, "p_fake": float(torch.tensor(value).sigmoid()), "prediction": int(value >= 0),
                    "body_tokens": len(tokens)} for row, value, tokens in zip(data.records, values, data.ids, strict=True)]
    result = metrics(data.records, values)
    y, pred = np.asarray([row["class_id"] for row in data.records]), np.asarray(values) >= 0
    result.update(true_news_false_positive_rate=float(pred[y == 0].mean()) if (y == 0).any() else None,
                  fake_news_recall=float(pred[y == 1].mean()) if (y == 1).any() else None,
                  predicted_fake_fraction=float(pred.mean()))
    result.update(real_false_positive_rate=result["true_news_false_positive_rate"],
                  fake_recall=result["fake_news_recall"], predicted_fake_ratio=result["predicted_fake_fraction"])
    return result, predictions


def update(model, data, indices, device, opt, scale):
    from .components import objective
    model.train()
    opt.zero_grad(set_to_none=True)
    docs, y, d = data.batch(indices, device, model.encoder)
    output = model.output(docs)
    loss, stats = objective(model.head, output, y, d, scale)
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return {**{key: float(value.detach().cpu()) for key, value in stats.items()},
            "gradient_norm": float(norm), "tokens": sum(docs.lengths), "longest": max(docs.lengths)}


def fixed_smoke_indices(data, encoder):
    """Each source (domain,label), short text and cross-window text; fixed B32."""
    strata = {}
    for i, row in enumerate(data.records):
        strata.setdefault((row["domain"], row["class_id"]), []).append(i)
    chosen = []
    for key in sorted(strata):
        group = sorted(strata[key], key=lambda i: (len(data.ids[i]), data.records[i]["sample_id"]))
        chosen.append(group[0])
        long = next((i for i in group if len(data.ids[i]) > encoder.capacity), group[-1])
        if long not in chosen:
            chosen.append(long)
    if len(chosen) > 32:
        raise RuntimeError("Smoke coverage would exceed logical B32")
    remaining = sorted((i for i in range(len(data.records)) if i not in chosen), key=lambda i: data.records[i]["sample_id"])
    chosen.extend(remaining[:32 - len(chosen)])
    if len(chosen) != 32 or len({int(data.y[i]) for i in chosen}) != 2:
        raise RuntimeError("Smoke cannot cover B32 and both labels")
    if len({int(data.d[i]) for i in chosen}) != len(data.mapping):
        raise RuntimeError("Smoke does not cover all source domains")
    if not any(len(data.ids[i]) > encoder.capacity for i in chosen):
        raise RuntimeError("Smoke needs a real cross-window source document")
    return chosen


def _subset(data, indices):
    result = object.__new__(Split)
    result.records = [data.records[i] for i in indices]
    result.ids = [data.ids[i] for i in indices]
    result.y, result.d = data.y[indices], data.d[indices]
    result.mapping, result.part = data.mapping, data.part
    return result


@record_failure("smoke")
def smoke_job(roots, plan, job, ledger):
    if (roots.reports / "target_evaluation_lock.json").exists():
        raise RuntimeError("No smoke/training may continue after the target set is locked")
    if (roots.reports / "attempt_stop.json").exists():
        raise BudgetExceeded("Optimizer work has stopped for finalization; no additional smoke retry")
    cfg, report = job["cfg"], roots.reports / job["id"]
    path = report / "smoke.json"
    state = read_json(path) if path.exists() else {"run_id": job["id"], "passed": False, "optimizer_steps_reserved": 0, "attempts": []}
    budgets = execution_budgets(roots, job)
    if state.get("passed") and state.get("source") == source_identity(roots) and state.get("execution_budgets") == budgets:
        return state
    remaining = 20 - state["optimizer_steps_reserved"]
    if remaining <= 0:
        raise BudgetExceeded("Cumulative smoke optimizer-step cap reached")
    attempt = {"started_at": now(), "steps_before": state["optimizer_steps_reserved"], "status": "running"}
    state["attempts"].append(attempt)
    state.update(source=source_identity(roots), config=cfg, execution_budgets=budgets, passed=False)
    write_json(path, state)
    device = cuda_device()
    seed_all(cuda=True)
    model = Model(roots, plan, job).to(device)
    source = Split(roots, cfg, "source_train", model.encoder)
    chosen = fixed_smoke_indices(source, model.encoder)
    data = _subset(source, chosen)
    state["sample_ids"] = [row["sample_id"] for row in data.records]
    selection_path = roots.reports / "smoke_selection.json"
    if not selection_path.exists() or state["sample_ids"] != read_json(selection_path)["datasets"][cfg["dataset"]]["sample_ids"]:
        raise RuntimeError("Smoke IDs differ from CPU-verified fixed source selection")
    state["coverage"] = data.stats(model.encoder)
    state["groups"] = {f"{d}/{y}": sum(row["domain"] == d and row["class_id"] == y for row in data.records)
                       for d in sorted(data.mapping) for y in (0, 1)}
    seed_all(cuda=True)
    state["training_rng_after_model_construction"] = rng_summary()
    opt = optimizer(model, cfg)
    initial_bce = evaluate(model, data, device, ledger.check)[0]["bce"]
    witnesses = {"encoder": next(model.encoder.parameters()).detach().cpu().clone(),
                 **{name: value.detach().cpu().clone() for name, value in model.head.named_parameters()}}
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    try:
        for _ in range(remaining):
            ledger.check()
            # Reserve before the update: a crash cannot hide an optimizer step.
            state["optimizer_steps_reserved"] += 1
            write_json(path, state)
            stat = update(model, data, list(range(32)), device, opt, 1.)
            append_row(report / "smoke_steps.jsonl", dict(step=state["optimizer_steps_reserved"], **stat))
        final_metrics, predictions = evaluate(model, data, device, ledger.check)
        updates = {"encoder": float((next(model.encoder.parameters()).detach().cpu() - witnesses.pop("encoder")).abs().max())}
        updates.update({name: float((value.detach().cpu() - witnesses[name]).abs().max()) for name, value in model.head.named_parameters()})
        state["parameter_max_abs_updates"] = updates
        required = ["encoder", "router.", "experts.", "classifier.", "specific.", "invariant."]
        required += ["content_mapping.", "domain_mapping."] if model.head.dual else ["mask_net."]
        if not all(any(value > 0 for name, value in updates.items() if name.startswith(prefix)) for prefix in required):
            raise RuntimeError("Expected participating smoke module did not update")
        if not final_metrics["bce"] < initial_bce:
            raise RuntimeError("Fixed source smoke batch BCE did not decrease")
        checkpoint = roots.run / job["id"] / "smoke_reload.pt"
        smoke_identity = {"run_id": job["id"], "cfg": cfg, "source": state["source"], "initialization": plan["initialization"][cfg["dataset"]]}
        save_checkpoint(roots, checkpoint, {"identity": smoke_identity, "model": model.state_dict()})
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload["identity"] != smoke_identity:
            raise RuntimeError("Smoke reload identity mismatch")
        model.load_state_dict(payload["model"], strict=True)
        del payload
        _, reloaded = evaluate(model, data, device, ledger.check)
        delta = max(abs(a["logit"] - b["logit"]) for a, b in zip(predictions, reloaded, strict=True))
        if delta > 1e-5:
            raise RuntimeError(f"Smoke checkpoint reload changed source prediction: {delta}")
        state.update(passed=True, initial_bce=initial_bce, final_bce=final_metrics["bce"], reload_max_abs_delta=delta,
                     elapsed_seconds=time.perf_counter() - started,
                     peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                     peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
                     smoke_checkpoint_sha256=sha(checkpoint), formal_initialization="reset_from_untrained_paired_source")
        checkpoint.unlink()  # This attempt's disposable smoke weights only.
        attempt.update(status="passed", ended_at=now())
    except BaseException as error:
        attempt.update(status="failed", ended_at=now(), error=repr(error))
        raise
    finally:
        write_json(path, state)
    return state


def actual_imports(model):
    import inspect
    from . import components, adapter
    from finetune_fulltext.encoding import OnlineEncoder
    return {"model": model.head.actual_module_file, "loss": inspect.getsourcefile(components.objective),
            "shared": str(Path(components.__file__).resolve()), "adapter": str(Path(adapter.__file__).resolve()),
            "encoder": inspect.getsourcefile(OnlineEncoder), "runner": str(Path(__file__).resolve())}


def load_best(roots, plan, job, device):
    identity = job_identity(roots, plan, job)
    path = roots.run / job["id"] / "best.pt"
    manifest = read_json(roots.reports / job["id"] / "run_manifest.json")
    if manifest.get("status") != "completed" or sha(path) != manifest["best"]["sha256"]:
        raise RuntimeError("Completed best checkpoint hash/asset identity mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["identity"] != identity or checkpoint["checkpoint_role"] != "best":
        raise RuntimeError("Best checkpoint variant/config/source/input identity mismatch")
    model = Model(roots, plan, job).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    apply_budgets(model, checkpoint["execution_budgets"])
    model.eval()
    return model, checkpoint


@record_failure("train")
def train_job(roots, plan, job, ledger):
    if (roots.reports / "target_evaluation_lock.json").exists():
        raise RuntimeError("No formal training may continue after the target set is locked")
    if (roots.reports / "attempt_stop.json").exists():
        raise BudgetExceeded("Optimizer work has stopped for finalization; no additional formal retry")
    cfg, rd, output = job["cfg"], roots.reports / job["id"], roots.run / job["id"]
    path = rd / "run_manifest.json"
    state = read_json(path)
    identity = job_identity(roots, plan, job)
    if state["status"] == "completed":
        if sha(state["best"]["path"]) != state["best"]["sha256"]:
            raise RuntimeError("Previously completed best checkpoint is missing or changed")
        return state
    attempts = state.setdefault("attempts", [])
    if len(attempts) >= 2:
        raise BudgetExceeded("At most one formal recovery/infrastructure retry per configuration")
    if attempts and state.get("identity") != identity:
        raise RuntimeError("Cannot recover a formally started configuration under modified execution identity")
    checkpoint_path = output / "last.pt"
    recovery = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if checkpoint_path.exists() else None
    if recovery and recovery["identity"] != identity:
        raise RuntimeError("Recovery checkpoint identity mismatch")
    retry_id = len(attempts)
    attempts.append({"retry_id": retry_id, "started_at": now(), "status": "running",
                     "recovery_source": str(checkpoint_path) if recovery else "paired_untrained_initialization",
                     "recovery_sha256": sha(checkpoint_path) if recovery else None,
                     "recovery_step": recovery["step"] if recovery else 0})
    state.update(status="running", stage="source_only_training", identity=identity,
                 retry_count=retry_id, command=" ".join(sys.argv), actual_roots=roots.as_dict(),
                 execution_budgets=execution_budgets(roots, job))
    write_json(path, state)
    device = cuda_device()
    seed_all(cuda=True)
    model = Model(roots, plan, job).to(device)
    data, validation = Split(roots, cfg, "source_train", model.encoder), Split(roots, cfg, "source_val", model.encoder)
    schedule = plan["sampling"][cfg["dataset"]]
    if digest([row["sample_id"] for row in data.records]) != schedule["source_train_order_sha256"]:
        raise RuntimeError("Source sample order changed after preparation")
    order = np.load(schedule["path"], allow_pickle=False)
    opt = optimizer(model, cfg)
    seed_all(cuda=True)
    state["actual_imports"] = actual_imports(model)
    state["initial_rng_summary"] = rng_summary()
    state["token_coverage"] = {"source_train": data.stats(model.encoder), "source_val": validation.stats(model.encoder)}
    state["runtime"] = {"encoder_precision": "CUDA_BF16_autocast", "head_precision": "FP32", "encoder_dropout": "train_on_eval_off",
                        "optimizer": "AdamW", "betas": [.9, .999], "eps": 1e-8, "fused": True, "scheduler": None,
                        "encoder_token_budget": model.encoder.token_budget, "downstream_token_budget": model.downstream_token_budget}
    step, best, stale = 0, (-1., float("-inf")), 0
    if recovery:
        model.load_state_dict(recovery["model"], strict=True)
        opt.load_state_dict(recovery["optimizer"])
        restore_rng(recovery["rng"])
        step, best, stale = recovery["step"], tuple(recovery["best"]), recovery["stale"]
        del recovery
    durable_best = output / "best.pt"
    if durable_best.exists():
        saved_best = torch.load(durable_best, map_location="cpu", weights_only=False)
        if saved_best["identity"] != identity:
            raise RuntimeError("Durable best checkpoint identity mismatch on recovery")
        best = max(best, (saved_best["validation"]["domain_macro_f1"], -saved_best["validation"]["bce"]))
        del saved_best
    write_json(path, state)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    tokens = 0
    completed_steps = 0
    try:
        for index in range(step, len(order)):
            if stale >= cfg["patience"]:
                break
            ledger.check()
            indices = order[index].tolist()
            scale = min(1., max(0., (index + 1 - schedule["steps_per_epoch"]) / (2 * schedule["steps_per_epoch"])))
            write_json(rd / "step_inflight.json", {"retry_id": retry_id, "schedule_step": index + 1,
                       "status": "reserved", "recorded_at": now()})
            stat = update(model, data, indices, device, opt, scale)
            step, completed_steps = index + 1, completed_steps + 1
            tokens += stat["tokens"]
            append_row(rd / "train_log.jsonl", dict(step=step, retry_id=retry_id, auxiliary_scale=scale,
                       sample_ids=[data.records[i]["sample_id"] for i in indices], **stat))
            write_json(rd / "step_inflight.json", {"retry_id": retry_id, "schedule_step": step,
                       "status": "completed", "recorded_at": now()})
            if step == 1 or step % 10 == 0:
                write_json(rd / "live.json", {"step": step, "retry_id": retry_id, "recorded_at": now(), **stat})
            if step % schedule["steps_per_epoch"]:
                continue
            metrics, predictions = evaluate(model, validation, device, ledger.check)
            score = (metrics["domain_macro_f1"], -metrics["bce"])
            improved = score > best
            if improved:
                best, stale = score, 0
                save_checkpoint(roots, output / "best.pt", {"identity": identity, "cfg": cfg, "checkpoint_role": "best",
                                "model": model.state_dict(), "step": step, "epoch": step // schedule["steps_per_epoch"],
                                "validation": metrics, "selected_on": "source_val", "retry_id": retry_id,
                                "execution_budgets": execution_budgets(roots, job), "source_predictions": predictions})
                jsonl(rd / "predictions_source_val.jsonl", predictions)
                write_json(rd / "metrics_source_val.json", metrics)
            else:
                stale += 1
            save_checkpoint(roots, checkpoint_path, {"identity": identity, "checkpoint_role": "last", "model": model.state_dict(),
                            "optimizer": opt.state_dict(), "step": step, "best": best, "stale": stale,
                            "rng": rng_state(), "retry_id": retry_id, "execution_budgets": execution_budgets(roots, job)})
            append_row(rd / "learning_curve.jsonl", {"step": step, "epoch": step // schedule["steps_per_epoch"],
                       "retry_id": retry_id, "improved": improved, "stale_epochs": stale, **metrics})
            print(job["id"], f"epoch={step // schedule['steps_per_epoch']}", f"source_macro_f1={metrics['domain_macro_f1']:.6f}", flush=True)
        selected = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
        if selected["identity"] != identity:
            raise RuntimeError("Selected checkpoint identity mismatch")
        model.load_state_dict(selected["model"], strict=True)
        apply_budgets(model, selected["execution_budgets"])
        reproduced_metrics, reproduced = evaluate(model, validation, device, ledger.check)
        original = selected["source_predictions"]
        if [p["sample_id"] for p in original] != [p["sample_id"] for p in reproduced]:
            raise RuntimeError("Best source prediction identity changed")
        reload_delta = max(abs(p["logit"] - q["logit"]) for p, q in zip(original, reproduced, strict=True))
        if reload_delta > 1e-5:
            raise RuntimeError(f"Best reload source predictions mismatch: {reload_delta}")
        jsonl(rd / "predictions_source_val.jsonl", original)
        write_json(rd / "metrics_source_val.json", selected["validation"])
        state.update(status="completed", stage="source_only_training_complete", completed_at=now(),
                     selected_step=selected["step"], selected_epoch=selected["epoch"], optimizer_steps=step,
                     early_stopping_stale_epochs=stale, best={"path": str(output / "best.pt"), "sha256": sha(output / "best.pt"),
                     "status": "retained_local", "backed_up": False}, source_metrics=reproduced_metrics,
                     reload_max_abs_delta=reload_delta, checkpoint_selection=plan["selection"])
        state["best"]["execution_budgets"] = selected["execution_budgets"]
        # Best is verified; keep only this attempt's best, never legacy checkpoints.
        checkpoint_path.unlink()
        state["last"] = {"path": str(checkpoint_path), "status": "not_retained", "reason": "completed_best_reload_verified"}
        attempts[-1].update(status="completed", ended_at=now())
    except BaseException as error:
        stopped = isinstance(error, BudgetExceeded) and (roots.reports / "attempt_stop.json").exists()
        attempts[-1].update(status="budget_stopped" if stopped else "failed", ended_at=now(), error=repr(error))
        state.update(status="budget_stopped" if stopped else ("failed" if retry_id == 0 else "failed_exhausted"), error=repr(error))
        raise
    finally:
        log_path = rd / "train_log.jsonl"
        logged = [json.loads(row) for row in log_path.read_text(encoding="utf-8").splitlines()] if log_path.exists() else []
        state["confirmed_optimizer_steps_including_replay"] = len(logged)
        state["confirmed_tokens_including_replay"] = sum(row["tokens"] for row in logged)
        state["latest_update_reservation"] = read_json(rd / "step_inflight.json") if (rd / "step_inflight.json").exists() else None
        if (output / "best.pt").exists() and state.get("status") != "completed":
            state["best"] = {"path": str(output / "best.pt"), "sha256": sha(output / "best.pt"),
                             "status": "retained_local", "backed_up": False, "reload_verified": False,
                             "selection_scope": "source_validation_among_completed_epochs_of_incomplete_run"}
        if checkpoint_path.exists():
            state["last"] = {"path": str(checkpoint_path), "sha256": sha(checkpoint_path), "status": "retained_local"}
        attempts[-1].update(optimizer_steps_this_invocation=completed_steps, tokens_this_invocation=tokens,
                            elapsed_seconds=time.perf_counter() - started,
                            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                            peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30)
        write_json(path, state)
    return state


def diagnose_job(roots, plan, job, ledger):
    from .diagnostics import extract_diagnostic_caches, run_cached_diagnostics
    rd = roots.reports / job["id"]
    manifest = read_json(rd / "run_manifest.json")
    if manifest["status"] != "completed":
        raise RuntimeError("Diagnostics require a completed source-selected best")
    device = cuda_device()
    model, checkpoint = load_best(roots, plan, job, device)
    del checkpoint
    train = Split(roots, job["cfg"], "source_train", model.encoder)
    val = Split(roots, job["cfg"], "source_val", model.encoder)
    identity = {"run_id": job["id"], "variant_id": job["cfg"]["variant_id"], "checkpoint_role": "best",
                "checkpoint_sha256": manifest["best"]["sha256"], "execution_code_ref": plan["execution_code_ref"]}
    # Cache includes roughly 14k FP32 features/sample; reserve both temp and final.
    n = min(len(train.records), job["cfg"]["num_domains"] * 2 * 128) + len(val.records)
    check_storage(roots, n * 14000 * 4 * 2)
    paths = extract_diagnostic_caches(model, train, val, roots.run / job["id"] / "diagnostics", identity,
                                     guard=ledger.check, token_budget=model.downstream_token_budget)
    # Probe records and summaries are shareable; representation caches remain local.
    result = run_cached_diagnostics(*paths, rd / "diagnostics", roots.reports / "probe_protocol.json")
    write_json(rd / "diagnostics_complete.json", {"recorded_at": now(), **result, "cache_paths": [str(p) for p in paths]})
    return result


def lock_target_set(roots, plan, partial_reason=None):
    path = roots.reports / "target_evaluation_lock.json"
    if path.exists():
        return read_json(path)
    complete, missing = [], []
    for job in plan["jobs"]:
        rd = roots.reports / job["id"]
        state = read_json(rd / "run_manifest.json")
        if state["status"] == "completed":
            if not (rd / "diagnostics_complete.json").exists():
                raise RuntimeError(f"Source diagnostics missing before target lock: {job['id']}")
            if sha(state["best"]["path"]) != state["best"]["sha256"]:
                raise RuntimeError("Best changed before target lock")
            complete.append({"run_id": job["id"], "best_sha256": state["best"]["sha256"],
                             "diagnostics_sha256": sha(rd / "diagnostics_complete.json")})
        else:
            missing.append({"run_id": job["id"], "status": state["status"], "reason": state.get("error", "not_completed")})
    if missing and not partial_reason:
        raise RuntimeError("Partial evaluation requires an explicit recorded budget/failure reason and locked completed set")
    if missing:
        ledger_path = roots.reports / "resource_ledger.json"
        ledger = read_json(ledger_path) if ledger_path.exists() else {}
        budget_evidence = ledger.get("gpu_seconds_used", 0) >= 48 * 3600 or bool(ledger.get("storage_error"))
        stop_path = roots.reports / "attempt_stop.json"
        if stop_path.exists():
            stop = read_json(stop_path)
            budget_evidence = budget_evidence or (stop.get("reason_code") == "finalization_time_reserve"
                                                  and stop.get("conservative_seconds_used", 0) >= 46 * 3600)
        failure_evidence = all(row["status"] == "failed_exhausted" for row in missing)
        if not (budget_evidence or failure_evidence):
            raise RuntimeError("Partial set needs recorded exhausted budget or exhausted formal failures; a free-text reason alone is insufficient")
    result = {"attempt_id": "issue-3", "locked_at": now(), "execution_code_ref": plan["execution_code_ref"],
              "plan_sha256": sha(roots.reports / "run_plan.json"), "probe_protocol_sha256": sha(roots.reports / "probe_protocol.json"),
              "completed": complete, "missing": missing, "partial_reason": partial_reason,
              "threshold": .5, "selection": "source_only", "exploratory": True}
    write_json(path, result)
    return result


def evaluate_target_job(roots, plan, job, ledger):
    lock = read_json(roots.reports / "target_evaluation_lock.json")
    if lock["plan_sha256"] != sha(roots.reports / "run_plan.json") or lock["probe_protocol_sha256"] != sha(roots.reports / "probe_protocol.json"):
        raise RuntimeError("Target evaluation lock no longer matches plan/protocol")
    selected = next((row for row in lock["completed"] if row["run_id"] == job["id"]), None)
    if not selected:
        raise RuntimeError("This run is not in the locked target set")
    rd = roots.reports / job["id"]
    result_path = rd / "target_result.json"
    if result_path.exists():
        return read_json(result_path)
    marker = rd / "target_evaluation_started.json"
    if marker.exists():
        raise RuntimeError("Target evaluation already started without a complete result; no hidden repeated evaluation")
    if sha(roots.run / job["id"] / "best.pt") != selected["best_sha256"]:
        raise RuntimeError("Target evaluation best checksum changed")
    if sha(rd / "diagnostics_complete.json") != selected["diagnostics_sha256"]:
        raise RuntimeError("Source diagnostics changed after target evaluation set was locked")
    write_json(marker, {"started_at": now(), "lock_sha256": sha(roots.reports / "target_evaluation_lock.json")})
    device = cuda_device()
    model, checkpoint = load_best(roots, plan, job, device)
    del checkpoint
    target = Split(roots, job["cfg"], "target_test", model.encoder, allow_target=True)
    metrics, predictions = evaluate(model, target, device, ledger.check)
    jsonl(rd / "predictions_target_test.jsonl", predictions)
    result = {"run_id": job["id"], "variant_id": job["cfg"]["variant_id"], "dataset": job["cfg"]["dataset"],
              "target_domain": job["cfg"]["target_domain"], "best_sha256": selected["best_sha256"],
              "target_metrics": metrics, "coverage": target.stats(model.encoder), "completed_at": now(), "threshold": .5}
    write_json(result_path, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "smoke", "lock", "train", "diagnose", "lock-target", "evaluate-target", "lower-budgets"))
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--run-root")
    parser.add_argument("--run-id")
    parser.add_argument("--partial-reason")
    parser.add_argument("--encoder-token-budget", type=int)
    parser.add_argument("--downstream-token-budget", type=int)
    args = parser.parse_args(argv)
    roots = Roots.create(args.asset_root, args.run_root)
    bind_archive(roots)
    with exclusive(roots):
        if args.command == "prepare":
            plan = prepare(roots)
            print(json.dumps({"status": plan["status"], "jobs": len(plan["jobs"]), "gpu_used": False}))
            return
        if args.command == "lock":
            print(json.dumps({"status": lock_plan(roots)["status"]}))
            return
        plan = load_plan(roots, require_locked=args.command not in {"smoke", "lower-budgets"})
        if args.command == "lock-target":
            print(json.dumps(lock_target_set(roots, plan, args.partial_reason)))
            return
        jobs = [job for job in plan["jobs"] if not args.run_id or job["id"] == args.run_id]
        if not jobs:
            raise ValueError("Run ID is outside the eight authorized configurations")
        if args.command == "lower-budgets":
            lower_budgets(roots, plan, jobs, args.encoder_token_budget, args.downstream_token_budget)
            return
        if args.command == "evaluate-target":
            locked = read_json(roots.reports / "target_evaluation_lock.json")
            allowed = {row["run_id"] for row in locked["completed"]}
            jobs = [job for job in jobs if job["id"] in allowed]
        for job in jobs:
            if args.command == "train":
                prior = plan["jobs"][:plan["jobs"].index(job)]
                if any(read_json(roots.reports / row["id"] / "run_manifest.json")["status"] not in {"completed", "failed_exhausted"} for row in prior):
                    raise RuntimeError("Formal execution must follow fixed Chinese A-D then English A-D order")
            function = {"smoke": smoke_job, "train": train_job, "diagnose": diagnose_job, "evaluate-target": evaluate_target_job}[args.command]
            ledger = GPULedger(roots)
            try:
                with ledger.session(args.command, job["id"]):
                    result = function(roots, plan, job, ledger)
            except BaseException as error:
                # Includes CUDA/model/tokenizer/setup errors before inner training try.
                status_path = roots.reports / job["id"] / ("smoke.json" if args.command == "smoke" else "run_manifest.json")
                if args.command in {"smoke", "train"} and status_path.exists():
                    state = read_json(status_path)
                    if state.get("attempts") and state["attempts"][-1].get("status") == "running":
                        state["attempts"][-1].update(status="failed", ended_at=now(), error=repr(error), error_type=type(error).__name__)
                        if args.command == "train":
                            state.update(status="failed_exhausted" if len(state["attempts"]) == 2 else "failed", error=repr(error))
                        write_json(status_path, state)
                raise
            print(json.dumps({"run_id": job["id"], "stage": args.command, "status": result.get("status", "completed")}))
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
