"""Explicit post-handoff entry point. Never imported by the source queue."""

import csv
import gc
import itertools
import math
from statistics import fmean, stdev

import numpy as np
import torch
from .data import build_tokenized_split, verify_encoder_lock
from .eval_stage0 import _diagnostic_bias_gap
from .eval_stage2b import class_metrics, source_diagnostics
from .model import load_base_encoder
from .resources import GPULedger, WorkerGuard, queue_ownership
from .runner import seed_all
from .stage2b_runner import build_stage2b_model, evaluate_stage2b_split
from .stage2b_schedule import audit_convergence
from .stage2c_runner import (
    EN_FOLDS, FOLDS, CONTINUATION_FILE, continuation_metadata,
    load_continuation, stage2c_roots, verify_code,
)
from .stage2c_preflight import historical
from .stage2c_calibration import fit_source_temperature, audit_temperature
from .status_io import read_jsonl, write_jsonl, read_json, write_json, now, sha

SEEDS = (2021, 2022, 2023)
B = 20000
STATS_SEED = 20211219


def source_lock(roots, plan, digest):
    inputs = {}
    for job in plan["jobs"]:
        run = job["id"]
        rd = roots.report / run
        m = read_json(rd / "run_manifest.json")
        path = rd / "predictions_source_val.jsonl"
        if m["source_predictions_sha256"] != sha(path):
            raise ValueError("Source predictions changed")
        inputs[run] = dict(best_sha256=m["best_sha256"], source_sha256=sha(path), T_src=temperature(rd))
    path = roots.report / "source_lock.json"
    body = dict(plan_sha256=digest, inputs=inputs, variant="G1")
    if not path.exists():
        write_json(path, body)
    if read_json(path) != body:
        raise ValueError("Source lock changed")
    return sha(path)


def temperature(rd):
    rows = read_jsonl(rd / "predictions_source_val.jsonl")
    return fit_source_temperature([r["logit"] for r in rows], [r["label"] for r in rows])


def claim_target(roots, job, lock_sha):
    """One exclusive claim per checkpoint. Requires prior post-run verification."""
    path = roots.report / "source_lock.json"
    lock = read_json(path)
    if sha(path) != lock_sha or lock["plan_sha256"] != sha(roots.report / "run_plan.json"):
        raise ValueError("Invalid lock")
    run = job["id"]
    if sha(roots.out / run / "best.pt") != lock["inputs"][run]["best_sha256"]:
        raise ValueError("Wrong checkpoint")
    with (roots.report / run / "target_once.lock").open("x", encoding="utf-8") as f:
        f.write(f"{now()} {lock_sha}")


def verify_attempts(roots, lock, cfg, attempts):
    current = continuation_metadata(roots, lock, cfg)
    prior = lock["prior_continuation_locks"][0]
    historical_meta = dict(current, continuation_lock_sha256=prior["sha256"],
                           continuation_code_ref=prior["continuation_code_ref"])
    fold = cfg["target_domain"]
    sequence = {"gossipcop": [None, historical_meta], "covid": [historical_meta],
                "politifact": [historical_meta, current]}[fold]
    for i, (a, expected) in enumerate(zip(attempts, sequence, strict=True)):
        status = "completed" if i == len(sequence) - 1 else "budget_stopped"
        if a["retry_id"] != i or a["status"] != status or any(
            a.get(k) != (expected or {}).get(k) for k in current
        ):
            raise ValueError(f"Unverified continuation for {fold} attempt {i}")
        if i:
            base = lock if fold == "politifact" else read_json(roots.report / "before_r2" / CONTINUATION_FILE)
            if (a["resumed_from_epoch"], a["resumed_from_step"], a["resumed_stale"], a["resume_sha256"]) != (
                base["resume_epoch"], base["resume_step"], base["resume_stale"], base["resume_sha256"]
            ):
                raise ValueError(f"Wrong resume for {fold}")


def verify_training(roots, plan, digest):
    cont_lock = load_continuation(roots, digest)
    verify_code(roots, plan, cont_lock)
    completed = read_json(roots.out / "TRAINING_COMPLETE")
    ledger = read_json(roots.out / "gpu_ledger.json")
    if (
        completed["completed"] != [j["id"] for j in plan["jobs"]]
        or completed["plan_sha256"] != digest
        or ledger["active"]
        or ledger.get("continuation_lock_sha256") != (
            sha(roots.report / CONTINUATION_FILE) if cont_lock else None
        )
        or ledger["budget_seconds"] != (
            cont_lock["authorized_train_budget_seconds"] if cont_lock else plan["training_budget_seconds"]
        )
        or plan["task_revision"] != 6
        or plan["status"] != "locked"
    ):
        raise ValueError("Unverified queue state")
    for job in plan["jobs"]:
        run = job["id"]
        rd = roots.report / run
        m = read_json(rd / "run_manifest.json")
        cfg = m["cfg"]
        if cont_lock and cfg["dataset"] == "en3":
            verify_attempts(roots, cont_lock, cfg, m["attempts"])
        audit = audit_convergence(
            read_json(rd / "learning_curve.json"), dict(cfg, stop_reason=m["stop_reason"])
        )
        if (
            m["status"] != "completed"
            or m["run_id"] != run
            or cfg != job["cfg"]
            or m["identity"]["execution_code_ref"] != plan["execution_code_ref"]
            or m["identity"]["plan_sha256"] != digest
            or m["identity"]["source_hashes"] != plan["source_hashes"]
            or audit != m["convergence"]
            or sha(roots.out / run / "best.pt") != m["best_sha256"]
            or m["best_sha256"] != read_json(rd / "metrics_source_val.json")["best_sha256"]
            or any(m[k] != 0 for k in ("reload_max_abs_logit_diff", "lower9_max_delta", "emb_delta"))
            or (cfg["cell"] == "G1" and m["base_encoder_max_delta"] != 0)
        ):
            raise ValueError(f"Training audit failed for {run}")
    return cont_lock


def evaluate_one(roots, job, lock_sha):
    run, cfg = job["id"], job["cfg"]
    rd, device = roots.report / run, torch.device("cuda:0")
    seed_all(cfg["seed"])
    enc, tok, _, cap = load_base_encoder(roots.asset / job["encoder_lock"]["path"], local_files_only=True)
    model = build_stage2b_model(enc, tok, cfg, device, grad_checkpointing=False)
    best = torch.load(roots.out / run / "best.pt", map_location="cpu", weights_only=False)
    manifest = read_json(rd / "run_manifest.json")
    if (
        best["identity"] != manifest["identity"]
        or best["selected_on"] != "source_val"
        or best["checkpoint_role"] != "best"
        or best["cfg"] != cfg
    ):
        raise ValueError("Checkpoint identity mismatch")
    model.load_trainable_state_dict(best["trainable_state"])
    args = (roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"])
    va = build_tokenized_split(*args, "source_val", tok, capacity=cap, allow_target=False)
    if va.split_info != job["source_splits"][1]:
        raise ValueError("Source split drift")
    _, src, routing = evaluate_stage2b_split(model, va, device, cfg.get("eval_batch", 32))
    if src != read_jsonl(rd / "predictions_source_val.jsonl"):
        raise ValueError("Source reload mismatch")
    print(now(), run, "source reload identical", flush=True)
    claim_target(roots, job, lock_sha)
    te = build_tokenized_split(*args, "target_test", tok, capacity=cap, allow_target=True)
    metrics, preds, target_routing = evaluate_stage2b_split(model, te, device, cfg.get("eval_batch", 32))
    write_jsonl(rd / "predictions_target_test.jsonl", preds)
    metrics.update(
        class_metrics(preds),
        **_diagnostic_bias_gap(preds),
        threshold=0.5,
        run_id=run,
        target_split=te.split_info,
        best_sha256=manifest["best_sha256"],
        lock_sha256=lock_sha,
        reload_max_abs_logit_diff=0.0,
        epochs=best["epochs"],
        predictions_sha256=sha(rd / "predictions_target_test.jsonl"),
        evaluator_sha256=sha(__file__),
        evaluated_at=now(),
    )
    write_json(rd / "metrics_target_test.json", metrics)
    try:
        model.set_drop_adapters(True)
        anchor, _, _ = evaluate_stage2b_split(model, te, device, cfg.get("eval_batch", 32))
    finally:
        model.set_drop_adapters(False)
    diag = source_diagnostics(model, va, tok, read_json(rd / "source_domain_lexicon.json"), device)
    diag.update(
        run_id=run,
        routing_source_val=routing,
        routing_target_test=target_routing,
        drop_adapters_target_test=anchor,
        anchor_gain_pp={k: 100 * (metrics[k] - anchor[k]) for k in ("macro_f1", "auroc")},
    )
    write_json(rd / "mechanisms.json", diag)


def evaluate():
    roots = stage2c_roots()
    with queue_ownership(roots):
        path = roots.report / "run_plan.json"
        plan, digest = read_json(path), sha(path)
        if read_json(roots.report / "launch_lock.json")["plan_sha256"] != digest or len(plan["jobs"]) != 21:
            raise ValueError("Bad plan")
        cont_lock = verify_training(roots, plan, digest)
        if historical(roots) != plan["stage2b_reuse"]:
            raise ValueError("Legacy drift")
        locks = {k: verify_encoder_lock(roots.asset, k) for k in ("en3", "weibo21")}
        if any(j["encoder_lock"] != locks[j["cfg"]["dataset"]] for j in plan["jobs"]):
            raise ValueError("Encoder drift")
        lock_sha = source_lock(roots, plan, digest)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA required")
        print(now(), "source_lock verified before target claims", lock_sha, flush=True)
        # Separate evaluation ledger. Keep the training ledger immutable.
        from dataclasses import replace

        accounting = replace(roots, out=roots.out / "evaluation")
        accounting.out.mkdir(exist_ok=True)
        spent = read_json(roots.out / "gpu_ledger.json")["charged_seconds"]
        cap = cont_lock["authorized_total_gpu_budget_seconds"] if cont_lock else plan["gpu_budget_seconds"]
        budget = min(plan["postprocessing_seconds"], cap - spent)
        if not 0 < budget <= 3600:
            raise ValueError("Invalid evaluation budget")
        ledger = GPULedger(accounting, budget_seconds=budget)
        for job in plan["jobs"]:
            run = job["id"]
            rd = roots.report / run
            if (rd / "target_once.lock").exists():
                if (
                    read_json(rd / "metrics_target_test.json")["lock_sha256"] != lock_sha
                    or read_json(rd / "mechanisms.json")["run_id"] != run
                ):
                    raise RuntimeError("Incomplete previous claim")
                continue
            # Refuse replay even when a local claim has gone missing.
            if any(
                (rd / name).exists()
                for name in ("metrics_target_test.json", "predictions_target_test.jsonl", "mechanisms.json")
            ):
                raise RuntimeError("Existing target evidence without a local claim, refusing replay")
            phase = ledger.claim("evaluation", run, lock_sha)
            guard = WorkerGuard(phase["deadline"], roots)
            status = "failed"
            try:
                guard.check(120)
                evaluate_one(roots, job, lock_sha)
                gc.collect()
                torch.cuda.empty_cache()
                status = "completed"
            finally:
                guard.watchdog.cancel()
                ledger.finish(status)
            print(now(), run, status, ledger.spent(), flush=True)

        summarize(roots, plan, lock_sha)


def aggregate(rows):
    return {
        name: {
            k: float(np.average([r[k] for r in rows], weights=w))
            for k in ("accuracy", "macro_f1", "auroc", "ece", "ece_T_src")
        }
        for name, w in (("domain_equal", None), ("sample_weighted", [r["n"] for r in rows]))
    }


def macro(hist):
    tn, fp, fn, tp = hist.reshape(-1, 4).T
    return tn / np.maximum(1, 2 * tn + fp + fn) + tp / np.maximum(1, 2 * tp + fp + fn)


def paired(pairs):
    """Shared within-fold row draws across seeds and comparator. Ensemble is separate."""
    rng = np.random.default_rng(STATS_SEED)
    deltas = []
    draws = []
    for fold in FOLDS:
        # columns y, predictions for 3 seeds, baseline, probability ensemble
        rows = np.asarray(pairs[fold], dtype=int)
        unique, counts = np.unique(rows, axis=0, return_counts=True)
        samples = rng.multinomial(len(rows), counts / len(rows), size=B)
        hist = np.vstack([counts, samples])
        scores = np.array(
            [macro(hist @ np.eye(4, dtype=int)[2 * unique[:, 0] + unique[:, i]]) for i in range(1, 6)]
        )
        diffs = np.stack((scores[:3].mean(0) - scores[3], scores[4] - scores[3]))
        deltas.append(diffs[:, 0])
        draws.append(diffs[:, 1:])
    result = {}
    signs = np.array(list(itertools.product([-1, 1], repeat=len(FOLDS))))
    for i, key in enumerate(("single_model_seed_mean", "probability_ensemble")):
        diff = np.array(deltas)[:, i]
        obs = diff.mean()
        boot = np.mean(draws, axis=0)[i]
        result[key] = dict(
            delta=float(obs),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
            p_centered=float((1 + sum(abs(boot - obs) >= abs(obs))) / (B + 1)),
            p_exact_fold_signflip=float(np.mean(abs(signs @ diff / len(diff)) >= abs(obs) - 1e-12)),
            folds=dict(zip(FOLDS, diff.tolist())),
        )
    return result


def baseline_paths(roots):
    with (roots.asset / "reports/openresearch_20261119/runs.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["seed"] != "2021" or r["split_seed"] != "2021":
                continue
            camp, model = r["campaign"], r["model"]
            if (
                r["protocol"] == "weibo21_lodo_v1"
                and camp == "finetune_fulltext_v1"
                and model in ("plain_moe", "erm")
            ):
                yield "ft_" + model, r["domain"], roots.asset / r["result_path"]
            if r["protocol"] == "en3_m3fend_lodo_v1" and model == "cirm_fnd" and r["variant"] == "full":
                if camp in (
                    "finetune_fulltext_batch_ceiling_v1",
                    "finetune_fulltext_v1",
                    "cirm_full_20261109",
                ):
                    yield ("frozen_" if camp == "cirm_full_20261109" else "ft_") + model, r[
                        "domain"
                    ], roots.asset / r["result_path"]
    for fold in EN_FOLDS:
        for name, base, stage in [
            ("Final", roots.report.parent / "stage2a", "s2a"),
            ("S0_plain", roots.report.parent, "s0"),
        ]:
            yield name, fold, base / f"issue-10_{stage}_en3_{fold}_{name}_s2021_r01" / "metrics_target_test.json"


def sorted_rows(path):
    rows = sorted(read_jsonl(path), key=lambda r: r["sample_id"])
    if len(set(r["sample_id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate IDs")
    return rows


def check_pair(left, right):
    if [(p["sample_id"], p["label"]) for p in left] != [(p["sample_id"], p["label"]) for p in right]:
        raise ValueError("Unpaired samples")


def summarize(roots, plan, lock_sha):
    from sklearn.metrics import roc_auc_score, f1_score

    old = roots.report.parent / "stage2b"
    jobs = [(old, d["job"]) for d in plan["stage2b_reuse"].values()] + [
        (roots.report, j) for j in plan["jobs"]
    ]
    per_run, data, stats = {}, {}, {}
    for base, job in jobs:
        run, cfg = job["id"], job["cfg"]
        fold, seed = cfg["target_domain"], cfg["seed"]
        rd = base / run
        saved = read_json(rd / "metrics_target_test.json")
        if (
            saved["predictions_sha256"] != sha(rd / "predictions_target_test.jsonl")
            or saved["best_sha256"] != read_json(rd / "run_manifest.json")["best_sha256"]
            or (
                base == roots.report
                and (
                    saved["lock_sha256"] != lock_sha
                    or (rd / "target_once.lock").read_text().split()[-1] != lock_sha
                )
            )
        ):
            raise ValueError(run)
        rows = sorted_rows(rd / "predictions_target_test.jsonl")
        if any(r["domain"] != fold or r["prediction"] != int(r["logit"] >= 0) for r in rows):
            raise ValueError("Invalid target prediction")
        audit = audit_temperature([r["logit"] for r in rows], [r["label"] for r in rows], temperature(rd))
        if any(
            not math.isclose(saved[k], audit["raw"][k], abs_tol=1e-12)
            for k in ("accuracy", "macro_f1", "f1_real", "f1_fake", "auroc", "ece")
        ):
            raise ValueError("Saved metrics disagree")
        diag = read_json(rd / "mechanisms.json")
        per_run[run] = dict(audit, mechanisms=diag, bias=_diagnostic_bias_gap(rows), n=len(rows))
        data[fold, seed] = rows
        stats[fold, seed] = dict(audit["raw"], n=len(rows), ece_T_src=audit["calibrated"]["ece"])
    if len(data) != 30:
        raise ValueError("Missing runs")
    summary = {s: aggregate([stats[f, s] for f in FOLDS]) for s in SEEDS}
    moments = {
        mode: {
            k: dict(
                mean=fmean(summary[s][mode][k] for s in SEEDS), sd=stdev(summary[s][mode][k] for s in SEEDS)
            )
            for k in keys
        }
        for mode, keys in summary[2021].items()
    }
    ensemble, ens_pred = {}, {}
    for f in FOLDS:
        for s in SEEDS[1:]:
            check_pair(data[f, 2021], data[f, s])
        probs = np.mean([[r["p_fake"] for r in data[f, s]] for s in SEEDS], axis=0)
        y = np.array([r["label"] for r in data[f, 2021]])
        pred = ens_pred[f] = (probs >= 0.5).astype(int)
        ensemble[f] = dict(
            accuracy=float(np.mean(y == pred)),
            macro_f1=float(f1_score(y, pred, average="macro")),
            auroc=float(roc_auc_score(y, probs)),
        )
    comparisons, baselines = {}, {}
    for name, f, path in baseline_paths(roots):
        saved = read_json(path)
        m = saved.get("target_metrics", saved)
        baselines.setdefault(name, {})[f] = dict(
            sha256=sha(path), **{k: m[k] for k in ("n", "accuracy", "macro_f1", "auroc")}
        )
        if f in FOLDS:
            other = sorted_rows(path.parent / "predictions_target_test.jsonl")
            check_pair(data[f, 2021], other)
            comparisons.setdefault(name, {})[f] = [
                [r["label"], *[data[f, s][i]["prediction"] for s in SEEDS], r["prediction"], ens_pred[f][i]]
                for i, r in enumerate(other)
            ]
    for name in ("ft_plain_moe", "ft_erm", "Final", "S0_plain", "ft_cirm_fnd", "frozen_cirm_fnd"):
        if set(baselines[name]) != set(FOLDS if name in comparisons else EN_FOLDS):
            raise ValueError("Incomplete historical baseline: " + name)
    write_json(
        roots.report / "confirmation.json",
        dict(
            source_lock=lock_sha,
            runs=per_run,
            weibo21=summary,
            single_model=moments,
            ensemble_reference=ensemble,
            en3=aggregate([stats[f, 2021] for f in EN_FOLDS]),
            historical=baselines,
            paired={n: paired(v) for n, v in comparisons.items()},
            bootstrap_draws=B,
            seed=STATS_SEED,
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--after-user-resume", action="store_true", required=True)
    parser.parse_args()
    evaluate()
