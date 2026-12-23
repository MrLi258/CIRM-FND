import argparse
from cirm_v3.eval_bilingual import subgroups, paired, DRAWS
import json
import os
import threading
import time

import numpy as np
import torch

from issue10.data import build_tokenized_split
from .runner import load_encoder, build_model
from issue10.resources import queue_ownership
from .runner import check_storage
from cirm_v3.calibration import calibrate
from issue10.data import compute_metrics
from issue10.stage2b_runner import verify_code
from issue10.status_io import read_json, read_jsonl, write_json, write_jsonl, sha, now
from . import stage_roots
from .plan import REPEATS, BASELINES, TOPICS, AUDIT, matrix
from .runner import evaluate_split


def source_entry(roots, job, plan, digest):
    run = job["id"]
    rd = roots.report / run
    manifest = read_json(rd / "run_manifest.json")
    ident = manifest["identity"]
    pred = rd / "predictions_source_val.jsonl"
    best = roots.out / run / "best.pt"
    if not (
        manifest["status"] == "completed"
        and manifest["cfg"] == job["cfg"]
        and ident["run_id"] == run
        and ident["plan_sha256"] == digest
        and ident["execution_code_ref"] == plan["execution_code_ref"]
        and ident["source_hashes"] == plan["source_hashes"]
        and (
            "model_id" in job["cfg"]
            or job["cfg"]["cell"] == "FT_ERM"
            or manifest["emb_delta"] == manifest["base_encoder_max_delta"] == 0
        )
        and manifest["reload_max_abs_logit_diff"] == 0
        and sha(best) == manifest["best_sha256"]
        and sha(pred) == manifest["source_predictions_sha256"]
    ):
        raise ValueError(f"Source verification failed {run}")
    state = torch.load(best, map_location="cpu", weights_only=False)
    if not (
        state["identity"] == ident
        and state["checkpoint_role"] == "best"
        and state["selected_on"] == "source_val"
        and state["cfg"] == job["cfg"]
        and state["validation"] == manifest["source_val"]
    ):
        raise ValueError("Bad checkpoint")
    rows = read_jsonl(pred)
    if len(rows) != job["source_splits"][1]["n"] or any(
        r["domain"] == job["cfg"]["target_domain"] for r in rows
    ):
        raise ValueError("Invalid validation coverage")
    cfg = job["cfg"]
    fit = calibrate(rows, cfg["target_domain"], cfg["use_loso_tau"], allow_target=False)
    return dict(
        **fit,
        best_sha256=manifest["best_sha256"],
        epochs=state["epochs"],
        source_predictions_sha256=sha(pred),
        manifest_sha256=sha(rd / "run_manifest.json"),
    )


def claim(report, digest, entries):
    source = report / "source_lock.json"
    once = report / "target_once.lock"
    if len(entries) != 72 or any(not 0 < e["T_src"] < np.inf for e in entries.values()):
        raise ValueError("Require all 72 source locks")
    if once.exists() or source.exists() or any(report.glob("*/predictions_target_test.jsonl")):
        raise FileExistsError("Existing evaluation evidence")
    with source.open("x", encoding="utf8") as f:
        json.dump(dict(plan_sha256=digest, runs=entries, at=now()), f, indent=2, allow_nan=False)
    lock_sha = sha(source)
    with once.open("x", encoding="utf8") as f:
        json.dump(dict(source_lock_sha256=lock_sha, run_ids=list(entries), at=now()), f)
    return lock_sha


def target(roots, job, entry, lock_sha):
    run, cfg = job["id"], job["cfg"]
    if (
        sha(roots.report / "source_lock.json") != lock_sha
        or read_json(roots.report / "target_once.lock")["source_lock_sha256"] != lock_sha
        or read_json(roots.report / "source_lock.json")["runs"][run] != entry
    ):
        raise ValueError("Missing lock")
    rd = roots.report / run
    path = roots.out / run / "best.pt"
    if sha(path) != entry["best_sha256"]:
        raise ValueError("Checkpoint drift")
    enc, tok, _, cap = load_encoder(roots.asset / job["encoder_lock"]["path"], cfg)
    device = torch.device("cuda:0")
    model = build_model(enc, tok, cfg, device)
    model.load_trainable_state_dict(
        torch.load(path, map_location="cpu", weights_only=False)["trainable_state"]
    )
    args = (roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"])
    va = build_tokenized_split(*args, "source_val", tok, capacity=cap, allow_target=False)
    _, source, _ = evaluate_split(model, va, device)
    if va.split_info != job["source_splits"][1] or source != read_jsonl(rd / "predictions_source_val.jsonl"):
        raise ValueError("Best reload mismatch")
    te = build_tokenized_split(*args, "target_test", tok, capacity=cap, allow_target=True)
    if te.split_info["manifest_sha256"] != job["source_splits"][0]["manifest_sha256"]:
        raise ValueError("Target split drift")
    if (
        cfg["dataset"] == "finefake"
        and te.split_info["jsonl_sha256"]
        != read_json(roots.code / AUDIT)["folds"][cfg["target_domain"]]["sha256"]["target_test.jsonl"]
    ):
        raise ValueError("Target SHA")
    raw, preds, routing = evaluate_split(model, te, device, split="target_test")
    scaled = [r["logit"] / entry["T_src"] for r in preds]
    shifted = [z - entry["tau_src"] for z in scaled]
    for r, z in zip(preds, shifted):
        r.update(
            raw_prediction=r["prediction"],
            prediction=int(z >= 0),
            calibrated_logit=z,
            calibrated_p_fake=float(np.exp(-np.logaddexp(0.0, -z))),
        )
    metrics = compute_metrics(te.records, shifted)
    audit = dict(
        raw=raw, tau_zero=compute_metrics(te.records, scaled), T_src=entry["T_src"], tau_src=entry["tau_src"]
    )
    metrics.update(routing=routing, subgroups=subgroups(preds) if cfg["dataset"] == "finefake" else None)
    p = rd / "predictions_target_test.jsonl"
    write_jsonl(p, preds)
    write_json(
        rd / "metrics_target_test.json",
        dict(
            metrics,
            run_id=run,
            source_lock_sha256=lock_sha,
            best_sha256=entry["best_sha256"],
            target_split=te.split_info,
            calibration=audit,
            predictions_sha256=sha(p),
        ),
    )
    return preds, te.split_info


def evaluate(roots):
    plan_path = roots.report / "run_plan.json"
    plan = read_json(plan_path)
    digest = sha(plan_path)
    marker = read_json(roots.out / "TRAINING_COMPLETE")
    ledger = read_json(roots.out / "gpu_ledger.json")
    if not (
        marker["status"] == "TRAINING_COMPLETE"
        and marker["completed"] == [j["id"] for j in plan["jobs"]]
        and marker["plan_sha256"] == digest == read_json(roots.report / "launch_lock.json")["plan_sha256"]
        and ledger["active"] is None
        and ledger["charged_seconds"] == marker["gpu_spent_seconds"] <= 194400
        and plan["postprocessing_seconds"] == 7200
        and len(plan["jobs"]) == 72
    ):
        raise RuntimeError("Training or budget verification failed")
    verify_code(roots, plan)
    if matrix(roots) != (plan["jobs"], plan["controls"]):
        raise RuntimeError("Matrix drift")
    entries = {j["id"]: source_entry(roots, j, plan, digest) for j in plan["jobs"]}
    lock = claim(roots.report, digest, entries)
    data = {seed: {fold: {} for fold in TOPICS} for seed in (2021, 2022, 2023)}
    for job in plan["jobs"]:
        check_storage(roots)
        cfg = job["cfg"]
        fold = cfg["target_domain"]
        preds, split = target(roots, job, entries[job["id"]], lock)
        data[cfg["seed"]][fold][cfg["cell"]] = preds
        if cfg["cell"] == "V3_debiased":
            for name, ref in plan["controls"][fold].items():
                prior = roots.code / ref["directory"] / ref["id"]
                path = prior / "predictions_target_test.jsonl"
                if (
                    sha(path) != ref["predictions_sha256"]
                    or read_json(prior / "metrics_target_test.json")["target_split"] != split
                ):
                    raise ValueError("Historical identity")
                data[2021][fold][name] = read_jsonl(path)
    check_storage(roots)
    write_json(
        roots.report / "completion_summary.json",
        dict(summarize(data), source_lock_sha256=lock, plan_sha256=digest),
    )


METRICS = ("macro_f1", "accuracy", "auroc", "bce", "ece", "real_fpr", "fake_recall")


def performance(folds, name):
    scores = {}
    for fold, group in folds.items():
        rows = group[name]
        metrics = compute_metrics(
            [dict(class_id=r["label"], domain=fold) for r in rows], [r["calibrated_logit"] for r in rows]
        )
        scores[fold] = {k: metrics[k] for k in METRICS}
    return dict(
        folds=scores,
        equal_domain={k: float(np.mean([m[k] for m in scores.values()])) for k in METRICS},
        subgroups=subgroups([r for group in folds.values() for r in group[name]]),
    )


def ensemble(parts):
    rows = []
    for triplet in zip(*parts, strict=True):
        if len({(r["sample_id"], r["domain"], r["label"], r["fine_grained_label"]) for r in triplet}) != 1:
            raise ValueError("Unpaired seeds")
        p = float(np.mean([r["calibrated_p_fake"] for r in triplet]))
        z = float(np.log(max(p, 1e-15)) - np.log(max(1 - p, 1e-15)))
        rows.append(
            dict(
                triplet[0], prediction=int(p >= 0.5), calibrated_p_fake=p, calibrated_logit=z, doc_gates=None
            )
        )
    return rows


def summarize(data):
    seeds = (2021, 2022, 2023)
    names = (*REPEATS, "V3_full", "V3_debiased", *BASELINES)
    tables = {}
    tests = {}
    for seed in seeds:
        folds = data[seed]
        methods = names if seed == 2021 else REPEATS
        if set(folds) != set(TOPICS) or any(set(g) != set(methods) for g in folds.values()):
            raise ValueError("Incomplete method matrix")
        tables[seed] = {m: performance(folds, m) for m in methods}
        pairs = [(m, "FT_ERM") for m in methods if m != "FT_ERM"] + [("G1", "A0")]
        tests[seed] = {a + "-" + b: paired(folds, a, b) for a, b in pairs}
    combined = {f: {m: ensemble([data[s][f][m] for s in seeds]) for m in REPEATS} for f in TOPICS}
    stability = {}
    for m in REPEATS:
        stability[m] = {}
        for k in METRICS:
            values = [tables[s][m]["equal_domain"][k] for s in seeds]
            stability[m][k] = dict(mean=float(np.mean(values)), sample_sd=float(np.std(values, ddof=1)))
    return dict(
        main_2021=tables[2021],
        per_seed={s: {m: tables[s][m] for m in REPEATS} for s in seeds},
        three_seed=stability,
        calibrated_probability_ensemble={m: performance(combined, m) for m in REPEATS},
        contrasts=tests,
        draws=DRAWS,
        patterns=64,
        adjusted=False,
        interpretation="Exploratory. Fixed-model paired sample bootstrap and exact fold sign flips by seed.",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--after-user-resume", required=True, action="store_true")
    p.parse_args()
    roots = stage_roots()
    with queue_ownership(roots):
        check_storage(roots)
        if not (roots.out / "TRAINING_COMPLETE").is_file() or (roots.report / "target_once.lock").exists():
            raise RuntimeError("Require completed training and unclaimed evaluation")
        path = roots.out / "postprocessing_ledger.json"
        start = time.monotonic()
        with path.open("x") as f:
            json.dump(dict(started_at=now(), cap=7200, status="started"), f)
        timer = threading.Timer(7200, os._exit, (75,))
        timer.daemon = True
        timer.start()
        status = "failed"
        try:
            evaluate(roots)
            status = "completed"
        finally:
            timer.cancel()
            write_json(
                path, dict(read_json(path), ended_at=now(), seconds=time.monotonic() - start, status=status)
            )


if __name__ == "__main__":
    main()
