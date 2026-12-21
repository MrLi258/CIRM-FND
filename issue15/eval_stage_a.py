"""Manual one-shot Stage A evaluation. Never imported by the training driver."""

import argparse
from itertools import product
import json
import os
import threading
import time

import numpy as np
import torch

from issue10.data import build_tokenized_split
from issue10.model import load_base_encoder
from issue10.resources import queue_ownership, check_storage
from issue10.stage2c_calibration import fit_source_temperature, audit_temperature
from issue10.stage2b_runner import verify_code
from issue10.status_io import read_json, read_jsonl, write_json, write_jsonl, sha, now
from . import stage_roots
from .model import build_model
from .plan import FOLDS, G1_DIR, VARIANTS, matrix
from .runner import evaluate_stage2b_split

CONTRASTS = [("A1", "A0"), ("A3", "A1"), ("G1", "A2"), ("G1", "A3"), ("G1", "A0")]
DRAWS = 20000


def scores(cm):
    tn, fp, fn, tp = cm.reshape(-1, 4).T
    errors = fp + fn
    f1 = tp / np.maximum(2 * tp + errors, 1) + tn / np.maximum(2 * tn + errors, 1)
    return np.stack([f1, (tp + tn) / (tn + tp + errors)], axis=1)


def paired(rows, left, right):
    rng = np.random.default_rng(2021)
    delta = []
    boot = np.zeros((DRAWS, 2))
    for fold in FOLDS:
        a, b = rows[fold][left], rows[fold][right]

        def keys(data):
            return [(r["sample_id"], r["domain"], r["label"]) for r in data]

        if not a or keys(a) != keys(b) or len(set(keys(a))) != len(a) or any(r["domain"] != fold for r in a):
            raise ValueError("Unpaired samples")
        # Exact sample bootstrap via sufficient joint (label,pred_a,pred_b) counts.
        code = [4 * x["label"] + 2 * x["prediction"] + y["prediction"] for x, y in zip(a, b, strict=True)]
        n = np.bincount(code, minlength=8)
        draws = rng.multinomial(len(a), n / len(a), size=DRAWS)
        joint = np.vstack([n, draws]).reshape(-1, 2, 2, 2)
        diffs = scores(joint.sum(axis=3)) - scores(joint.sum(axis=2))
        delta.append(diffs[0])
        boot += diffs[1:] / len(FOLDS)
    delta = np.array(delta)
    signs = np.array(list(product((-1, 1), repeat=len(FOLDS))))
    flipped = signs @ delta / len(FOLDS)
    result = {}
    for i, metric in enumerate(("macro_f1", "accuracy")):
        point = float(delta[:, i].mean())
        dist = boot[:, i]
        result[metric] = dict(
            delta_pp=100 * point,
            fold_delta_pp=dict(zip(FOLDS, (100 * delta[:, i]).tolist())),
            bootstrap_ci95_pp=(100 * np.quantile(dist, [0.025, 0.975])).tolist(),
            bootstrap_p_two_sided=float(min(1, 2 * min(np.mean(dist <= 0), np.mean(dist >= 0)))),
            exact_p_two_sided=float(np.mean(np.abs(flipped[:, i]) >= abs(point) - 1e-14)),
        )
    return result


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
        and manifest["emb_delta"]
        == manifest["base_encoder_max_delta"]
        == manifest["reload_max_abs_logit_diff"]
        == 0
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
    temp = fit_source_temperature([r["logit"] for r in rows], [r["label"] for r in rows])
    return dict(
        T_src=temp,
        best_sha256=manifest["best_sha256"],
        epochs=state["epochs"],
        source_predictions_sha256=sha(pred),
        manifest_sha256=sha(rd / "run_manifest.json"),
    )


def claim(report, digest, entries):
    source = report / "source_lock.json"
    once = report / "target_once.lock"
    if len(entries) != 36 or any(not 0 < e["T_src"] < np.inf for e in entries.values()):
        raise ValueError("Require all 36 source locks")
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
    rd = roots.report / run
    path = roots.out / run / "best.pt"
    if sha(path) != entry["best_sha256"]:
        raise ValueError("Checkpoint drift")
    enc, tok, _, cap = load_base_encoder(roots.asset / job["encoder_lock"]["path"], local_files_only=True)
    device = torch.device("cuda:0")
    model = build_model(enc, tok, cfg, device)
    model.load_trainable_state_dict(
        torch.load(path, map_location="cpu", weights_only=False)["trainable_state"]
    )
    args = (roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"])
    va = build_tokenized_split(*args, "source_val", tok, capacity=cap, allow_target=False)
    _, source, _ = evaluate_stage2b_split(model, va, device)
    if va.split_info != job["source_splits"][1] or source != read_jsonl(rd / "predictions_source_val.jsonl"):
        raise ValueError("Best reload mismatch")
    te = build_tokenized_split(*args, "target_test", tok, capacity=cap, allow_target=True)
    if te.split_info["manifest_sha256"] != job["source_splits"][0]["manifest_sha256"]:
        raise ValueError("Target split drift")
    metrics, preds, _ = evaluate_stage2b_split(model, te, device)
    audit = audit_temperature([r["logit"] for r in preds], [r["label"] for r in preds], entry["T_src"])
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
        and ledger["charged_seconds"] == marker["gpu_spent_seconds"] <= 75600
        and plan["postprocessing_seconds"] == 3600
        and len(plan["jobs"]) == 36
    ):
        raise RuntimeError("Training or budget verification failed")
    verify_code(roots, plan)
    if matrix(roots) != (plan["jobs"], plan["g1"]):
        raise RuntimeError("Matrix drift")
    entries = {j["id"]: source_entry(roots, j, plan, digest) for j in plan["jobs"]}
    lock = claim(roots.report, digest, entries)
    rows = {f: {} for f in FOLDS}
    for job in plan["jobs"]:
        cfg = job["cfg"]
        fold = cfg["target_domain"]
        preds, split = target(roots, job, entries[job["id"]], lock)
        rows[fold][cfg["cell"]] = preds
        ref = plan["g1"][fold]
        prior = roots.code / G1_DIR / ref["id"]
        m = read_json(prior / "metrics_target_test.json")
        p = prior / "predictions_target_test.jsonl"
        if not (
            m["target_split"] == split
            and m["run_id"] == ref["id"]
            and m["best_sha256"] == ref["best_sha256"]
            and m["predictions_sha256"] == sha(p)
        ):
            raise ValueError("G1 prediction identity mismatch")
        rows[fold]["G1"] = read_jsonl(p)
    contrasts = {f"{a}-{b}": paired(rows, a, b) for a, b in CONTRASTS}
    means = {}
    for cell in [*VARIANTS, "G1"]:
        folds = []
        for fold in FOLDS:
            n = np.bincount([2 * r["label"] + r["prediction"] for r in rows[fold][cell]], minlength=4)
            folds.append(scores(n)[0])
        means[cell] = dict(zip(("macro_f1", "accuracy"), np.mean(folds, axis=0).tolist()))
    write_json(
        roots.report / "attribution.json",
        dict(
            equal_domain=means,
            contrasts=contrasts,
            seed=2021,
            draws=DRAWS,
            patterns=512,
            source_lock_sha256=lock,
            scope="exploratory, paired within fold, unadjusted",
        ),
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
            json.dump(dict(started_at=now(), cap=3600, status="started"), f)
        timer = threading.Timer(3600, os._exit, (75,))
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
