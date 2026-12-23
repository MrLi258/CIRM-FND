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
from issue10.resources import queue_ownership
from .runner import check_storage
from .calibration import calibrate
from issue10.data import compute_metrics
from issue10.stage2b_runner import verify_code
from issue10.status_io import read_json, read_jsonl, write_json, write_jsonl, sha, now
from . import stage_roots
from .model import build_model
from .plan import FOLDS, TOPICS, AUDIT, matrix
from .runner import evaluate_split

DRAWS = 20000


def subgroups(rows):
    result = {}
    for field in ("fine_grained_label", "platform"):
        groups = {}
        keys = range(6) if field == "fine_grained_label" else sorted(set(r[field] for r in rows), key=str)
        for k in keys:
            subset = [r for r in rows if r[field] == k]
            if not subset:
                groups[str(k)] = dict(n=0)
                continue
            y = np.array([r["label"] for r in subset])
            pred = np.array([r["prediction"] for r in subset])
            g = [r["doc_gates"] for r in subset if r["doc_gates"] is not None]
            groups[str(k)] = dict(
                n=len(y),
                accuracy=float(np.mean(y == pred)),
                recall={
                    str(c): float(np.mean(pred[y == c] == c)) if (y == c).any() else None for c in (0, 1)
                },
                gate_mean=np.mean(g, axis=0).tolist() if g else None,
                gate_quantiles=np.quantile(g, [0.1, 0.5, 0.9], axis=0).tolist() if g else None,
            )
        result[field] = groups
    return result


def scores(cm):
    tn, fp, fn, tp = cm.reshape(-1, 4).T
    errors = fp + fn
    f1 = tp / np.maximum(2 * tp + errors, 1) + tn / np.maximum(2 * tn + errors, 1)
    return np.stack([f1, (tp + tn) / (tn + tp + errors)], axis=1)


def paired(rows, left, right):
    folds = list(rows)
    rng = np.random.default_rng(2021)
    delta = []
    boot = np.zeros((DRAWS, 2))
    for fold in folds:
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
        boot += diffs[1:] / len(folds)
    delta = np.array(delta)
    signs = np.array(list(product((-1, 1), repeat=len(folds))))
    flipped = signs @ delta / len(folds)
    result = {}
    for i, metric in enumerate(("macro_f1", "accuracy")):
        point = float(delta[:, i].mean())
        dist = boot[:, i]
        result[metric] = dict(
            delta_pp=100 * point,
            fold_delta_pp=dict(zip(folds, (100 * delta[:, i]).tolist())),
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
        and (
            job["cfg"]["cell"] == "FT_ERM" or manifest["emb_delta"] == manifest["base_encoder_max_delta"] == 0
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
    if len(entries) != 51 or any(not 0 < e["T_src"] < np.inf for e in entries.values()):
        raise ValueError("Require all 51 source locks")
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
    enc, tok, _, cap = load_base_encoder(roots.asset / job["encoder_lock"]["path"], local_files_only=True)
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
        and ledger["charged_seconds"] == marker["gpu_spent_seconds"] <= 129600
        and plan["postprocessing_seconds"] == 7200
        and len(plan["jobs"]) == 51
    ):
        raise RuntimeError("Training or budget verification failed")
    verify_code(roots, plan)
    if matrix(roots) != (plan["jobs"], plan["controls"]):
        raise RuntimeError("Matrix drift")
    entries = {j["id"]: source_entry(roots, j, plan, digest) for j in plan["jobs"]}
    lock = claim(roots.report, digest, entries)
    data = {"weibo21": {f: {} for f in FOLDS}, "finefake": {f: {} for f in TOPICS}}
    for job in plan["jobs"]:
        check_storage(roots)
        cfg = job["cfg"]
        fold = cfg["target_domain"]
        row = data[cfg["dataset"]][fold]
        preds, split = target(roots, job, entries[job["id"]], lock)
        row[cfg["cell"]] = preds
        if cfg["use_loso_tau"]:
            row[cfg["cell"] + "_zero"] = [dict(r, prediction=r["raw_prediction"]) for r in preds]
        if cfg["dataset"] == "weibo21" and "G1" not in row:
            for name, ref in plan["controls"][fold].items():
                prior = roots.code / ref["directory"] / ref["id"]
                m = read_json(prior / "metrics_target_test.json")
                p = prior / "predictions_target_test.jsonl"
                if not (
                    m["target_split"] == split
                    and m["run_id"] == ref["id"]
                    and m["best_sha256"] == ref["best_sha256"]
                    and m["predictions_sha256"] == sha(p)
                ):
                    raise ValueError("Control identity")
                row[name] = read_jsonl(p)
    for dataset, rows in data.items():
        names = list(next(iter(rows.values())))
        pairs = [("V3_full", b) for b in names if b != "V3_full" and not b.endswith("_zero")]
        pairs.extend((b[:-5], b) for b in names if b.endswith("_zero"))
        means = {}
        for name in names:
            fold_scores = [
                scores(np.bincount([2 * r["label"] + r["prediction"] for r in row[name]], minlength=4))[0]
                for row in rows.values()
            ]
            means[name] = dict(zip(("macro_f1", "accuracy"), np.mean(fold_scores, axis=0).tolist()))
        groups = (
            {name: subgroups([r for row in rows.values() for r in row[name]]) for name in names}
            if dataset == "finefake"
            else {}
        )
        write_json(
            roots.report / (dataset + "_summary.json"),
            dict(
                equal_domain=means,
                subgroups=groups,
                contrasts={a + "-" + b: paired(rows, a, b) for a, b in pairs},
                draws=DRAWS,
                seed=2021,
                patterns=2 ** len(rows),
                source_lock_sha256=lock,
                adjusted=False,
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
