"""Read-only CPU audit of completed Issue 3 source-only result artifacts.

Only source_train/source_val data, completed manifests, source predictions, logs,
and checkpoint byte hashes are read. This script never imports torch, deserializes
weights, invokes a runner, opens target data/results, or changes a run manifest.
It writes only reports/issue-3/source_result_audit.json (atomically).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score
from threadpoolctl import threadpool_limits

METRIC_ATOL = 1e-12
PROBABILITY_ATOL = 2e-7  # Saved probabilities are FP32; audit probabilities are FP64.
CODE_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = CODE_ROOT / "reports/issue-3"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def json_lines(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def source_metadata(path):
    """Discard text immediately; retain only the three audit fields."""
    metadata = {}
    count = 0
    for row in json_lines(path):
        count += 1
        metadata[row["sample_id"]] = (row["class_id"], row["domain"])
    return metadata, count


def compare(value, expected, prefix=""):
    differences = []
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else key
            if key not in expected:
                differences.append({"field": child, "reason": "missing recorded field"})
            else:
                differences.extend(compare(item, expected[key], child))
    elif isinstance(value, list):
        if not isinstance(expected, list) or len(value) != len(expected):
            differences.append({"field": prefix, "reason": "list length mismatch"})
        else:
            for i, item in enumerate(value):
                differences.extend(compare(item, expected[i], f"{prefix}[{i}]"))
    elif value is None:
        if expected is not None:
            differences.append({"field": prefix, "expected": expected, "recomputed": value})
    elif not math.isclose(float(value), float(expected), rel_tol=0., abs_tol=METRIC_ATOL):
        differences.append({"field": prefix, "expected": expected, "recomputed": value})
    return differences


def recompute_metrics(predictions):
    y = np.asarray([row["label"] for row in predictions], dtype=np.int64)
    x = np.asarray([row["logit"] for row in predictions], dtype=np.float64)
    if len(y) == 0 or not np.isfinite(x).all():
        raise ValueError("Source predictions are empty or contain nonfinite logits")
    pred = (x >= 0).astype(np.int64)
    probability = np.empty_like(x)
    nonnegative = x >= 0
    probability[nonnegative] = 1. / (1. + np.exp(-x[nonnegative]))
    exponent = np.exp(x[~nonnegative])
    probability[~nonnegative] = exponent / (1. + exponent)
    domains = sorted({row["domain"] for row in predictions})
    per_domain = {}
    for domain in domains:
        selected = np.asarray([row["domain"] == domain for row in predictions])
        per_domain[domain] = float(f1_score(y[selected], pred[selected], labels=[0, 1], average="macro", zero_division=0))
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    false_positive = float(pred[y == 0].mean()) if (y == 0).any() else None
    fake_recall = float(pred[y == 1].mean()) if (y == 1).any() else None
    fake_ratio = float(pred.mean())
    metrics = {
        "n": len(y), "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
        "domain_macro_f1": float(np.mean(list(per_domain.values()))),
        "per_domain_macro_f1": per_domain, "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
        "bce": float(np.mean(np.logaddexp(0., x) - y * x)),
        "auroc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None,
        "true_news_false_positive_rate": false_positive, "fake_news_recall": fake_recall,
        "predicted_fake_fraction": fake_ratio, "real_false_positive_rate": false_positive,
        "fake_recall": fake_recall, "predicted_fake_ratio": fake_ratio,
    }
    return metrics, probability


def audit_completed(plan, job, manifest, asset_root, run_root):
    run_id = job["id"]
    report_dir = REPORT_ROOT / run_id
    cfg = manifest["cfg"]
    checks = []

    def check(name, passed, **evidence):
        checks.append({"name": name, "passed": bool(passed), **evidence})

    identity = manifest["identity"]
    check("run_and_config_identity", manifest["run_id"] == run_id == identity["run_id"] and
          cfg == job["cfg"] == identity["configuration"] and identity["execution_code_ref"] == plan["execution_code_ref"],
          execution_code_ref=identity["execution_code_ref"])
    check("declared_source_selection", manifest["checkpoint_selection"] == plan["selection"] ==
          "source_val_domain_macro_f1_then_lower_sample_mean_bce_then_earlier_checkpoint")
    split = asset_root / "data/splits" / cfg["dataset"] / cfg["protocol"] / cfg["target_domain"]
    # Explicit allowlist: no target filename is ever assembled or opened.
    allowed_source_names = ("source_train.ids", "source_train.jsonl", "source_val.ids", "source_val.jsonl", "source_domain_mapping.json", "manifest.json")
    source_hashes = {name: sha(split / name) for name in allowed_source_names}
    expected_hashes = identity["input_identity"]["split"]
    check("source_input_hashes", all(value == expected_hashes[name] for name, value in source_hashes.items()), actual=source_hashes)
    train, train_count = source_metadata(split / "source_train.jsonl")
    validation, validation_count = source_metadata(split / "source_val.jsonl")
    train_ids = set((split / "source_train.ids").read_text(encoding="utf-8-sig").splitlines())
    validation_ids = set((split / "source_val.ids").read_text(encoding="utf-8-sig").splitlines())
    check("source_ids_complete_unique_disjoint", len(train) == train_count and len(validation) == validation_count and
          set(train) == train_ids and set(validation) == validation_ids and not (train_ids & validation_ids),
          source_train_n=train_count, source_val_n=validation_count)
    source_domains = sorted({domain for _, domain in train.values()})
    check("source_domains_exclude_holdout", cfg["target_domain"] not in source_domains and len(source_domains) == cfg["num_domains"] and
          set(domain for _, domain in validation.values()) == set(source_domains), source_domains=source_domains)

    predictions = list(json_lines(report_dir / "predictions_source_val.jsonl"))
    prediction_ids = [row["sample_id"] for row in predictions]
    check("prediction_source_coverage_and_labels", len(prediction_ids) == len(set(prediction_ids)) == validation_count and
          set(prediction_ids) == validation_ids and
          all(validation.get(row["sample_id"]) == (row["label"], row["domain"]) for row in predictions))
    metrics, probabilities = recompute_metrics(predictions)
    probability_delta = max(abs(float(value) - row["p_fake"]) for value, row in zip(probabilities, predictions, strict=True))
    check("fixed_threshold_and_probability", all(row["prediction"] == int(row["logit"] >= 0) for row in predictions) and
          cfg["threshold"] == .5 and probability_delta <= PROBABILITY_ATOL,
          max_fp32_probability_difference=probability_delta, probability_atol=PROBABILITY_ATOL)
    recorded_metrics = read_json(report_dir / "metrics_source_val.json")
    for name, recorded in (("manifest", manifest["source_metrics"]), ("metrics_file", recorded_metrics)):
        differences = compare(metrics, recorded)
        check("recomputed_metrics_match_" + name, not differences, differences=differences)

    curve = list(json_lines(report_dir / "learning_curve.jsonl"))
    if not curve:
        raise ValueError("Completed run has no source validation learning curve")
    # max returns the first item on exact ties, preserving earlier saved evidence.
    selected = max(curve, key=lambda row: (row["domain_macro_f1"], -row["bce"], -row["epoch"]))
    differences = compare(metrics, {key: selected[key] for key in metrics if key in selected})
    selected_row_verified = ((manifest["selected_epoch"], manifest["selected_step"]) ==
                             (selected["epoch"], selected["step"]) and not differences)
    check("source_selected_best", selected_row_verified,
          recomputed_epoch=selected["epoch"], recomputed_step=selected["step"], selected_curve_differences=differences)
    steps_epoch = math.ceil(train_count / cfg["batch_size"])
    final_epoch = manifest["optimizer_steps"] // steps_epoch
    check("epoch_and_early_stopping", manifest["optimizer_steps"] % steps_epoch == 0 and
          all(row["step"] == row["epoch"] * steps_epoch for row in curve) and
          curve[-1]["step"] == manifest["optimizer_steps"] and
          curve[-1]["stale_epochs"] == manifest["early_stopping_stale_epochs"] and
          1 <= final_epoch <= cfg["max_epochs"] and
          (final_epoch == cfg["max_epochs"] or manifest["early_stopping_stale_epochs"] == cfg["patience"]),
          steps_per_epoch=steps_epoch, final_epoch=final_epoch, selected_epoch=manifest["selected_epoch"],
          curve_epochs=[row["epoch"] for row in curve], curve_stale_epochs=[row["stale_epochs"] for row in curve])

    logs = list(json_lines(report_dir / "train_log.jsonl"))
    matched_updates = [(index + 1, row) for index, row in enumerate(logs)
                       if row.get("retry_id") == selected.get("retry_id") and row.get("step") == selected["step"]]
    selected_scale, selected_phase, selected_scale_reason = None, "unknown", None
    if not selected_row_verified:
        selected_scale_reason = "Selected learning-curve row did not pass the source-best identity check."
    elif len(matched_updates) != 1:
        selected_scale_reason = "The selected retry_id + step did not uniquely match a completed optimizer log record."
    else:
        recorded_scale = matched_updates[0][1].get("auxiliary_scale")
        if isinstance(recorded_scale, (int, float)) and math.isfinite(recorded_scale) and 0 <= recorded_scale <= 1:
            selected_scale = recorded_scale
            selected_phase = "warmup_zero" if recorded_scale == 0 else ("full_strength" if recorded_scale == 1 else "ramping")
        else:
            selected_scale_reason = "The unique completed update lacks a finite auxiliary_scale in [0, 1]."
    auxiliary_trace = {
        "scale": selected_scale, "phase": selected_phase, "matching_completed_update_count": len(matched_updates),
        "reason_if_unknown": selected_scale_reason,
        "learning_curve_source": {"path": (report_dir / "learning_curve.jsonl").relative_to(CODE_ROOT).as_posix(),
                                  "record_index_1based": curve.index(selected) + 1,
                                  "retry_id": selected.get("retry_id"), "step": selected["step"], "epoch": selected["epoch"]},
        "train_log_source": {"path": (report_dir / "train_log.jsonl").relative_to(CODE_ROOT).as_posix(),
                             "matching_record_indices_1based": [index for index, _ in matched_updates],
                             "record_semantics": "Appended only after a completed optimizer update in the frozen runner."},
        "interpretation": "Observed s(t) only at the final logged optimizer update producing the selected best. It is neither cumulative exposure nor a constant coefficient throughout that checkpoint's training history. The full_strength phase labels that update only and does not establish prolonged full-weight training; comparison must retain selected epoch/step and schedule phase.",
    }
    check("selected_best_auxiliary_scale_traceable", selected_phase != "unknown", **auxiliary_trace)
    attempts = manifest["attempts"]
    attempt_by_retry = {row["retry_id"]: row for row in attempts}
    curve_ok, previous_retry, best_score, stale = True, None, (-1., float("-inf")), 0
    prior_curve = []
    for row in curve:
        if row["retry_id"] != previous_retry:
            attempt = attempt_by_retry.get(row["retry_id"])
            if attempt is None:
                curve_ok = False
                break
            recovery_step = attempt["recovery_step"]
            recovery_rows = [old for old in prior_curve if old["step"] == recovery_step]
            if recovery_step and not recovery_rows:
                curve_ok = False
                break
            stale = recovery_rows[-1]["stale_epochs"] if recovery_rows else 0
            best_score = max([(old["domain_macro_f1"], -old["bce"]) for old in prior_curve], default=(-1., float("-inf")))
            previous_retry = row["retry_id"]
        score = row["domain_macro_f1"], -row["bce"]
        improved = score > best_score
        if improved:
            best_score, stale = score, 0
        else:
            stale += 1
        curve_ok = curve_ok and row["improved"] == improved and row["stale_epochs"] == stale and row["n"] == validation_count
        prior_curve.append(row)
    check("learning_curve_selection_and_stale_transitions", curve_ok,
          source_val_n_each_epoch=validation_count,
          note="A missing validation-curve row after a crash is reported as an audit gap; it is not invented.")
    log_retries = sorted({row["retry_id"] for row in logs})
    retry_details = []
    retry_ok = (len(attempts) <= 2 and manifest["retry_count"] == len(attempts) - 1 and
                set(log_retries) <= set(attempt_by_retry))
    for retry_id, attempt in sorted(attempt_by_retry.items()):
        rows = [row for row in logs if row["retry_id"] == retry_id]
        steps = [row["step"] for row in rows]
        start = attempt["recovery_step"] + 1
        contiguous = steps == list(range(start, start + len(steps)))
        reported_count = attempt.get("optimizer_steps_this_invocation")
        count_matches = reported_count is None or reported_count == len(rows)
        reported_tokens = attempt.get("tokens_this_invocation")
        tokens_match = reported_tokens is None or reported_tokens == sum(row["tokens"] for row in rows)
        retry_ok = retry_ok and contiguous and count_matches and tokens_match
        retry_details.append({"retry_id": retry_id, "status": attempt["status"], "recovery_step": attempt["recovery_step"],
                              "confirmed_logged_updates": len(rows), "reported_updates": reported_count,
                              "steps_contiguous": contiguous, "reported_tokens": reported_tokens,
                              "token_total_matches": tokens_match, "interrupted_counts_absent": reported_count is None})
    check("steps_and_retry_budget", retry_ok and bool(logs) and logs[-1]["step"] == manifest["optimizer_steps"] and
          len(logs) == manifest["confirmed_optimizer_steps_including_replay"],
          confirmed_updates_including_replay=len(logs), schedule_final_step=manifest["optimizer_steps"], attempts=retry_details)
    train_ids_set = set(train)
    all_source = all(set(row["sample_ids"]) <= train_ids_set for row in logs)
    full_batches = all(len(row["sample_ids"]) == cfg["batch_size"] for row in logs)
    expected_per_domain = cfg["batch_size"] // cfg["num_domains"]
    domain_balance = all_source and all(Counter(train[sample_id][1] for sample_id in row["sample_ids"]) ==
                                       {domain: expected_per_domain for domain in source_domains} for row in logs)
    check("training_source_membership_and_logical_batches", all_source and full_batches and domain_balance,
          batch_sizes=sorted({len(row["sample_ids"]) for row in logs}), per_domain_per_batch=expected_per_domain)
    token_sum = sum(row["tokens"] for row in logs)
    check("logged_token_total", token_sum == manifest["confirmed_tokens_including_replay"], tokens_including_replay=token_sum)
    expected_ramp = lambda step: min(1., max(0., (step - steps_epoch) / (2 * steps_epoch)))
    check("auxiliary_warmup_ramp", all(math.isclose(row["auxiliary_scale"], expected_ramp(row["step"]), abs_tol=1e-12, rel_tol=0.) for row in logs),
          first_epoch_zero=True, following_ramp_epochs=2)

    best = manifest["best"]
    best_path = Path(best["path"]).resolve()
    expected_best = (run_root / run_id / "best.pt").resolve()
    if best_path != expected_best:
        raise ValueError("Best checkpoint path differs from isolated run root")
    best_exists = best_path.is_file()
    best_sha = sha(best_path) if best_exists else None
    check("best_actual_retention_and_hash", best_exists and best["status"] == "retained_local" and best_sha == best["sha256"],
          path=str(best_path), sha256=best_sha, bytes=best_path.stat().st_size if best_exists else None,
          declared_backed_up=best.get("backed_up"), weights_deserialized=False)
    last = manifest["last"]
    last_path = Path(last["path"]).resolve()
    if last_path != (run_root / run_id / "last.pt").resolve():
        raise ValueError("Last checkpoint path differs from isolated run root")
    check("last_cleanup_matches_policy", last["status"] == "not_retained" and not last_path.exists() and
          last.get("reason") == "completed_best_reload_verified", path=str(last_path), exists=last_path.exists(), declared=last)
    check("recorded_reload_check", manifest["reload_max_abs_delta"] <= 1e-5,
          recorded_max_abs_delta=manifest["reload_max_abs_delta"], independently_reloaded_by_this_audit=False)
    return {
        "run_id": run_id, "variant_id": cfg["variant_id"], "training_status": manifest["status"],
        "audit_status": "passed" if all(item["passed"] for item in checks) else "inconsistent",
        "passed": all(item["passed"] for item in checks), "checks": checks, "recomputed_source_metrics": metrics,
        "selected_checkpoint_auxiliary_scale": selected_scale,
        "selected_checkpoint_auxiliary_phase": selected_phase,
        "selected_checkpoint_auxiliary_trace": auxiliary_trace,
        "evidence_sha256": {name: sha(report_dir / name) for name in
                            ("run_manifest.json", "predictions_source_val.jsonl", "metrics_source_val.json", "learning_curve.jsonl", "train_log.jsonl")},
        "source_split_path": str(split), "execution_code_ref": identity["execution_code_ref"],
        "limitations": ["Byte hashing does not deserialize or independently forward the best checkpoint.",
                        "Recorded reload delta belongs to the original runner; this audit does not repeat GPU inference.",
                        "Source IDs and results are audited; artifact consistency alone cannot prove absence of every possible external data access."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", action="append", help="Audit only these completed IDs; all eight statuses remain listed.")
    args = parser.parse_args()
    threadpool_limits(2)
    plan = read_json(REPORT_ROOT / "run_plan.json")
    asset_root, run_root = Path(plan["roots"]["asset"]), Path(plan["roots"]["run"])
    requested = set(args.run_id or [])
    known = {job["id"] for job in plan["jobs"]}
    if requested - known:
        parser.error("Requested run is outside the fixed Issue 3 matrix")
    results = []
    for job in plan["jobs"]:
        path = REPORT_ROOT / job["id"] / "run_manifest.json"
        manifest = read_json(path)
        if manifest["status"] != "completed" or (requested and job["id"] not in requested):
            results.append({"run_id": job["id"], "variant_id": job["cfg"]["variant_id"],
                            "training_status": manifest["status"],
                            "audit_status": "not_completed" if manifest["status"] != "completed" else "not_selected", "passed": None})
            continue
        try:
            results.append(audit_completed(plan, job, manifest, asset_root, run_root))
        except Exception as error:
            results.append({"run_id": job["id"], "training_status": manifest["status"], "audit_status": "audit_error",
                            "passed": False, "error_type": type(error).__name__, "error": str(error)})
    audited = [row for row in results if row["passed"] is not None]
    passed = all(row["passed"] for row in audited) if audited else None
    result = {
        "attempt_id": "issue-3", "recorded_at": now(), "audit_kind": "read_only_cpu_saved_source_results",
        "audited_completed_count": len(audited), "not_completed_count": sum(row["audit_status"] == "not_completed" for row in results),
        "not_selected_completed_count": sum(row["audit_status"] == "not_selected" for row in results),
        "all_eight_completed_and_audited": len(audited) == 8, "audited_checks_passed": passed,
        "scope": {"target_data_or_results_read": False, "weights_deserialized": False, "cuda_called": False,
                  "runtime_or_manifests_modified": False, "torch_imported": "torch" in sys.modules,
                  "output_is_the_only_write": "reports/issue-3/source_result_audit.json"},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__, "cpu_thread_limit": 2},
        "metric_atol": METRIC_ATOL, "probability_atol": PROBABILITY_ATOL,
        "script_path": str(Path(__file__).resolve()), "script_sha256": sha(__file__),
        "command": [sys.executable, *sys.argv], "plan_sha256": sha(REPORT_ROOT / "run_plan.json"), "runs": results,
    }
    output = REPORT_ROOT / "source_result_audit.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({"report": str(output), "audited": len(audited), "passed": passed,
                      "not_completed": result["not_completed_count"], "not_selected": result["not_selected_completed_count"]}))
    return 1 if passed is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
