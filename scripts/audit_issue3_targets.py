"""Independently audit saved Issue #3 target predictions after terminal gating.

CPU arithmetic only: no torch/model imports, checkpoint deserialization, forward
passes, fitting, selection, or runner calls. Original target JSONL is opened only
after a terminal driver, inactive ledger and fixed target lock are verified;
only sample_id/class_id/domain are retained, never news text. The sole audit
output is reports/issue-3/target_result_audit.json. --self-test uses synthetic
in-memory rows only and neither reads experiment data nor writes the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import unittest
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

import audit_issue3_completed_sources as source_audit
from audit_issue3_diagnostics import Checks, Evidence, budget_stop_evidence, parsed_time, terminal_gate

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/issue-3"
EXPECTED = {f"issue-3_{dataset}_{target}_{cell}_s2021_r01"
            for dataset, target in (("weibo21", "disasters"), ("en3", "covid")) for cell in "ABCD"}


def require_gate(checks):
    if checks.errors:
        raise RuntimeError("Target audit refused before prediction/data reads; no output written: "
                           + ", ".join(row["code"] for row in checks.errors))


def prediction_errors(rows, metadata, split_ids, target_domain):
    """Validate metadata only; diagnostics contain counts/codes, never article text."""
    errors = []
    ids = [row.get("sample_id") for row in rows]
    original_ids = [row["sample_id"] for row in metadata]
    if not ids or not all(isinstance(value, str) for value in ids):
        return ["empty_predictions_or_invalid_sample_id"]
    if len(set(ids)) != len(ids):
        errors.append("duplicate_prediction_id")
    if len(set(original_ids)) != len(original_ids) or len(set(split_ids)) != len(split_ids):
        errors.append("duplicate_target_split_id")
    if any(type(row["class_id"]) is not int or row["class_id"] not in (0, 1) for row in metadata):
        errors.append("invalid_target_label_schema")
    if len(ids) != len(metadata) or set(ids) != set(original_ids) or set(ids) != set(split_ids):
        errors.append("target_id_or_count_mismatch")
    if ids != original_ids:
        errors.append("prediction_order_differs_from_target_jsonl")
    lookup = {row["sample_id"]: (row["class_id"], row["domain"]) for row in metadata}
    if any(lookup.get(row["sample_id"]) != (row.get("label"), row.get("domain")) for row in rows):
        errors.append("target_label_or_domain_mismatch")
    if any(row.get("domain") != target_domain for row in rows) or any(row["domain"] != target_domain for row in metadata):
        errors.append("non_holdout_domain")
    for row in rows:
        if (type(row.get("label")) is not int or row["label"] not in (0, 1)
                or type(row.get("prediction")) is not int or row["prediction"] not in (0, 1)
                or type(row.get("body_tokens")) is not int or row["body_tokens"] < 0
                or not all(type(row.get(k)) in (int, float) and math.isfinite(row[k]) for k in ("logit", "p_fake"))
                or not 0 <= row["p_fake"] <= 1):
            errors.append("invalid_prediction_numeric_schema")
            break
    return errors


def metric_differences(recomputed, recorded):
    if not isinstance(recorded, dict):
        return [{"reason": "recorded metrics are missing or not an object"}]
    try:
        return source_audit.compare(recomputed, recorded)
    except (TypeError, ValueError):
        return [{"reason": "recorded metric structure contains invalid values"}]


def preflight(evidence, checks):
    # No predictions, original target rows or target IDs are read in this gate.
    plan = evidence.json(REPORT / "run_plan.json") or {}
    ledger = evidence.json(REPORT / "resource_ledger.json")
    console = evidence.json(REPORT / "console_status.json")
    workflow = evidence.json(REPORT / "console_workflow_result.json")
    stop = evidence.json(REPORT / "attempt_stop.json", required=False) or {}
    refusals = terminal_gate(plan, ledger, console, workflow, stop)
    checks.require(not refusals, "terminal_gate_refused", refusals)
    require_gate(checks)
    checks.require(plan.get("attempt_id") == "issue-3" and plan.get("task_revision") == 1
                   and plan.get("status") == "locked", "plan_not_locked_issue3_revision1")
    jobs = plan.get("jobs", [])
    checks.require(len(jobs) == 8 and {job.get("id") for job in jobs} == EXPECTED, "fixed_eight_run_matrix_changed")
    roots = plan.get("roots", {})
    run_root, asset_root = Path(roots.get("run", "")).resolve(), Path(roots.get("asset", "")).resolve()
    checks.require(Path(roots.get("code", "")).resolve() == ROOT and run_root.is_relative_to(ROOT)
                   and run_root != ROOT and not run_root.is_relative_to(asset_root), "isolated_roots_invalid")
    for name, value in (("console", console), ("workflow", workflow)):
        checks.require(value.get("execution_code_ref") == plan.get("execution_code_ref"), "driver_execution_code_ref", name)
    lock = evidence.json(REPORT / "target_evaluation_lock.json") or {}
    checks.require(lock.get("plan_sha256") == evidence.digest(REPORT / "run_plan.json")
                   and lock.get("probe_protocol_sha256") == evidence.digest(REPORT / "probe_protocol.json"), "target_lock_input_hash")
    checks.require(lock.get("attempt_id") == "issue-3" and lock.get("execution_code_ref") == plan.get("execution_code_ref")
                   and lock.get("threshold") == .5 and lock.get("selection") == "source_only", "target_lock_identity")
    locked_rows, missing_rows = lock.get("completed", []), lock.get("missing", [])
    locked = {row.get("run_id"): row for row in locked_rows}
    missing = {row.get("run_id"): row for row in missing_rows}
    checks.require(len(locked) == len(locked_rows) and len(missing) == len(missing_rows)
                   and not set(locked) & set(missing) and set(locked) | set(missing) == EXPECTED, "target_lock_partition_invalid")
    manifests = {job["id"]: evidence.json(REPORT / job["id"] / "run_manifest.json") or {} for job in jobs}
    checks.require(set(locked) == {rid for rid, value in manifests.items() if value.get("status") == "completed"}, "target_lock_not_exact_completed_set")
    for rid, row in missing.items():
        checks.require(row.get("status") == manifests.get(rid, {}).get("status"), "locked_missing_status_mismatch", rid)
    if missing:
        checks.require(bool(lock.get("partial_reason")) and (budget_stop_evidence(ledger, stop)
                       or all(row.get("status") == "failed_exhausted" for row in missing.values())), "partial_lock_without_budget_or_failure_evidence")
    for path, digest in plan.get("source", {}).items():
        checks.require(evidence.digest(ROOT / path) == digest, "frozen_execution_source_changed", path)
    require_gate(checks)
    evidence.allowed.extend((run_root, asset_root))
    return plan, lock, locked, manifests, workflow, run_root, asset_root


def audit_run(evidence, checks, plan, lock, locked, job, manifest, workflow, run_root, asset_root):
    rid, cfg = job["id"], job["cfg"]
    rd = REPORT / rid
    first_error = len(checks.errors)
    row = {"run_id": rid, "variant_id": cfg["variant_id"], "formal_status": manifest.get("status"),
           "target_lock_member": True, "status": "unverified", "recomputed_target_metrics": None}
    result = evidence.json(rd / "target_result.json", required=False)
    if result is None:
        checks.require(False, "locked_target_result_missing", rid)
        row["status"] = "missing_or_incomplete"
        return row
    marker = evidence.json(rd / "target_evaluation_started.json") or {}
    identity, best = manifest.get("identity", {}), manifest.get("best", {})
    checks.require(identity.get("run_id") == rid and identity.get("variant_id") == cfg["variant_id"]
                   and identity.get("configuration") == cfg and identity.get("execution_code_ref") == plan["execution_code_ref"]
                   and identity.get("input_identity") == plan["inputs"][cfg["dataset"]]
                   and identity.get("source") == plan.get("source"), "formal_identity_mismatch", rid)
    checks.require(best.get("sha256") == locked[rid].get("best_sha256")
                   and result.get("best_sha256") == best.get("sha256"), "locked_best_hash_mismatch", rid)
    best_path = run_root / rid / "best.pt"
    checks.require(Path(best.get("path", "")).resolve() == best_path.resolve(), "best_path_mismatch", rid)
    checks.require(evidence.digest(best_path) == best.get("sha256"), "retained_best_bytes_mismatch", rid)
    checks.require(evidence.digest(rd / "diagnostics_complete.json") == locked[rid].get("diagnostics_sha256"), "locked_diagnostics_hash_mismatch", rid)
    checks.require(marker.get("lock_sha256") == evidence.digest(REPORT / "target_evaluation_lock.json"), "target_marker_lock_hash", rid)
    checks.require(all(result.get(k) == v for k, v in {"run_id": rid, "variant_id": cfg["variant_id"],
                   "dataset": cfg["dataset"], "target_domain": cfg["target_domain"], "threshold": .5}.items()), "target_result_identity", rid)
    times = [parsed_time(value) for value in (lock.get("locked_at"), marker.get("started_at"), result.get("completed_at"), workflow.get("completed_at"))]
    checks.require(all(times) and times == sorted(times), "target_result_timestamp_order", rid)
    workflow_row = next(value for value in workflow["runs"] if value["run_id"] == rid)
    checks.require(workflow_row.get("has_target_result") is True, "workflow_target_presence_mismatch", rid)
    if len(checks.errors) != first_error:
        row["status"] = "identity_failed_no_prediction_read"
        return row

    split = asset_root / "data/splits" / cfg["dataset"] / cfg["protocol"] / cfg["target_domain"]
    input_identity = plan["inputs"][cfg["dataset"]]
    checks.require(input_identity.get("split_path") == split.relative_to(asset_root).as_posix(), "target_split_path_mismatch", rid)
    for name in ("target_test.jsonl", "target_test.ids", "manifest.json"):
        checks.require(evidence.digest(split / name) == input_identity["split"].get(name), "target_split_hash_mismatch", {"run_id": rid, "file": name})
    split_manifest = input_identity.get("manifest", {})
    checks.require(split_manifest.get("protocol") == cfg["protocol"] and split_manifest.get("split_seed") == 2021
                   and split_manifest.get("target") == cfg["target_domain"], "target_split_protocol_mismatch", rid)
    if len(checks.errors) != first_error:
        row["status"] = "split_identity_failed_no_prediction_read"
        return row
    # This is result verification only, after the entire immutable lock gate.
    # Discard original news fields immediately; never serialize article content.
    metadata = [{key: value[key] for key in ("sample_id", "class_id", "domain")}
                for value in source_audit.json_lines(split / "target_test.jsonl")]
    split_ids = (split / "target_test.ids").read_text(encoding="utf-8-sig").splitlines()
    prediction_path = rd / "predictions_target_test.jsonl"
    if evidence.digest(prediction_path) is None:
        row["status"] = "missing_or_incomplete"
        return row
    predictions = list(source_audit.json_lines(prediction_path))
    errors = prediction_errors(predictions, metadata, split_ids, cfg["target_domain"])
    for code in errors:
        checks.require(False, code, rid)
    row.update(target_split_path=str(split), prediction_count=len(predictions), target_jsonl_count=len(metadata),
               target_ids_count=len(split_ids), unique_prediction_ids=len({value.get("sample_id") for value in predictions}),
               metadata_fields_retained=["sample_id", "class_id", "domain"],
               checkpoint_sha256=best["sha256"], execution_code_ref=identity["execution_code_ref"])
    if errors:
        row["status"] = "prediction_metadata_failed"
        return row
    metrics, probabilities = source_audit.recompute_metrics(predictions)
    probability_delta = max(abs(float(value) - saved["p_fake"]) for value, saved in zip(probabilities, predictions, strict=True))
    checks.require(probability_delta <= source_audit.PROBABILITY_ATOL
                   and all(saved["prediction"] == int(saved["logit"] >= 0) for saved in predictions), "fixed_threshold_or_probability_mismatch", rid)
    differences = metric_differences(metrics, result.get("target_metrics"))
    checks.require(not differences, "target_result_metric_mismatch", {"run_id": rid, "differences": differences})
    # Frozen runner stores metrics inside target_result, not a separate metrics file.
    optional_path = rd / "metrics_target_test.json"
    optional = evidence.json(optional_path, required=False)
    if optional is not None:
        differences = metric_differences(metrics, optional)
        checks.require(not differences, "optional_target_metrics_file_mismatch", {"run_id": rid, "differences": differences})
    checks.require(result.get("coverage", {}).get("n") == len(predictions), "target_coverage_count_mismatch", rid)
    row.update(status="passed" if len(checks.errors) == first_error else "failed", recomputed_target_metrics=metrics,
               maximum_probability_absolute_difference=probability_delta, optional_metrics_file_present=optional is not None,
               metric_authority="target_result.json:target_metrics", threshold=.5)
    return row


def audit():
    checks = Checks()
    evidence = Evidence(checks, [ROOT])
    plan, lock, locked, manifests, workflow, run_root, asset_root = preflight(evidence, checks)
    rows = []
    for job in plan["jobs"]:
        rid = job["id"]
        if rid not in locked:
            outside = [name for name in ("target_result.json", "predictions_target_test.jsonl", "target_evaluation_started.json")
                       if (REPORT / rid / name).exists()]
            checks.require(not outside, "target_evidence_outside_locked_set", {"run_id": rid, "files": outside})
            rows.append({"run_id": rid, "formal_status": manifests[rid].get("status"), "target_lock_member": False,
                         "status": "outside_partial_locked_set", "recomputed_target_metrics": None})
            continue
        try:
            rows.append(audit_run(evidence, checks, plan, lock, locked, job, manifests[rid], workflow, run_root, asset_root))
        except (KeyError, ValueError, TypeError, OSError) as error:
            checks.require(False, "run_evidence_unreadable", {"run_id": rid, "error_type": type(error).__name__})
            rows.append({"run_id": rid, "status": "unreadable_evidence", "target_lock_member": True, "recomputed_target_metrics": None})
    scripts = [Path(__file__).resolve(), ROOT / "scripts/audit_issue3_completed_sources.py", ROOT / "scripts/audit_issue3_diagnostics.py"]
    for path in scripts:
        evidence.digest(path)
    return {"audit_status": "passed" if not checks.errors else "failed", "observed_at": source_audit.now(),
            "execution_code_ref": plan["execution_code_ref"], "threshold": .5, "fixed_formal_runs": 8,
            "locked_target_runs": len(locked), "passed_target_runs": sum(row["status"] == "passed" for row in rows),
            "partial_reason": lock.get("partial_reason"), "runs": rows, "errors": checks.errors,
            "incomplete_or_unverified": [row["run_id"] for row in rows if row["status"] != "passed"],
            "source_sha256": {str(path): source_audit.sha(path) for path in scripts}, "input_files": evidence.files,
            "environment": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
            "scope": {"terminal_gate_passed": True, "original_target_fields_retained": ["sample_id", "class_id", "domain"],
                      "article_content_output": False, "weights_deserialized": False, "model_forward": False,
                      "fitting_or_selection": False, "torch_or_cuda_called": False, "saved_runtime_evidence_modified": False},
            "limitations": ["Recomputed from existing saved predictions; no new target forward pass or checkpoint selection.",
                            "Checkpoint byte hashes establish retention; checkpoint payloads are never loaded.",
                            "target_result has no execution_code_ref field: code identity is linked through its best SHA, target lock, formal manifest and frozen plan source hashes.",
                            "Frozen runner has no separate target metrics file; target_result.target_metrics is authoritative. Missing optional metrics_target_test.json is normal.",
                            "This audit verifies scores and identities; once-only evaluation ledger history is covered by audit_issue3_diagnostics.py.",
                            "Missing/uncompleted results and undefined single-class AUROC/recall remain null, never zero-filled."]}


class SyntheticTests(unittest.TestCase):
    @staticmethod
    def fixture():
        labels, logits = [0, 0, 1, 1], [-2., 1., -1., 2.]
        rows = [{"sample_id": str(i), "domain": "heldout", "label": y, "logit": x,
                 "p_fake": 1 / (1 + math.exp(-x)), "prediction": int(x >= 0), "body_tokens": 3}
                for i, (y, x) in enumerate(zip(labels, logits))]
        metadata = [{"sample_id": r["sample_id"], "class_id": r["label"], "domain": r["domain"]} for r in rows]
        return rows, metadata, [r["sample_id"] for r in rows]

    def test_metrics(self):
        rows, metadata, ids = self.fixture()
        self.assertEqual(prediction_errors(rows, metadata, ids, "heldout"), [])
        metrics, _ = source_audit.recompute_metrics(rows)
        for key in ("accuracy", "macro_f1", "real_false_positive_rate", "fake_recall", "predicted_fake_ratio"):
            self.assertEqual(metrics[key], .5)
        self.assertEqual(metrics["auroc"], .75)
        self.assertAlmostEqual(metrics["bce"], (math.log1p(math.exp(-2)) + math.log1p(math.exp(1))) / 2)
        self.assertEqual(metric_differences(metrics, dict(metrics)), [])
        self.assertTrue(metric_differences(metrics, {**metrics, "accuracy": .6}))

    def test_duplicate_and_label_boundary(self):
        rows, metadata, ids = self.fixture()
        rows[1]["sample_id"] = rows[0]["sample_id"]
        self.assertIn("duplicate_prediction_id", prediction_errors(rows, metadata, ids, "heldout"))
        rows, metadata, ids = self.fixture()
        rows[0]["label"] = 1
        self.assertIn("target_label_or_domain_mismatch", prediction_errors(rows, metadata, ids, "heldout"))

    def test_nonfinite_and_single_class(self):
        rows, metadata, ids = self.fixture()
        rows[0]["logit"] = float("nan")
        self.assertIn("invalid_prediction_numeric_schema", prediction_errors(rows, metadata, ids, "heldout"))
        rows, _, _ = self.fixture()
        metrics, _ = source_audit.recompute_metrics(rows[:2])
        self.assertIsNone(metrics["auroc"])
        self.assertIsNone(metrics["fake_recall"])

    def test_half_threshold_and_no_torch_import(self):
        rows, _, _ = self.fixture()
        rows[0].update(logit=0., p_fake=.5, prediction=1)
        metrics, probabilities = source_audit.recompute_metrics(rows)
        self.assertEqual(probabilities[0], .5)
        self.assertEqual(metrics["real_false_positive_rate"], 1.)
        self.assertNotIn("torch", sys.modules)

    def test_live_gate_stops_before_target_read(self):
        class MemoryEvidence:
            def json(self, path, required=True):
                if path.name == "run_plan.json":
                    return {"jobs": [{"id": str(i)} for i in range(8)]}
                if path.name == "resource_ledger.json":
                    return {"active": {"pid": 123}}
                if path.name == "console_status.json":
                    return {"status": "running", "stage": "train"}
                if path.name in ("console_workflow_result.json", "attempt_stop.json"):
                    return None
                raise AssertionError("Gate opened a later file")
        with self.assertRaises(RuntimeError):
            preflight(MemoryEvidence(), Checks())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Synthetic CPU checks only; no experiment reads or report writes")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.self_test:
            result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SyntheticTests))
            raise SystemExit(0 if result.wasSuccessful() else 1)
        result = audit()
    destination = REPORT / "target_result_audit.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    print(json.dumps({"audit_status": result["audit_status"], "passed_target_runs": result["passed_target_runs"],
                      "locked_target_runs": result["locked_target_runs"], "errors": len(result["errors"]), "output": str(destination)}))
    return 0 if result["audit_status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
