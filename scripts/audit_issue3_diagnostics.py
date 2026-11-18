"""Audit saved Issue #3 diagnostic/target evidence after the finite driver stops.

Standard-library only. No model imports, tensor loads, fitting, GPU queries,
original news/split-body reads, or target evaluation. Only this derived audit
JSON is written. --self-test exercises small in-memory/synthetic fixtures and
does not inspect the real experiment or create a final audit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import tempfile
import unittest
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/issue-3"
VARIANTS = ("cirm_mask_uncond_v1", "cirm_dual_uncond_v1", "cirm_mask_cond_v1", "cirm_dual_cond_v1")
REPS = ("c", "u", "hc_summary", "e_0", "e_1", "e_2", "e_3", "e_4", "e_concat", "z", "g",
        "expert_logit_0", "expert_logit_1", "expert_logit_2", "expert_logit_3", "expert_logit_4", "final_logit")
CONDITIONS = ("all", "y=0", "y=1")
MLP_REPS = ("c", "e_concat", "z")
MLP_VARIANTS = {VARIANTS[0], VARIANTS[3]}
INTERVENTIONS = {"actual", "equal_weight", "top_1", "oracle_min_bce_uses_true_y",
                 *(f"single_{i}" for i in range(5)), *(f"remove_{i}" for i in range(5))}


def canonical_sha(value):
    # Match frozen diagnostics.json_digest exactly (not compact JSON separators).
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def slot_key(value):
    return tuple(value.get(k) for k in ("kind", "representation", "condition"))


def expected_slots(variant):
    result = set(itertools.product(("linear",), REPS, CONDITIONS))
    if variant in MLP_VARIANTS:
        result.update(itertools.product(("mlp",), MLP_REPS, CONDITIONS))
    return result


def classify_fit(record):
    """Categories are mutually exclusive; warning/cap flags are overlapping."""
    if record.get("status") == "claimed":
        return "interrupted_claim", {}
    if record.get("status") != "complete" or not isinstance(record.get("result"), dict):
        return "invalid_fit_state", {}
    result = record["result"]
    if result.get("status") == "ok":
        iterations = result.get("iterations", [])
        iterations = iterations if isinstance(iterations, list) else []
        warning_list = result.get("warnings", [])
        cap = any(finite(n) and n >= 200 for n in iterations)
        return "ok", {"with_warning": bool(warning_list),
                      "warning_message_count": len(warning_list) if isinstance(warning_list, list) else 0,
                      "linear_iteration_cap_reached": record.get("contract", {}).get("kind") == "linear" and cap}
    if result.get("status") == "unavailable":
        return ("missing_groups_no_fit" if "missing" in result else "fit_pipeline_failed"), {}
    return "invalid_fit_state", {}


class Checks:
    def __init__(self):
        self.errors = []
        self.notes = []

    def require(self, condition, code, context=None):
        if not condition:
            self.errors.append({"code": code, "context": context})
        return bool(condition)


class Evidence:
    """Read and hash explicit evidence paths; deny paths outside this attempt."""
    def __init__(self, checks, allowed):
        self.checks = checks
        self.allowed = [Path(p).resolve() for p in allowed]
        self.files = {}

    def path(self, path):
        path = Path(path).resolve()
        if not self.checks.require(any(path.is_relative_to(root) for root in self.allowed), "path_outside_attempt", str(path)):
            return None
        return path

    def digest(self, path, required=True):
        path = self.path(path)
        if path is None:
            return None
        if not path.is_file():
            if required:
                self.checks.require(False, "missing_file", str(path))
            return None
        result = file_sha(path)
        self.files[str(path)] = {"sha256": result, "bytes": path.stat().st_size, "read_mode": "sha256_only"}
        return result

    def json(self, path, required=True):
        path = self.path(path)
        if path is None:
            return None
        if not path.is_file():
            if required:
                self.checks.require(False, "missing_json", str(path))
            return None
        raw = path.read_bytes()
        self.files[str(path)] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "read_mode": "json_metadata"}
        try:
            return json.loads(raw.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            self.checks.require(False, "invalid_json", {"path": str(path), "error": str(error)})
            return None

    def csv(self, path, required=True):
        path = self.path(path)
        if path is None or not path.is_file():
            if required:
                self.checks.require(False, "missing_csv", str(path))
            return []
        raw = path.read_bytes()
        self.files[str(path)] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "read_mode": "csv_metadata"}
        return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def parsed_time(value):
    if not isinstance(value, str):
        return None
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result if result.tzinfo is not None else None
    except ValueError:
        return None


def ordered_times(checks, earlier, later, label):
    start, end = parsed_time(earlier), parsed_time(later)
    checks.require(start is not None and end is not None and start <= end, "timestamp_order", {"label": label, "earlier": earlier, "later": later})


def budget_stop_evidence(ledger, stop=None):
    """Match the frozen lock_target_set's three explicit budget-evidence cases."""
    ledger, stop = ledger or {}, stop or {}
    used, reserved = ledger.get("gpu_seconds_used", 0), stop.get("conservative_seconds_used", 0)
    return ((finite(used) and used >= 48 * 3600) or bool(ledger.get("storage_error"))
            or (stop.get("reason_code") == "finalization_time_reserve" and finite(reserved) and reserved >= 46 * 3600))


def terminal_gate(plan, ledger, console, workflow, stop=None):
    """Refuse final audit during live/unfinished driver work; no bypass switch."""
    reasons = []
    if not isinstance(workflow, dict) or not parsed_time(workflow.get("completed_at")):
        reasons.append("console_workflow_result has no valid completed_at")
    if not isinstance(console, dict) or console.get("status") not in {"gpu_workflow_completed", "partial"} or console.get("stage") != "ready_for_analysis_and_archive":
        reasons.append("console_status is not a terminal analysis/archive state")
    if not isinstance(ledger, dict) or ledger.get("active") is not None:
        reasons.append("resource ledger missing or has active session")
    if isinstance(workflow, dict):
        expected = {job["id"] for job in (plan or {}).get("jobs", [])}
        rows = workflow.get("runs", [])
        if len(rows) != 8 or {r.get("run_id") for r in rows} != expected:
            reasons.append("workflow run list does not cover the fixed eight runs")
        historical = {r.get("status") for r in rows} - {"completed", "failed_exhausted", "budget_stopped", "not_run"}
        if historical:
            # A watchdog can terminate before the worker rewrites its manifest.
            # Only a completed partial driver + inactive ledger + the exact
            # frozen budget evidence admits those stale historical labels.
            allowed_budget_history = (not reasons and console.get("status") == "partial"
                                      and historical <= {"running", "failed"} and budget_stop_evidence(ledger, stop))
            if not allowed_budget_history:
                reasons.append("workflow has nonterminal formal run status without terminal budget-partial evidence")
    return reasons


def check_identity(checks, identity, expected, location):
    checks.require(isinstance(identity, dict) and all(identity.get(k) == v for k, v in expected.items()),
                   "identity_mismatch", location)


def validate_fit_tune_cap(checks, result, domains, location):
    """Inspect counts whenever supplied, including legitimate missing-group rows."""
    counts = result.get("counts")
    if counts is None:
        return
    if not checks.require(isinstance(counts, dict), "invalid_probe_counts", location):
        return
    parts = [counts.get(name) for name in ("probe_fit", "probe_tune")]
    valid = all(isinstance(part, dict) and set(part) == {str(d) for d in domains}
                and all(isinstance(cell, dict) and set(cell) == {"0", "1"}
                        and all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in cell.values())
                        for cell in part.values()) for part in parts)
    if not checks.require(valid, "invalid_fit_tune_cell_counts", location):
        return
    for d in domains:
        for y in ("0", "1"):
            total = parts[0][str(d)][y] + parts[1][str(d)][y]
            checks.require(total <= 128, "probe_domain_class_selection_cap", {"location": location, "domain": d, "class": y, "fit_plus_tune": total})


def replay_mlp_stop(history):
    """Exact strict-improvement rule of frozen _mlp_fit; no epsilon threshold."""
    best, stale = float("inf"), 0
    for epoch, value in enumerate(history, 1):
        if value < best:
            best, stale = value, 0
        else:
            stale += 1
        if stale >= 10:
            return epoch
    return 100


def validate_probe_result(checks, result, key, domains, location):
    validate_fit_tune_cap(checks, result, domains, location)
    if result.get("status") == "unavailable":
        checks.require(result.get("balanced_accuracy") is None, "unavailable_has_fabricated_score", location)
        return
    if result.get("status") != "ok":
        return
    accuracy, recalls = result.get("balanced_accuracy"), result.get("domain_recall", {})
    valid = (finite(accuracy) and 0 <= accuracy <= 1 and isinstance(recalls, dict)
             and set(recalls) == {str(d) for d in domains}
             and all(finite(v) and 0 <= v <= 1 for v in recalls.values()))
    checks.require(valid, "invalid_probe_metrics", location)
    if valid:
        checks.require(math.isclose(accuracy, sum(recalls.values()) / len(domains), abs_tol=1e-12), "balanced_accuracy_not_mean_recall", location)
    checks.require(result.get("effective_domains") == len(domains), "wrong_effective_domain_count", location)
    chance = result.get("chance_reference")
    checks.require(finite(chance) and math.isclose(chance, 1 / len(domains), abs_tol=1e-12), "wrong_chance_reference", location)
    for split, count_name in (("probe_fit", "n_fit"), ("probe_tune", "n_tune"), ("source_val", "n_val")):
        counts = result.get("counts", {}).get(split, {})
        valid_counts = set(counts) == {str(d) for d in domains} and all(
            isinstance(values, dict) and set(values) == {"0", "1"}
            and all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in values.values())
            for values in counts.values())
        checks.require(valid_counts, "invalid_domain_class_counts", {"location": location, "split": split})
        if valid_counts:
            checks.require(sum(sum(v.values()) for v in counts.values()) == result.get(count_name), "count_total_mismatch", {"location": location, "split": split})
            if key[2] != "all":
                excluded = "1" if key[2] == "y=0" else "0"
                checks.require(all(v[excluded] == 0 for v in counts.values()), "conditional_count_contains_other_class", location)
    if key[0] == "linear":
        iterations = result.get("iterations", [])
        checks.require(bool(iterations) and all(isinstance(n, int) and 0 <= n <= 200 for n in iterations), "linear_iteration_bound", location)
        checks.require(isinstance(result.get("warnings", []), list), "invalid_warning_list", location)
    else:
        epochs, best, history = result.get("epochs"), result.get("best_epoch"), result.get("tune_ce_history", [])
        valid_history = (isinstance(epochs, int) and 1 <= epochs <= 100 and isinstance(best, int)
                         and 1 <= best <= epochs and len(history) == epochs and all(finite(x) for x in history))
        checks.require(valid_history, "mlp_epoch_or_history_bound", location)
        if valid_history:
            checks.require(best == min(range(len(history)), key=history.__getitem__) + 1, "mlp_best_not_earliest_tune_minimum", location)
            best_value = result.get("best_tune_ce")
            checks.require(finite(best_value) and math.isclose(best_value, min(history), abs_tol=1e-10), "mlp_best_tune_mismatch", location)
            expected_stop = replay_mlp_stop(history)
            checks.require(epochs == expected_stop, "mlp_not_stopped_at_first_patience_or_epoch_cap",
                           {"location": location, "recorded_epochs": epochs, "expected_stop_epoch": expected_stop})


def audit_probe_slots(evidence, checks, rd, expected, eligible, identity, domains, protocol_sha, cache_identity=None):
    by_slot = defaultdict(list)
    extras, unreadable = [], []
    for path in sorted((rd / "diagnostics/probe_fit_records").glob("*.json")):
        record = evidence.json(path)
        if not isinstance(record, dict) or not isinstance(record.get("contract"), dict):
            unreadable.append(str(path))
            continue
        contract = record["contract"]
        key = slot_key(contract)
        checks.require(path.stem == canonical_sha(contract), "fit_filename_contract_hash_mismatch", str(path))
        checks.require(contract.get("protocol_sha256") == protocol_sha, "fit_protocol_hash_mismatch", str(path))
        checks.require(contract.get("expected_domains") == domains, "fit_domain_mapping_mismatch", str(path))
        check_identity(checks, contract.get("cache_identity", {}).get("best"), identity, str(path))
        if cache_identity is not None:
            checks.require(contract.get("cache_identity") == cache_identity, "fit_cache_identity_mismatch", str(path))
        if key not in expected:
            extras.append({"path": str(path), "slot": key})
        by_slot[key].append((path, record))
    checks.require(not extras, "extra_probe_slots", extras)
    checks.require(not unreadable, "unreadable_fit_records", unreadable)
    slots, counts, overlap = [], Counter(), Counter()
    for key in sorted(expected):
        records = by_slot.get(key, [])
        if not eligible:
            category = "not_eligible_no_completed_best"
            checks.require(not records, "probe_for_incomplete_formal_run", {"run": rd.name, "slot": key})
        elif not records:
            category = "missing_fit_record"
        elif len(records) > 1:
            category = "duplicate_or_conflicting_records"
            checks.require(False, "duplicate_probe_slot", {"run": rd.name, "slot": key, "paths": [str(p) for p, _ in records]})
        else:
            path, record = records[0]
            category, flags = classify_fit(record)
            for name, value in flags.items():
                overlap[key[0] + ":" + name] += int(value)
            if isinstance(record.get("result"), dict):
                checks.require(slot_key(record["result"]) == key, "fit_result_slot_mismatch", str(path))
                validate_probe_result(checks, record["result"], key, domains, str(path))
            checks.require(category != "invalid_fit_state", "invalid_fit_state", str(path))
        counts[key[0] + ":" + category] += 1
        slots.append({"kind": key[0], "representation": key[1], "condition": key[2], "classification": category,
                      "state_paths": [str(p) for p, _ in records]})
    aggregate = evidence.json(rd / "diagnostics/probe_results.json", required=eligible)
    rows = (aggregate or {}).get("results", [])
    row_keys = [slot_key(row) for row in rows]
    if eligible:
        checks.require(len(rows) == len(expected) and set(row_keys) == expected, "aggregate_slot_coverage", rd.name)
        checks.require(len(row_keys) == len(set(row_keys)), "aggregate_duplicate_slots", rd.name)
        check_identity(checks, (aggregate or {}).get("identity"), identity, str(rd / "diagnostics/probe_results.json"))
        checks.require((aggregate or {}).get("protocol_sha256") == protocol_sha, "aggregate_semantic_protocol_hash", rd.name)
    for row in rows:
        checks.require(row.get("run_id") == rd.name and row.get("variant_id") == identity["variant_id"], "aggregate_row_run_identity", rd.name)
        key = slot_key(row)
        records = by_slot.get(key, [])
        if len(records) == 1:
            record = records[0][1]
            if record.get("status") == "complete":
                expected_result = record.get("result", {})
                checks.require(all(row.get(k) == v for k, v in expected_result.items()), "aggregate_fit_detail_mismatch", {"run": rd.name, "slot": key})
            elif record.get("status") == "claimed":
                checks.require(row.get("status") == "unavailable" and "claimed/interrupted" in row.get("reason", ""), "interrupted_slot_not_marked_unavailable", {"run": rd.name, "slot": key})
                checks.require(row.get("balanced_accuracy") is None, "interrupted_slot_has_fabricated_score", {"run": rd.name, "slot": key})
        else:
            checks.require(False, "aggregate_without_unique_fit_state", {"run": rd.name, "slot": key})
    return {"planned_slots": len(expected), "eligible_slots": len(expected) if eligible else 0,
            "slot_classification_counts": dict(counts), "overlapping_flags": dict(overlap),
            "slots": slots, "extra_slots": extras, "unreadable_fit_records": unreadable,
            "aggregate_rows": len(rows)}, aggregate


def audit_experts(evidence, checks, rd, eligible):
    rows = evidence.csv(rd / "diagnostics/expert_diagnostics.csv", required=eligible)
    pairs = evidence.csv(rd / "diagnostics/expert_pairs.csv", required=eligible)
    route = evidence.json(rd / "diagnostics/routing_diagnostics.json", required=eligible)
    undefined = Counter()
    if eligible:
        checks.require(len(rows) == 14 and {r.get("intervention") for r in rows} == INTERVENTIONS, "expert_intervention_coverage", rd.name)
        keys = [(r.get("expert_i"), r.get("expert_j")) for r in pairs]
        expected_pairs = {(str(i), str(j)) for i in range(5) for j in range(i + 1, 5)}
        checks.require(len(pairs) == 10 and set(keys) == expected_pairs, "expert_pair_coverage", rd.name)
    for row in rows:
        checks.require(row.get("run_id") == rd.name, "expert_row_run_identity", rd.name)
        if row.get("status") == "unavailable":
            checks.require(row.get("intervention", "").startswith("remove_") and row.get("reason") == "zero residual gate mass", "unexpected_expert_unavailability", {"run": rd.name, "row": row})
            undefined["remove_intervention_zero_residual_gate_mass"] += 1
        else:
            checks.require(row.get("status") == "ok", "invalid_expert_status", {"run": rd.name, "intervention": row.get("intervention")})
            for field in ("logit_correlation", "error_jaccard"):
                if row.get(field) in (None, "", "null", "None"):
                    undefined["intervention_" + field] += 1
        if row.get("intervention") == "oracle_min_bce_uses_true_y":
            checks.require(str(row.get("uses_true_y_to_route")).lower() == "true", "oracle_label_use_not_disclosed", rd.name)
    for row in pairs:
        checks.require(row.get("run_id") == rd.name, "expert_pair_run_identity", rd.name)
        for field in ("logit_correlation", "error_jaccard"):
            if row.get(field) in (None, "", "null", "None"):
                undefined["pair_" + field] += 1
    if route:
        for field in ("mean_gate", "top1_fraction"):
            values = route.get(field, [])
            checks.require(len(values) == 5 and all(finite(v) and 0 <= v <= 1 for v in values)
                           and math.isclose(sum(values), 1, abs_tol=1e-5), "invalid_route_summary", {"run": rd.name, "field": field})
        entropy = route.get("mean_entropy")
        checks.require(finite(entropy) and -1e-6 <= entropy <= math.log(5) + 1e-6, "invalid_route_entropy", rd.name)
    return {"intervention_rows": len(rows), "pair_rows": len(pairs), "mathematically_undefined_fields_or_interventions": dict(undefined),
            "undefined_note": "constant-vector correlations and zero-error-union Jaccards are undefined; zero remaining gate mass makes a removal unavailable; tensors are not re-evaluated here"}


def target_session_intervals(checks, sessions, marker, result, run_id):
    """Separate the evaluation interval from later cached-result return sessions."""
    begin = parsed_time((marker or {}).get("started_at"))
    finish = parsed_time((result or {}).get("completed_at"))
    observations = []
    for session in sessions:
        start, end = parsed_time(session.get("started_at")), parsed_time(session.get("ended_at"))
        if start is None or end is None or begin is None or finish is None:
            classification = "unverifiable_interval"
        elif start <= begin <= finish <= end:
            classification = "contains_saved_evaluation_interval"
        elif finish <= start:
            classification = "after_existing_result_consistent_with_cached_return"
        elif end < begin:
            classification = "before_saved_evaluation_started"
            if session.get("status") == "completed":
                classification = "completed_before_saved_marker_history_unverifiable"
                checks.require(False, "earlier_completed_target_session_history_unverifiable", run_id)
        else:
            classification = "unexplained_overlap"
        observations.append({"classification": classification, "session_status": session.get("status"),
                             "started_at": session.get("started_at"), "ended_at": session.get("ended_at"),
                             "seconds": session.get("seconds")})
    if marker and result:
        checks.require(sum(o["classification"] == "contains_saved_evaluation_interval" for o in observations) == 1,
                       "target_evaluation_not_covered_by_one_ledger_interval", run_id)
        checks.require(not any(o["classification"] in {"unexplained_overlap", "unverifiable_interval"} for o in observations),
                       "target_session_interval_ambiguity", run_id)
    return observations


def audit():
    checks = Checks()
    evidence = Evidence(checks, [ROOT])
    plan = evidence.json(REPORT / "run_plan.json")
    ledger = evidence.json(REPORT / "resource_ledger.json")
    console = evidence.json(REPORT / "console_status.json")
    workflow = evidence.json(REPORT / "console_workflow_result.json")
    stop_record = evidence.json(REPORT / "attempt_stop.json", required=False) or {}
    refusals = terminal_gate(plan, ledger, console, workflow, stop_record)
    if refusals or checks.errors:
        raise RuntimeError("Final audit refused; no output written: " + "; ".join(refusals + [str(x) for x in checks.errors]))
    run_root = Path(plan["roots"]["run"]).resolve()
    asset_root = Path(plan["roots"]["asset"]).resolve()
    if Path(plan["roots"]["code"]).resolve() != ROOT or run_root == asset_root or run_root.is_relative_to(asset_root):
        raise RuntimeError("Final audit refused: isolated roots do not match this worktree")
    evidence.allowed.append(run_root)
    protocol_path = REPORT / "probe_protocol.json"
    protocol = evidence.json(protocol_path)
    if protocol is None:
        raise RuntimeError("Final audit refused: missing/invalid predeclared protocol")
    protocol_file_sha = evidence.files[str(protocol_path.resolve())]["sha256"]
    protocol_semantic_sha = canonical_sha(protocol)
    checks.require(tuple(protocol.get("representations", [])) == REPS and tuple(protocol.get("conditions", [])) == CONDITIONS,
                   "predeclared_probe_matrix_changed")
    checks.require(set(protocol.get("mlp", {}).get("variants", [])) == MLP_VARIANTS and tuple(protocol.get("mlp", {}).get("representations", [])) == MLP_REPS,
                   "predeclared_mlp_matrix_changed")
    checks.require(protocol.get("linear", {}).get("max_iter") == 200 and protocol.get("mlp", {}).get("max_epochs") == 100 and protocol.get("mlp", {}).get("patience") == 10,
                   "probe_fit_caps_changed")
    checks.require(plan.get("attempt_id") == "issue-3" and plan.get("task_revision") == 1 and plan.get("status") == "locked", "plan_not_fixed_issue3")
    expected_ids = {f"issue-3_{dataset}_{target}_{cell}_s2021_r01" for dataset, target in (("weibo21", "disasters"), ("en3", "covid")) for cell in "ABCD"}
    checks.require(len(plan["jobs"]) == 8 and {j["id"] for j in plan["jobs"]} == expected_ids, "run_matrix_changed")
    for path, expected_sha in plan.get("source", {}).items():
        checks.require(evidence.digest(ROOT / path) == expected_sha, "frozen_source_hash_changed", path)
    for value, name in ((workflow, "workflow"), (console, "console")):
        checks.require(value.get("execution_code_ref") == plan.get("execution_code_ref"), "driver_execution_code_ref", name)
    checks.require(console.get("script_sha256") == workflow.get("script_sha256"), "driver_script_identity_changed")
    if console.get("script_path"):
        checks.require(evidence.digest(Path(console["script_path"])) == console.get("script_sha256"), "retained_driver_script_hash_mismatch")
    ordered_times(checks, workflow.get("completed_at"), console.get("recorded_at"), "workflow completion before terminal console status")
    lock_path = REPORT / "target_evaluation_lock.json"
    target_lock = evidence.json(lock_path)
    if target_lock is None:
        target_lock = {}
    lock_sha = evidence.files.get(str(lock_path.resolve()), {}).get("sha256")
    checks.require(target_lock.get("plan_sha256") == evidence.digest(REPORT / "run_plan.json"), "target_lock_plan_hash")
    checks.require(target_lock.get("probe_protocol_sha256") == protocol_file_sha, "target_lock_protocol_file_hash")
    checks.require(target_lock.get("execution_code_ref") == plan.get("execution_code_ref") and target_lock.get("threshold") == .5
                   and target_lock.get("selection") == "source_only", "target_lock_identity_or_selection")
    locked_rows = target_lock.get("completed", [])
    locked = {r.get("run_id"): r for r in locked_rows}
    checks.require(len(locked_rows) == len(locked), "duplicate_locked_target_run")
    runs, slot_counts, overlapping, sample_id_pairing, fit_id_pairing = [], Counter(), Counter(), defaultdict(list), defaultdict(list)
    total_experts = total_pairs = 0
    manifests = {}
    workflow_by_id = {r["run_id"]: r for r in workflow["runs"]}
    for job in plan["jobs"]:
        rid, cfg = job["id"], job["cfg"]
        rd = REPORT / rid
        manifest = evidence.json(rd / "run_manifest.json") or {}
        manifests[rid] = manifest
        eligible = manifest.get("status") == "completed"
        workflow_run = workflow_by_id[rid]
        checks.require(workflow_run.get("status") == manifest.get("status"), "workflow_manifest_status_mismatch", rid)
        checks.require(workflow_run.get("retry_count") == manifest.get("retry_count") and len(manifest.get("attempts", [])) <= 2
                       and manifest.get("retry_count", 0) <= 1, "formal_retry_accounting_mismatch", rid)
        cell = rid.split("_")[-3]
        checks.require(cfg.get("variant_id") == VARIANTS["ABCD".index(cell)] and cfg.get("cell") == cell
                       and cfg.get("seed") == cfg.get("split_seed") == 2021 and cfg.get("batch_size") == 32,
                       "cell_variant_seed_batch_mismatch", rid)
        checks.require(manifest.get("run_id") == rid and manifest.get("variant_id") == cfg["variant_id"], "manifest_run_identity", rid)
        checks.require(manifest.get("cfg") == cfg, "manifest_configuration_mismatch", rid)
        if eligible:
            check_identity(checks, manifest.get("identity"), {"run_id": rid, "variant_id": cfg["variant_id"], "execution_code_ref": plan["execution_code_ref"]}, str(rd / "run_manifest.json"))
        best = manifest.get("best", {})
        checks.require((workflow_run.get("best") or {}).get("sha256") == best.get("sha256"), "workflow_best_identity_mismatch", rid)
        observed_best_sha = None
        if best.get("path"):
            best_path = Path(best["path"]).resolve()
            if checks.require(best_path.is_relative_to(run_root), "best_path_outside_run_root", str(best_path)):
                observed_best_sha = evidence.digest(best_path)
                checks.require(observed_best_sha == best.get("sha256"), "best_file_hash_mismatch", rid)
        if eligible:
            checks.require(bool(observed_best_sha), "completed_run_without_retained_best", rid)
        identity = {"run_id": rid, "variant_id": cfg["variant_id"], "checkpoint_role": "best",
                    "checkpoint_sha256": best.get("sha256"), "execution_code_ref": plan["execution_code_ref"]}
        domains = list(range(cfg["num_domains"]))
        diagnostic_lock = evidence.json(rd / "diagnostics/diagnostics_lock.json", required=eligible)
        done_path = rd / "diagnostics_complete.json"
        done = evidence.json(done_path, required=eligible)
        if eligible:
            check_identity(checks, (done or {}).get("identity"), identity, str(done_path))
            checks.require((diagnostic_lock or {}).get("protocol_sha256") == protocol_file_sha, "diagnostic_lock_protocol_file_hash", rid)
            checks.require((diagnostic_lock or {}).get("expected_domains") == domains, "diagnostic_lock_expected_domains", rid)
            check_identity(checks, (diagnostic_lock or {}).get("cache_identity", {}).get("best"), identity, str(rd / "diagnostics/diagnostics_lock.json"))
            cache_root = run_root / rid / "diagnostics"
            selection = evidence.json(cache_root / "probe_selection.json") or {}
            sample_id_pairing[(cfg["dataset"], "selection")].append((rid, selection.get("selection_sha256")))
            checks.require(selection.get("selection_sha256") == canonical_sha({"ids": selection.get("selected_ids"), "roles": selection.get("roles")}), "probe_selection_digest", rid)
            for split, cache_key in (("source_train", "train_sha256"), ("source_val", "val_sha256")):
                cache_path = cache_root / "cache" / f"{split}.npz"
                metadata = evidence.json(cache_path.with_suffix(".json")) or {}
                actual_cache_sha = evidence.digest(cache_path)
                checks.require(actual_cache_sha == metadata.get("sha256") == (diagnostic_lock or {}).get("cache_identity", {}).get(cache_key), "cache_hash_mismatch", {"run": rid, "split": split})
                contract = metadata.get("contract", {})
                checks.require(contract.get("split") == split and sorted(contract.get("domain_mapping", {}).values()) == domains, "cache_split_or_mapping", {"run": rid, "split": split})
                check_identity(checks, contract.get("identity"), identity, str(cache_path.with_suffix(".json")))
                sample_id_pairing[(cfg["dataset"], split)].append((rid, contract.get("sample_ids_sha256")))
            ordered_times(checks, manifest.get("completed_at"), (done or {}).get("recorded_at"), rid + " formal before diagnostics")
            ordered_times(checks, (done or {}).get("recorded_at"), target_lock.get("locked_at"), rid + " diagnostics before target lock")
        probe_audit, aggregate = audit_probe_slots(evidence, checks, rd, expected_slots(cfg["variant_id"]), eligible,
                                                 identity, domains, protocol_semantic_sha,
                                                 cache_identity=(diagnostic_lock or {}).get("cache_identity"))
        slot_counts.update(probe_audit["slot_classification_counts"])
        overlapping.update(probe_audit["overlapping_flags"])
        aggregate_rows = (aggregate or {}).get("results", [])
        if eligible:
            checks.require((done or {}).get("probe_rows") == len(aggregate_rows), "complete_summary_probe_rows", rid)
            checks.require((done or {}).get("probe_ok") == sum(r.get("status") == "ok" for r in aggregate_rows), "complete_summary_probe_ok", rid)
            checks.require((done or {}).get("probe_unavailable") == sum(r.get("status") != "ok" for r in aggregate_rows), "complete_summary_probe_unavailable", rid)
            checks.require((aggregate or {}).get("cache_identity") == (diagnostic_lock or {}).get("cache_identity"), "aggregate_cache_identity_mismatch", rid)
        for row in aggregate_rows:
            if row.get("status") == "ok":
                fit_id_pairing[(cfg["dataset"], row.get("condition"))].append((rid, row.get("standardization_fit_ids_sha256")))
        expert_audit = audit_experts(evidence, checks, rd, eligible)
        total_experts += expert_audit["intervention_rows"]
        total_pairs += expert_audit["pair_rows"]
        marker = evidence.json(rd / "target_evaluation_started.json", required=rid in locked)
        result = evidence.json(rd / "target_result.json", required=rid in locked)
        checks.require(bool(workflow_run.get("has_target_result")) == (result is not None), "workflow_target_presence_mismatch", rid)
        checks.require(bool(workflow_run.get("diagnostics_completed")) == (done is not None), "workflow_diagnostics_presence_mismatch", rid)
        target_sessions = [s for s in ledger.get("sessions", []) if s.get("stage") == "evaluate-target" and s.get("run_id") == rid]
        target_intervals = target_session_intervals(checks, target_sessions, marker, result, rid)
        if rid in locked:
            checks.require(eligible, "target_run_without_completed_source_best", rid)
            checks.require(locked[rid].get("best_sha256") == best.get("sha256") == observed_best_sha, "locked_best_hash_mismatch", rid)
            checks.require(locked[rid].get("diagnostics_sha256") == evidence.digest(done_path), "locked_diagnostics_summary_hash_mismatch", rid)
            checks.require((marker or {}).get("lock_sha256") == lock_sha, "target_start_lock_hash", rid)
            checks.require((result or {}).get("run_id") == rid and (result or {}).get("variant_id") == cfg["variant_id"]
                           and (result or {}).get("best_sha256") == best.get("sha256") and (result or {}).get("threshold") == .5, "target_result_identity", rid)
            evidence.digest(rd / "predictions_target_test.jsonl")  # Prediction metadata hash only; no row/body reads.
            ordered_times(checks, target_lock.get("locked_at"), (marker or {}).get("started_at"), rid + " lock before target start")
            ordered_times(checks, (marker or {}).get("started_at"), (result or {}).get("completed_at"), rid + " target start before result")
            ordered_times(checks, (result or {}).get("completed_at"), workflow.get("completed_at"), rid + " target result before workflow completion")
        else:
            checks.require(marker is None and result is None, "target_evidence_outside_locked_set", rid)
        metric_source = evidence.json(rd / "diagnostics/source_metrics.json", required=eligible)
        if eligible:
            check_identity(checks, (metric_source or {}).get("identity"), identity, str(rd / "diagnostics/source_metrics.json"))
        deltas = {}
        for key in ("macro_f1", "domain_macro_f1", "auroc", "accuracy", "bce"):
            a = (manifest.get("source_metrics") or {}).get(key)
            b = (metric_source or {}).get("metrics", {}).get(key)
            if finite(a) and finite(b):
                deltas[key] = b - a
        runs.append({"run_id": rid, "variant_id": cfg["variant_id"], "formal_status": manifest.get("status"),
                     "formal_status_interpretation": "budget_ended_historical_incomplete" if manifest.get("status") in {"running", "failed"} and budget_stop_evidence(ledger, stop_record) else "recorded_formal_status",
                     "best_sha256_rehashed": observed_best_sha, "eligible_for_diagnostics": eligible,
                     "probe_audit": probe_audit, "expert_audit": expert_audit,
                     "target_lock_member": rid in locked, "target_marker_exists": marker is not None, "target_result_exists": result is not None,
                     "target_session_intervals": target_intervals,
                     "source_metric_delta_diagnostic_minus_selected_evaluation": deltas,
                     "delta_scope": "saved metrics only; fixed best but validation and extraction grouping may differ; no prediction/model recomputation"})
    completed_ids = {rid for rid, m in manifests.items() if m.get("status") == "completed"}
    checks.require(set(locked) == completed_ids, "target_lock_not_exact_completed_source_set")
    missing_rows = target_lock.get("missing", [])
    checks.require({r.get("run_id") for r in missing_rows} == expected_ids - completed_ids, "target_lock_missing_set_mismatch")
    for row in missing_rows:
        checks.require(row.get("status") == manifests.get(row.get("run_id"), {}).get("status"), "target_lock_missing_status_mismatch", row.get("run_id"))
    if len(completed_ids) != 8:
        checks.require(bool(target_lock.get("partial_reason")), "partial_target_lock_without_reason")
        justified = (budget_stop_evidence(ledger, stop_record)
                     or all(manifests[rid].get("status") == "failed_exhausted" for rid in expected_ids - completed_ids))
        checks.require(justified, "partial_target_set_without_budget_or_exhausted_failure_evidence")
    for key, values in sample_id_pairing.items():
        checks.require(all(value for _, value in values) and len({value for _, value in values}) == 1, "source_sample_pairing_mismatch", {"group": key, "values": values})
    for key, values in fit_id_pairing.items():
        checks.require(all(value for _, value in values) and len({value for _, value in values}) == 1, "probe_fit_id_pairing_mismatch", {"group": key, "values": values})
    checks.require(sum(slot_counts.values()) == 444, "planned_slot_accounting_not_444")
    checks.require(total_experts == len(completed_ids) * 14 and total_pairs == len(completed_ids) * 10,
                   "expert_total_coverage", {"interventions": total_experts, "pairs": total_pairs, "completed_best": len(completed_ids)})
    return {"audit_status": "passed" if not checks.errors else "issues_found", "attempt_id": "issue-3", "task_revision": 1,
            "observed_at": datetime.now(timezone(timedelta(hours=8))).isoformat(), "execution_code_ref": plan["execution_code_ref"],
            "script_path": str(Path(__file__).resolve()), "script_sha256": file_sha(__file__),
            "terminal_gate_passed": True, "formal_completed": len(completed_ids),
            "planned_probe_slots": {"linear": 408, "mlp": 36, "total": 444},
            "eligible_probe_slots": sum(r["probe_audit"]["eligible_slots"] for r in runs),
            "slot_classification_counts": dict(slot_counts), "overlapping_flags_not_additional_slots": dict(overlapping),
            "full_matrix_expert_rows_expected": 112, "full_matrix_expert_pair_rows_expected": 80,
            "observed_expert_rows": total_experts, "observed_expert_pair_rows": total_pairs,
            "runs": runs, "errors": checks.errors, "read_evidence": evidence.files,
            "limitations": ["Audit consistency is not proof of mechanism or independent reproduction.",
                            "No checkpoint/cache tensor payloads, original split rows/news, or target prediction rows are loaded; binary artifacts are hashed only.",
                            "Once-only claims are assessed from retained fit records, fixed runner semantics, start markers and identities; deleted out-of-band history cannot be reconstructed.",
                            "Warnings/iteration-cap flags overlap ok slots; missing-domain groups are not fitted failures and unavailable metrics are not zero.",
                            "Expert correlation/Jaccard undefined values are distinguished from failed interventions; no semantic specialization is inferred.",
                            "Existing target-result reuse is not a second target evaluation; markers without results indicate incomplete work and cannot be silently retried."],
            "did_import_torch": False, "did_fit_or_evaluate_model": False, "did_use_gpu": False,
            "writes": ["reports/issue-3/diagnostics_result_audit.json"]}


class AuditFixtureTests(unittest.TestCase):
    def test_planned_slot_matrix(self):
        self.assertEqual([len(expected_slots(v)) for v in VARIANTS], [60, 51, 51, 60])
        self.assertEqual(sum(len(expected_slots(v)) for v in VARIANTS) * 2, 444)

    def test_fit_categories_and_overlapping_warning(self):
        self.assertEqual(classify_fit({"status": "claimed"})[0], "interrupted_claim")
        for result, category in (({"status": "unavailable", "missing": {"fit": [1]}}, "missing_groups_no_fit"),
                                 ({"status": "unavailable", "reason": "RuntimeError: fixture"}, "fit_pipeline_failed")):
            self.assertEqual(classify_fit({"status": "complete", "result": result})[0], category)
        category, flags = classify_fit({"status": "complete", "contract": {"kind": "linear"},
                                       "result": {"status": "ok", "warnings": ["iteration limit fixture"], "iterations": [200]}})
        self.assertEqual(category, "ok")
        self.assertTrue(flags["with_warning"] and flags["linear_iteration_cap_reached"])

    def test_terminal_gate_refuses_active_or_missing_workflow(self):
        self.assertTrue(terminal_gate({}, {"active": None}, {}, None))
        jobs = [{"id": str(i)} for i in range(8)]
        workflow = {"completed_at": "2026-11-17T20:00:00+08:00", "runs": [{"run_id": str(i), "status": "completed"} for i in range(8)]}
        console = {"status": "gpu_workflow_completed", "stage": "ready_for_analysis_and_archive"}
        self.assertFalse(terminal_gate({"jobs": jobs}, {"active": None}, console, workflow))
        self.assertTrue(terminal_gate({"jobs": jobs}, {"active": {"pid": 123}}, console, workflow))

    def test_terminal_gate_budget_history_requires_all_terminal_evidence(self):
        plan = {"jobs": [{"id": str(i)} for i in range(8)]}
        workflow = {"completed_at": "2026-11-17T20:00:00+08:00",
                    "runs": [{"run_id": str(i), "status": "running" if i == 0 else "failed" if i == 1 else "completed"}
                             for i in range(8)]}
        console = {"status": "partial", "stage": "ready_for_analysis_and_archive"}
        proofs = [({"gpu_seconds_used": 48 * 3600}, {}),
                  ({"storage_error": "synthetic storage limit"}, {}),
                  ({}, {"reason_code": "finalization_time_reserve", "conservative_seconds_used": 46 * 3600})]
        for ledger_fields, stop in proofs:
            with self.subTest(ledger=ledger_fields, stop=stop):
                ledger = {"active": None, **ledger_fields}
                self.assertFalse(terminal_gate(plan, ledger, console, workflow, stop))
                self.assertTrue(terminal_gate(plan, {**ledger, "active": {"pid": 123}}, console, workflow, stop))
                self.assertTrue(terminal_gate(plan, ledger, {**console, "status": "running"}, workflow, stop))
                self.assertTrue(terminal_gate(plan, ledger, console, {**workflow, "completed_at": None}, stop))
        for ledger, stop in (({"active": None, "gpu_seconds_used": 48 * 3600 - 1}, {}),
                             ({"active": None}, {"reason_code": "finalization_time_reserve", "conservative_seconds_used": 46 * 3600 - 1}),
                             ({"active": None}, {"reason_code": "other_reason", "conservative_seconds_used": 48 * 3600}),
                             ({"active": None}, {"reason_code": "finalization_time_reserve", "conservative_seconds_used": float("nan")})):
            with self.subTest(insufficient_ledger=ledger, insufficient_stop=stop):
                self.assertTrue(terminal_gate(plan, ledger, console, workflow, stop))
        self.assertTrue(terminal_gate(plan, {"active": None, "gpu_seconds_used": 48 * 3600},
                                      {**console, "status": "gpu_workflow_completed"}, workflow))

    def test_timestamp_order_requires_timezone(self):
        checks = Checks()
        ordered_times(checks, "2026-11-17T10:00:00+08:00", "2026-11-17T10:00:01+08:00", "fixture")
        self.assertFalse(checks.errors)
        ordered_times(checks, "2026-11-17T10:00:01", "2026-11-17T10:00:00+08:00", "fixture")
        self.assertTrue(checks.errors)

    def test_unavailable_cannot_have_zero_score(self):
        checks = Checks()
        validate_probe_result(checks, {"status": "unavailable", "balanced_accuracy": 0.0},
                              ("linear", "c", "all"), [0, 1], "synthetic")
        self.assertEqual(checks.errors[0]["code"], "unavailable_has_fabricated_score")

    def test_probe_balanced_accuracy_and_mlp_bound(self):
        counts = {"0": {"0": 2, "1": 0}, "1": {"0": 2, "1": 0}}
        result = {"status": "ok", "balanced_accuracy": .75, "domain_recall": {"0": 1., "1": .5},
                  "effective_domains": 2, "chance_reference": .5,
                  "counts": {part: counts for part in ("probe_fit", "probe_tune", "source_val")},
                  "n_fit": 4, "n_tune": 4, "n_val": 4,
                  "epochs": 12, "best_epoch": 2, "best_tune_ce": .2, "tune_ce_history": [.4, .2] + [.3] * 10}
        checks = Checks()
        validate_probe_result(checks, result, ("mlp", "c", "y=0"), [0, 1], "synthetic")
        self.assertFalse(checks.errors)
        result["epochs"] = 101
        validate_probe_result(checks, result, ("mlp", "c", "y=0"), [0, 1], "synthetic")
        self.assertIn("mlp_epoch_or_history_bound", {e["code"] for e in checks.errors})

    def test_mlp_stop_replays_strict_improvement_patience_and_epoch_cap(self):
        counts = {"0": {"0": 2, "1": 0}, "1": {"0": 2, "1": 0}}
        base = {"status": "ok", "balanced_accuracy": .75, "domain_recall": {"0": 1., "1": .5},
                "effective_domains": 2, "chance_reference": .5,
                "counts": {part: counts for part in ("probe_fit", "probe_tune", "source_val")},
                "n_fit": 4, "n_tune": 4, "n_val": 4}
        # The smallest representable improvement must reset patience: no epsilon.
        tiny_improvement = math.nextafter(.2, 0.)
        cases = [([.4, .2, .3], "mlp_not_stopped_at_first_patience_or_epoch_cap"),
                 ([.4, .2] + [.3] * 11, "mlp_not_stopped_at_first_patience_or_epoch_cap"),
                 ([1. / n for n in range(1, 101)], None),
                 ([.2] + [.3] * 9 + [tiny_improvement] + [.3] * 10, None),
                 ([.2] + [.3] * 9 + [float("nan")], "mlp_epoch_or_history_bound"),
                 ([.2] + [.3] * 9 + [float("inf")], "mlp_epoch_or_history_bound")]
        for history, error in cases:
            with self.subTest(epochs=len(history), expected_error=error, final=history[-1]):
                best = min(range(len(history)), key=history.__getitem__)
                result = {**base, "epochs": len(history), "best_epoch": best + 1,
                          "best_tune_ce": history[best], "tune_ce_history": history}
                checks = Checks()
                validate_probe_result(checks, result, ("mlp", "c", "y=0"), [0, 1], "synthetic")
                if error is None:
                    self.assertFalse(checks.errors)
                else:
                    self.assertIn(error, {e["code"] for e in checks.errors})

    def test_fit_tune_selection_cap_including_unavailable_zero_groups(self):
        for total, expected_error in ((128, False), (129, True)):
            result = {"status": "unavailable", "reason": "missing groups synthetic fixture",
                      "counts": {"probe_fit": {"0": {"0": 96, "1": 0}, "1": {"0": 0, "1": 0}},
                                 "probe_tune": {"0": {"0": total - 96, "1": 0}, "1": {"0": 0, "1": 0}}}}
            checks = Checks()
            validate_probe_result(checks, result, ("linear", "c", "all"), [0, 1], "synthetic")
            self.assertEqual(bool(checks.errors), expected_error)
            if expected_error:
                self.assertEqual(checks.errors[0]["code"], "probe_domain_class_selection_cap")
        checks = Checks()
        validate_probe_result(checks, {"status": "unavailable"}, ("linear", "c", "all"), [0, 1], "synthetic")
        self.assertFalse(checks.errors)

    def test_target_interval_distinguishes_cached_result_return(self):
        checks = Checks()
        marker = {"started_at": "2026-11-17T20:00:01+08:00"}
        result = {"completed_at": "2026-11-17T20:00:05+08:00"}
        sessions = [{"started_at": "2026-11-17T20:00:00+08:00", "ended_at": "2026-11-17T20:00:06+08:00"},
                    {"started_at": "2026-11-17T20:01:00+08:00", "ended_at": "2026-11-17T20:01:01+08:00"}]
        rows = target_session_intervals(checks, sessions, marker, result, "synthetic")
        self.assertFalse(checks.errors)
        self.assertEqual(rows[0]["classification"], "contains_saved_evaluation_interval")
        self.assertEqual(rows[1]["classification"], "after_existing_result_consistent_with_cached_return")

    def test_target_pre_marker_completed_is_unverifiable_failed_is_allowed(self):
        marker = {"started_at": "2026-11-17T20:00:01+08:00"}
        result = {"completed_at": "2026-11-17T20:00:05+08:00"}
        current = {"started_at": "2026-11-17T20:00:00+08:00", "ended_at": "2026-11-17T20:00:06+08:00", "status": "completed"}
        for status in ("failed", "completed"):
            with self.subTest(status=status):
                checks = Checks()
                earlier = {"started_at": "2026-11-17T19:00:00+08:00", "ended_at": "2026-11-17T19:00:01+08:00", "status": status}
                rows = target_session_intervals(checks, [earlier, current], marker, result, "synthetic")
                if status == "failed":
                    self.assertFalse(checks.errors)
                    self.assertEqual(rows[0]["classification"], "before_saved_evaluation_started")
                else:
                    self.assertEqual([e["code"] for e in checks.errors], ["earlier_completed_target_session_history_unverifiable"])
                    self.assertEqual(rows[0]["classification"], "completed_before_saved_marker_history_unverifiable")

    def test_duplicate_and_extra_fixture_states_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp) / "fixture-run"
            folder = rd / "diagnostics/probe_fit_records"
            folder.mkdir(parents=True)
            identity = {"run_id": rd.name, "variant_id": VARIANTS[1], "checkpoint_role": "best", "checkpoint_sha256": "0" * 64, "execution_code_ref": "0" * 40}
            for rep, changed in (("c", 1), ("c", 2), ("unplanned", 3)):
                contract = {"kind": "linear", "representation": rep, "condition": "all", "expected_domains": [0, 1],
                            "protocol_sha256": "fixture", "cache_identity": {"best": identity, "fixture": changed}}
                (folder / (canonical_sha(contract) + ".json")).write_text(json.dumps({"contract": contract, "status": "claimed"}), encoding="utf-8")
            checks = Checks()
            result, _ = audit_probe_slots(Evidence(checks, [tmp]), checks, rd, {("linear", "c", "all")}, True, identity, [0, 1], "fixture")
            self.assertEqual(result["slot_classification_counts"]["linear:duplicate_or_conflicting_records"], 1)
            codes = {e["code"] for e in checks.errors}
            self.assertTrue({"extra_probe_slots", "duplicate_probe_slot", "aggregate_slot_coverage"}.issubset(codes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="synthetic standard-library fixture checks only; no real audit/output")
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(AuditFixtureTests)
        outcome = unittest.TextTestRunner(verbosity=2).run(suite)
        print(json.dumps({"self_test_status": "passed" if outcome.wasSuccessful() else "failed",
                          "test_count": outcome.testsRun, "script_sha256": file_sha(__file__),
                          "scope": "synthetic classification/coverage/time/metric/duplicate fixtures only; no real experiment audit or final output"}))
        raise SystemExit(0 if outcome.wasSuccessful() else 1)
    result = audit()
    destination = REPORT / "diagnostics_result_audit.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    print(json.dumps({"audit_status": result["audit_status"], "formal_completed": result["formal_completed"], "errors": len(result["errors"]), "output": str(destination)}))
    raise SystemExit(0 if result["audit_status"] == "passed" else 2)


if __name__ == "__main__":
    main()
