"""Summarize saved Issue #3 evidence and process observations; never train or use GPU.

Run from the isolated worktree after `cirm_attempts.runner prepare`. This script
does not advance stages, change run manifests, load weights, evaluate data, fit
probes, or reconcile/modify the execution ledger. Local HEAD is reported separately
from the actual formal execution commit, which can still be null.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from cirm_attempts.analysis import write_analysis
from cirm_attempts.assets import Roots, now, read_json, sha, source_identity, write_json
from cirm_attempts.diagnostics import write_csv
from cirm_attempts.resources import ASSET_BYTES, FREE_FLOOR, GPU_SECONDS, asset_usage, external_jobs


def optional(path, default=None):
    return read_json(path) if Path(path).exists() else default


def read_csv(path):
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def best_asset(state, roots):
    best = state.get("best")
    if not best:
        return {"status": "not_created", "path": None, "sha256": None, "retained_local": False,
                "backed_up": False, "reason": "no source-selected best recorded"}
    path = Path(best["path"]).resolve()
    if not path.is_relative_to(roots.run):
        return {"status": "unknown", "path": str(path), "reason": "recorded path outside isolated run_root; not inspected"}
    if not path.is_file():
        return {"status": "not_retained", "path": str(path), "sha256": best.get("sha256"), "retained_local": False,
                "backed_up": bool(best.get("backed_up", False)), "reason": "recorded local best is missing"}
    observed = sha(path)
    matched = observed == best.get("sha256")
    return {"status": "retained_local" if matched else "unknown", "path": str(path),
            "sha256": observed, "expected_sha256": best.get("sha256"), "hash_matches_manifest": matched,
            "bytes": path.stat().st_size, "retained_local": matched, "backed_up": bool(best.get("backed_up", False)),
            "reason": None if matched else "best hash differs from manifest"}


def summarize():
    reports = CODE / "reports/issue-3"
    plan = read_json(reports / "run_plan.json")
    roots = Roots.create(plan["roots"]["asset"], plan["roots"]["run"])
    if roots.as_dict() != plan["roots"] or roots.code != CODE:
        raise RuntimeError("Saved plan root binding differs from this isolated reporting worktree")
    if len(plan["jobs"]) != 8 or len({j["id"] for j in plan["jobs"]}) != 8:
        raise RuntimeError("Expected exactly the eight unique Issue #3 planned configurations")
    observed_at = now()
    processes = external_jobs()
    own_running = [p for p in processes if "cirm_attempts.runner" in p["command"]]
    protected_running = [p for p in processes if p not in own_running]
    ledger = optional(reports / "resource_ledger.json", {"gpu_seconds_used": 0, "sessions": [], "active": None})
    closed_seconds = float(ledger.get("gpu_seconds_used", 0))
    active = ledger.get("active")
    active_seconds = (max(0, min(time.time(), active["deadline_unix"]) - active["started_unix"]) if active else 0)
    session_observations = ledger.get("sessions", []) + ([active] if active else [])
    mechanism_sessions = [s for s in session_observations if s.get("stage") == "diagnose"]
    release = optional(reports / "resource_release.json", {})
    # This is a conservative read-only estimate; only the runner owns the ledger.
    charged_seconds = closed_seconds + active_seconds
    records, probes, experts, expert_pairs, assets, stages = [], {}, [], [], [], []
    for job in plan["jobs"]:
        rd, cfg = reports / job["id"], job["cfg"]
        state = read_json(rd / "run_manifest.json")
        if state["run_id"] != job["id"] or state["variant_id"] != cfg["variant_id"]:
            raise RuntimeError("Run manifest identity does not match planned cell")
        target = optional(rd / "target_result.json", {})
        probe = optional(rd / "diagnostics/probe_results.json", {})
        diag = optional(rd / "diagnostics_complete.json", {})
        smoke = optional(rd / "smoke.json", {})
        checkpoint = best_asset(state, roots)
        if target and (target.get("run_id") != job["id"] or target.get("best_sha256") != state.get("best", {}).get("sha256")):
            raise RuntimeError("Saved target result does not match run/best identity")
        if probe and (probe.get("identity", {}).get("run_id") != job["id"] or
                      probe.get("identity", {}).get("checkpoint_sha256") != state.get("best", {}).get("sha256")):
            raise RuntimeError("Saved probes do not match run/best identity")
        assets.append({"run_id": job["id"], "variant_id": cfg["variant_id"], "best": checkpoint,
                       "last": state.get("last", {"status": "not_created"}),
                       "manifest_checkpoint_status": state.get("checkpoint_status")})
        attempts = state.get("attempts", [])
        run_sessions = [s for s in ledger.get("sessions", []) if s.get("run_id") == job["id"]]
        run_status = state.get("status", "unknown")
        reason = state.get("error")
        if run_status == "not_run":
            reason = "waiting_for_resource" if protected_running else "formal stages not yet executed"
        record = {"run_id": job["id"], "variant_id": cfg["variant_id"], "dataset": cfg["dataset"],
                  "target_domain": cfg["target_domain"], "status": run_status, "reason": reason,
                  "execution_code_ref": state.get("identity", {}).get("execution_code_ref"),
                  "checkpoint_sha256": checkpoint.get("sha256") if checkpoint.get("retained_local") else None,
                  "epoch": state.get("selected_epoch"), "optimizer_steps": state.get("optimizer_steps"),
                  "retry_id": state.get("retry_count", 0) if attempts else None,
                  "tokens": state.get("confirmed_tokens_including_replay",
                                      sum(a.get("tokens_this_invocation", 0) for a in attempts) if attempts else None),
                  "gpu_seconds": sum(s.get("seconds", 0) for s in run_sessions) if run_sessions else None,
                  "peak_allocated_gib": max((a.get("peak_allocated_gib", 0) for a in attempts), default=None),
                  "source_metrics": state.get("source_metrics", {}), "target_metrics": target.get("target_metrics", {}),
                  "manifest_path": str((rd / "run_manifest.json").relative_to(CODE)).replace("\\", "/")}
        records.append(record)
        probes[job["id"]] = probe.get("results", [])
        experts.extend(read_csv(rd / "diagnostics/expert_diagnostics.csv"))
        expert_pairs.extend(read_csv(rd / "diagnostics/expert_pairs.csv"))
        stages.append({"run_id": job["id"], "formal_status": run_status,
                       "smoke_passed": bool(smoke.get("passed", False)),
                       "smoke_optimizer_steps_reserved": smoke.get("optimizer_steps_reserved", 0),
                       "formal_invocations": len(attempts), "formal_retry_count": max(0, len(attempts) - 1),
                       "diagnostics_complete": bool(diag), "target_evaluated": bool(target),
                       "best_status": checkpoint["status"]})
    analysis = write_analysis(records, probes, reports)
    if experts:
        write_csv(reports / "expert_diagnostics.csv", experts)
    if expert_pairs:
        write_csv(reports / "expert_pairs.csv", expert_pairs)
    write_json(reports / "normalized_results.json", {"recorded_at": observed_at, "records": records, "probe_by_run": probes})
    write_json(reports / "asset_status.json", {"observed_at": observed_at, "new_attempt_assets_only": True,
               "old_assets": "unchanged; inspect asset_preflight.json for the separate prior checkpoint observation",
               "runs": assets, "initializations": plan.get("initialization", {}),
               "raw_data_and_pretrained_assets": "existing asset_root read-only; not duplicated or uploaded"})
    complete = sum(r["status"] == "completed" for r in records)
    diagnosed = sum(s["diagnostics_complete"] for s in stages)
    evaluated = sum(s["target_evaluated"] for s in stages)
    smoked = sum(s["smoke_passed"] for s in stages)
    all_best_retained = all(a["best"].get("retained_local", False) for a in assets)
    if complete == diagnosed == evaluated == 8 and all_best_retained:
        status, stage = "completed", "archive"
    elif complete == 8 and not all_best_retained:
        status, stage = "partial", "best_asset_missing_or_changed"
    elif own_running:
        active_pid_observed = active and any(p["pid"] == active["pid"] for p in own_running)
        stages_by_command = {"smoke": "real_data_smoke", "train": "source_only_training",
                             "diagnose": "best_checkpoint_diagnostics", "evaluate-target": "locked_target_evaluation"}
        status = "running"
        stage = stages_by_command.get(active.get("stage"), "active_issue3_process_observed") if active_pid_observed else "active_issue3_process_observed"
    elif protected_running:
        status, stage = "blocked", "waiting_for_resource"
    elif charged_seconds >= GPU_SECONDS:
        status, stage = "partial", "gpu_budget_reached"
    elif any(r["status"] in {"failed", "failed_exhausted"} for r in records):
        status, stage = "partial", "recorded_failure"
    else:
        status, stage = "partial", "prepared_cpu" if not smoked else "awaiting_next_authorized_stage"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "cirm_attempts", "CIRM-FND/variants",
                                     "scripts/report_issue3.py"], cwd=CODE, text=True)
    storage = {"new_asset_bytes": asset_usage(roots), "new_asset_cap_bytes": ASSET_BYTES,
               "disk_free_bytes": shutil.disk_usage(roots.run).free, "disk_free_floor_bytes": FREE_FLOOR}
    checks = {name: optional(reports / name, {}) for name in ("implementation_checks.json", "gradient_checks.json", "diagnostic_checks.json")}
    actual_refs = sorted({r["execution_code_ref"] for r in records if r.get("execution_code_ref")})
    summary = (f"固定四种方法；真实 smoke {smoked}/8，正式训练 {complete}/8，最佳权重诊断 {diagnosed}/8，目标评价 {evaluated}/8。"
               + ("已有受保护队列仍有进程，本轮等待资源，未抢占。" if protected_running else ""))
    result = {"attempt_id": "issue-3", "task_revision": plan["task_revision"], "status": status,
              "current_stage": stage, "updated_at": now(), "summary": summary,
              "formal_completed": complete, "formal_planned": 8, "smoke_completed": smoked,
              "diagnostics_completed": diagnosed, "target_evaluated": evaluated,
              "gpu_seconds_used": charged_seconds, "gpu_seconds_closed_sessions": closed_seconds,
              "gpu_active_session_readonly_estimate": active_seconds, "gpu_seconds_cap": GPU_SECONDS,
              "gpu_accounting_note": "saved conservative ledger; active elapsed is read-only estimate, no reconciliation",
              "process_observed_at": observed_at, "protected_processes": protected_running,
              "same_task_processes": own_running,
              "report_gpu_queries_used": False,
              "gpu_diagnostics_used": bool(mechanism_sessions),
              "gpu_diagnostics_observation_basis": "mechanism diagnose ledger session started; session metadata is not kernel telemetry",
              "gpu_work_session_observed": bool(session_observations),
              "gpu_mechanism_diagnostics_completed": diagnosed,
              "hardware_gpu_query_observed": release.get("query_observed"),
              "hardware_gpu_query_evidence": "reports/issue-3/resource_release.json" if release else None,
              "storage": storage, "stages": stages, "checks": {k: {"passed": v.get("passed"), "status": v.get("status")} for k, v in checks.items()},
              "base_commit": plan["base_commit"], "local_code_head": head,
              "local_execution_files_dirty": bool(dirty.strip()), "plan_status": plan["status"],
              "execution_code_ref": actual_refs[0] if len(actual_refs) == 1 else None,
              "formal_execution_code_refs": actual_refs, "locked_plan_code_ref": plan.get("execution_code_ref"),
              "execution_code_ref_note": "actual formal manifest identities only, null if no formal execution; plan commit and local HEAD are separate",
              "prepared_sources_match_current": plan.get("source") == source_identity(roots),
              "environment_path": "reports/issue-3/environment.json",
              "environment_recorded_at": optional(reports / "environment.json", {}).get("recorded_at"),
              "result_evidence": ["reports/issue-3/paired_results.csv", "reports/issue-3/four_cell_contrasts.csv",
                                  "reports/issue-3/probe_results.csv", "reports/issue-3/expert_diagnostics.csv",
                                  "reports/issue-3/mechanism_review.md", "reports/issue-3/asset_status.json"],
              "default_model_changed": False, "promotion": "not_in_scope", "pr_merge": "not_authorized",
              "no_background_service_installed": True}
    write_json(reports / "attempt_status.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = summarize()
    print(json.dumps({k: result[k] for k in ("status", "current_stage", "formal_completed", "gpu_seconds_used", "summary")}))


if __name__ == "__main__":
    main()
