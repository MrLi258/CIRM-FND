"""Summarize saved Issue #3 evidence and process observations; never train or use GPU.

Run from the isolated worktree after `cirm_attempts.runner prepare`. This script
does not advance stages, change run manifests, load weights, evaluate data, fit
probes, or reconcile/modify the execution ledger. Local HEAD is reported separately
from the actual formal execution commit, which can still be null.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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


def read_durable_jsonl(path):
    """Read only newline-terminated saved records; a live final fragment is not evidence."""
    path = Path(path)
    if not path.exists():
        return [], {"exists": False, "complete_rows": 0, "ignored_trailing_bytes": 0}
    raw = path.read_bytes()
    boundary = raw.rfind(b"\n") + 1
    complete = raw[:boundary]
    rows = [json.loads(line) for line in complete.decode("utf-8-sig").splitlines() if line.strip()]
    return rows, {"exists": True, "complete_rows": len(rows), "ignored_trailing_bytes": len(raw) - boundary,
                  "complete_bytes_sha256": hashlib.sha256(complete).hexdigest()}


def training_progress(state, report_dir):
    """Keep selected weights, completed epochs, and durable update logs distinct."""
    curve, curve_evidence = read_durable_jsonl(report_dir / "learning_curve.jsonl")
    updates, update_evidence = read_durable_jsonl(report_dir / "train_log.jsonl")
    attempts = state.get("attempts", [])
    epochs = [row["epoch"] for row in curve if isinstance(row.get("epoch"), int)]
    epoch_steps = [row["step"] for row in curve if isinstance(row.get("step"), int)]
    # Count actual saved completion rows, including any repeated schedule steps
    # after recovery. Never infer updates from an in-flight reservation.
    logged_updates = len(updates) if update_evidence["exists"] else state.get("confirmed_optimizer_steps_including_replay")
    tokens = sum(row["tokens"] for row in updates) if updates and all("tokens" in row for row in updates) else state.get("confirmed_tokens_including_replay")
    if tokens is None and attempts and all("tokens_this_invocation" in a for a in attempts):
        tokens = sum(a["tokens_this_invocation"] for a in attempts)
    return {"selected_best_epoch": state.get("selected_epoch"), "selected_best_step": state.get("selected_step"),
            "completed_training_epochs": max(epochs) if epochs else (0 if curve_evidence["exists"] else None),
            "completed_training_epochs_scope": "highest fully logged logical schedule epoch; repeated recovery epochs are not counted twice",
            "logged_completed_epoch_passes_including_replay": len(curve) if curve_evidence["exists"] else None,
            "completed_epoch_schedule_step": max(epoch_steps) if epoch_steps else None,
            "completed_epoch_schedule_step_role": "latest logged epoch-boundary checkpoint position; check retained last separately for current resumability because completed runs remove last",
            "logged_completed_optimizer_updates_including_replay": logged_updates,
            "logged_completed_optimizer_updates_scope": "newline-terminated saved optimizer completion log rows, including recovery replay; not checkpoint recovery position",
            "logged_completed_optimizer_updates_source": "train_log.jsonl" if update_evidence["exists"] else "manifest.confirmed_optimizer_steps_including_replay",
            "tokens": tokens,
            "tokens_scope": "saved completed update tokens including recovery replay, not corpus unique token count",
            "early_stopping_stale_epochs": state.get("early_stopping_stale_epochs"),
            "progress_evidence": {"learning_curve": curve_evidence, "train_log": update_evidence,
                                  "manifest_optimizer_steps": state.get("optimizer_steps"),
                                  "manifest_confirmed_steps_including_replay": state.get("confirmed_optimizer_steps_including_replay")}}


def stage_seconds(ledger, run_id=None, observed_unix=None):
    """Break down conservative ledger time; active estimates remain separate."""
    observed_unix = time.time() if observed_unix is None else observed_unix
    result = {}
    for session in ledger.get("sessions", []):
        if run_id is not None and session.get("run_id") != run_id:
            continue
        row = result.setdefault(session["stage"], {"closed_session_seconds": 0., "active_seconds_estimate": 0., "closed_session_count": 0})
        row["closed_session_seconds"] += float(session["seconds"])
        row["closed_session_count"] += 1
    active = ledger.get("active")
    if active and (run_id is None or active.get("run_id") == run_id):
        row = result.setdefault(active["stage"], {"closed_session_seconds": 0., "active_seconds_estimate": 0., "closed_session_count": 0})
        row["active_seconds_estimate"] = max(0., min(observed_unix, active["deadline_unix"]) - active["started_unix"])
    for row in result.values():
        row["total_seconds_including_active_estimate"] = row["closed_session_seconds"] + row["active_seconds_estimate"]
    return result


def training_session_throughput(state, progress, seconds_by_stage, *, active_train_session=False):
    """Completed-run throughput uses only closed training-session ledger time."""
    seconds = seconds_by_stage.get("train", {}).get("closed_session_seconds")
    tokens = progress.get("tokens")
    updates = progress.get("logged_completed_optimizer_updates_including_replay")
    result = {
        "train_session_tokens_per_second": None,
        "train_session_optimizer_updates_per_second": None,
        "train_session_closed_seconds": seconds,
        "train_session_throughput_scope": "recorded completed tokens/updates including recovery replay divided by closed train-session wall seconds; includes training CPU, source validation and checkpoint IO; excludes smoke/diagnose/target-evaluation sessions; not pure GPU kernel throughput",
        "train_session_throughput_status": "unavailable",
        "train_session_throughput_reason": None,
    }
    if state.get("status") != "completed":
        result["train_session_throughput_reason"] = "formal run is not completed"
    elif active_train_session:
        result["train_session_throughput_reason"] = "training session is still active; closed denominator is incomplete"
    elif not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        result["train_session_throughput_reason"] = "positive closed train-session seconds unavailable"
    elif any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in (tokens, updates)):
        result["train_session_throughput_reason"] = "positive recorded completed token/update counts unavailable"
    else:
        result.update(train_session_tokens_per_second=tokens / seconds,
                      train_session_optimizer_updates_per_second=updates / seconds,
                      train_session_throughput_status="available")
    return result


def attempt_phase(*, complete, diagnosed, evaluated, all_best_retained, own_running,
                  protected_running, active, charged_seconds, records, smoked, attempt_stop):
    if complete == diagnosed == evaluated == 8 and all_best_retained:
        return "completed", "archive"
    if complete == 8 and not all_best_retained:
        return "partial", "best_asset_missing_or_changed"
    if own_running:
        active_pid_observed = active and any(p["pid"] == active["pid"] for p in own_running)
        stages = {"smoke": "real_data_smoke", "train": "source_only_training",
                  "diagnose": "best_checkpoint_diagnostics", "evaluate-target": "locked_target_evaluation"}
        return "running", stages.get(active.get("stage"), "active_issue3_process_observed") if active_pid_observed else "active_issue3_process_observed"
    if attempt_stop or any(r["status"] == "budget_stopped" for r in records):
        stage = "formal_training_stopped_for_finalization" if attempt_stop.get("reason_code") == "finalization_time_reserve" else "budget_stopped"
        return "partial", stage
    if charged_seconds >= GPU_SECONDS:
        return "partial", "gpu_budget_reached"
    if protected_running:
        return "blocked", "waiting_for_resource"
    if any(r["status"] in {"failed", "failed_exhausted"} for r in records):
        return "partial", "recorded_failure"
    return "partial", "prepared_cpu" if not smoked else "awaiting_next_authorized_stage"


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
    ledger_observed_unix = time.time()
    closed_seconds = float(ledger.get("gpu_seconds_used", 0))
    active = ledger.get("active")
    active_seconds = (max(0, min(ledger_observed_unix, active["deadline_unix"]) - active["started_unix"]) if active else 0)
    session_observations = ledger.get("sessions", []) + ([active] if active else [])
    mechanism_sessions = [s for s in session_observations if s.get("stage") == "diagnose"]
    release = optional(reports / "resource_release.json", {})
    attempt_stop = optional(reports / "attempt_stop.json", {})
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
                       "manifest_checkpoint_status": state.get("checkpoint_status"),
                       "manifest_checkpoint_status_role": "legacy preparation-time field retained verbatim; not current asset availability",
                       "current_checkpoint_status_basis": "best.path existence and SHA-256 rehash above; no checkpoint payload loaded"})
        attempts = state.get("attempts", [])
        run_sessions = [s for s in ledger.get("sessions", []) if s.get("run_id") == job["id"]]
        progress = training_progress(state, rd)
        run_stage_seconds = stage_seconds(ledger, job["id"], observed_unix=ledger_observed_unix)
        throughput = training_session_throughput(
            state, progress, run_stage_seconds,
            active_train_session=bool(active and active.get("run_id") == job["id"] and active.get("stage") == "train"))
        run_status = state.get("status", "unknown")
        reason = state.get("error")
        if run_status == "not_run":
            reason = ("attempt stopped: " + str(attempt_stop.get("reason_code", "recorded_stop"))) if attempt_stop else ("waiting_for_resource" if protected_running else "formal stages not yet executed")
        record = {"run_id": job["id"], "variant_id": cfg["variant_id"], "dataset": cfg["dataset"],
                  "target_domain": cfg["target_domain"], "status": run_status, "reason": reason,
                  "execution_code_ref": state.get("identity", {}).get("execution_code_ref"),
                  "checkpoint_sha256": checkpoint.get("sha256") if checkpoint.get("retained_local") else None,
                  "epoch": state.get("selected_epoch"), "optimizer_steps": state.get("optimizer_steps"),
                  "epoch_role": "compatibility alias of selected_best_epoch, not completed_training_epochs",
                  "retry_id": state.get("retry_count", 0) if attempts else None,
                  **progress,
                  **throughput,
                  "gpu_seconds": sum(s.get("seconds", 0) for s in run_sessions) if run_sessions else None,
                  "gpu_seconds_scope": "all closed run sessions: smoke + train + diagnose + evaluate-target, including CPU/IO within sessions; not pure training time",
                  "budget_seconds_by_stage": run_stage_seconds,
                  "all_stage_budget_seconds_including_active_estimate": sum(s["total_seconds_including_active_estimate"] for s in run_stage_seconds.values()),
                  "peak_allocated_gib": max((a["peak_allocated_gib"] for a in attempts if a.get("peak_allocated_gib") is not None), default=None),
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
                       "best_status": checkpoint["status"],
                       "selected_best_epoch": progress["selected_best_epoch"],
                       "completed_training_epochs": progress["completed_training_epochs"],
                       "logged_completed_optimizer_updates_including_replay": progress["logged_completed_optimizer_updates_including_replay"],
                       "budget_seconds_by_stage": run_stage_seconds})
    analysis = write_analysis(records, probes, reports)
    # Add reporting detail without changing the frozen analysis/runtime module.
    paired = read_csv(reports / "paired_results.csv")
    extras = ("selected_best_epoch", "selected_best_step", "completed_training_epochs", "completed_training_epochs_scope",
              "logged_completed_epoch_passes_including_replay", "completed_epoch_schedule_step",
              "completed_epoch_schedule_step_role", "logged_completed_optimizer_updates_including_replay",
              "logged_completed_optimizer_updates_scope", "tokens_scope", "early_stopping_stale_epochs",
              "gpu_seconds_scope", "budget_seconds_by_stage", "all_stage_budget_seconds_including_active_estimate",
              "train_session_tokens_per_second", "train_session_optimizer_updates_per_second", "train_session_closed_seconds",
              "train_session_throughput_scope", "train_session_throughput_status", "train_session_throughput_reason")
    by_id = {r["run_id"]: r for r in records}
    write_csv(reports / "paired_results.csv", [{**r, **{k: by_id[r["run_id"]][k] for k in extras}} for r in paired])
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
    status, stage = attempt_phase(complete=complete, diagnosed=diagnosed, evaluated=evaluated,
                                 all_best_retained=all_best_retained, own_running=own_running,
                                 protected_running=protected_running, active=active, charged_seconds=charged_seconds,
                                 records=records, smoked=smoked, attempt_stop=attempt_stop)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "cirm_attempts", "CIRM-FND/variants",
                                     "scripts/report_issue3.py"], cwd=CODE, text=True)
    storage = {"new_asset_bytes": asset_usage(roots), "new_asset_cap_bytes": ASSET_BYTES,
               "disk_free_bytes": shutil.disk_usage(roots.run).free, "disk_free_floor_bytes": FREE_FLOOR}
    checks = {name: optional(reports / name, {}) for name in ("implementation_checks.json", "gradient_checks.json", "diagnostic_checks.json")}
    actual_refs = sorted({r["execution_code_ref"] for r in records if r.get("execution_code_ref")})
    summary = (f"固定四种方法；真实 smoke {smoked}/8，正式训练 {complete}/8，最佳权重诊断 {diagnosed}/8，目标评价 {evaluated}/8。"
               + ("已有受保护队列仍有进程，本轮等待资源，未抢占。" if stage == "waiting_for_resource" else "")
               + ("本轮正式训练已按预算停止，停止原因见 attempt_stop 与各运行记录。" if attempt_stop else ""))
    result = {"attempt_id": "issue-3", "task_revision": plan["task_revision"], "status": status,
              "current_stage": stage, "updated_at": now(), "summary": summary,
              "formal_completed": complete, "formal_planned": 8, "smoke_completed": smoked,
              "diagnostics_completed": diagnosed, "target_evaluated": evaluated,
              "gpu_seconds_used": charged_seconds, "gpu_seconds_closed_sessions": closed_seconds,
              "gpu_active_session_readonly_estimate": active_seconds, "gpu_seconds_cap": GPU_SECONDS,
              "gpu_seconds_scope": "attempt-wide smoke + train + diagnose + evaluate-target sessions; includes CPU fitting and checkpoint IO inside those sessions",
              "budget_seconds_by_stage": stage_seconds(ledger, observed_unix=ledger_observed_unix),
              "ledger_observed_unix": ledger_observed_unix,
              "gpu_accounting_note": "saved conservative ledger plus active read-only elapsed estimate; no reconciliation; not isolated training/kernel time",
              "attempt_stop_record": attempt_stop or None,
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
