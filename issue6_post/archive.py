"""Build the Issue 6 local evidence archive after all eight locked evaluations."""
from collections import Counter
from pathlib import Path
import os
import time

from cirm_attempts.assets import bind_archive, now, read_json, sha
from issue6.status_io import write_json
from .archive_report import render
from .archive_screen import CORE, EXTRA, PRIMARY, compare, core_scores
from .archive_verify import lines, near, prediction_check, require, selected_history
from .guard import LOCK, OUT, REPORT, ROOTS, TRAIN_PLAN, PhaseGuard

R = ROOTS.reports
FINAL = R / "final"
ROUND = ROOTS.code / "docs/research_handoff/rounds/20261118_issue-6_conditional-mmd"


def brief(path):
    return Path(path).relative_to(ROOTS.code).as_posix()


def atomic_text(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def probes(plan, protocol, summary):
    from .probes import schedule
    path = REPORT / "probes/results.jsonl"
    require(summary["finished"] and summary["accounted_slot_count"] == 480 and
            sha(path) == summary["results_sha256"] and
            summary["protocol_sha256"] == sha(R / "probe_protocol.json"), "Probe summary or matrix mismatch")
    planned = schedule(protocol, plan)
    actual = list(lines(path))
    index = {}
    statuses = Counter()
    charge = 0.
    for row, slot in zip(actual, planned, strict=True):
        require(all(row[k] == v for k,v in slot.items()) and
                row["best_sha256"] == summary["best_sha256_by_run"][row["run_id"]],
                f"Probe slot identity drift at {slot['slot_id']}")
        metric = row.get("metrics", {})
        if row["kind"] != "linear_task" and metric:
            nd = slot["num_domains"]
            recalls = metric["domain_recall"]
            require(set(recalls) == {str(d) for d in range(nd)} and
                    near(sum(recalls.values()) / nd, metric["balanced_accuracy"]),
                    f"Incorrect domain recall aggregation at {slot['slot_id']}")
        key = tuple(row[k] for k in ("run_id", "kind", "representation", "condition"))
        require(key not in index, f"Duplicate slot {key}")
        statuses[row["status"]] += 1
        index[key] = row
        charge += row.get("charged_seconds", 0.)
    require(len(index) == 480 and dict(statuses) == summary["slot_status_counts"] and
            near(charge, summary["accounting"]["fit_seconds"]) and charge <= 25200, "Probe budget/row drift")
    return index, dict(statuses)


def health(extraction, gradients, evidence, protocol):
    require(sha(R/extraction["run_id"]/"best_gradients.json") == extraction["gradient_sha256"] and
            gradients["best_sha256"] == extraction["best_sha256"] and gradients["eval"] and
            gradients["optimizer_steps"] == 0 and gradients["artifact_complete"] and
            gradients["model_weight_sha256_before"] == gradients["model_weight_sha256_after"], "Gradient audit drift")
    out = dict(gradient_batches_measured=gradients["measured_batches"], gradient_batches_max=3,
               gradients_path=brief(R/extraction["run_id"]/"best_gradients.json"),
               status=evidence["status"], kernel_warnings=[], router_all=None)
    if evidence["status"] != "completed":
        out["unavailable"] = evidence
        return out
    path = Path(evidence["path"])
    require(sha(path) == evidence["sha256"], "Source mechanism file changed")
    result = read_json(path)
    require(result["best_sha256"] == extraction["best_sha256"], "Wrong mechanism best")
    for part in ("source_train", "source_val"):
        require(set(result["representation_stats"][part]) == set(protocol["representations_order"]) and
                set(result["kernel"][part]) == set(CORE), "Incomplete representation diagnostics")
        for rep, row in result["kernel"][part].items():
            out["kernel_warnings"].extend(f"{part}/{rep}/{key}" for key in
                ("saturation_warning", "scale_drift", "constant_representation") if row[key])
    require(len(result["expert_interventions"]) == 14 and len(result["expert_pairs"]) == 10,
            "Unexpected expert diagnostic count")
    out.update(path=brief(path), router_all=result["router"]["all"], expert_interventions=14, expert_pairs=10)
    return out


def verified_row(plan, job, lockrow, lock_sha, slots, summary, protocol):
    from .evaluate import verify_best
    ident, m, reuse = verify_best(plan, job)
    rid = job["id"]
    rd = R / rid
    original_dir = Path(ident["source_report_dir"])
    cfg = job["cfg"]
    # The sealed source extraction records the original report path for reused R1.
    src = read_json(rd/"source_extraction.json")
    tgt = read_json(rd/"target_result.json")
    source_path = original_dir / "predictions_source_val.jsonl"
    target_path = rd / "predictions_target_test.jsonl"
    require(all(lockrow[k] == ident[k] for k in ident) and lockrow["configuration"] == cfg and
            lockrow["best_sha256"] == tgt["best_sha256"] == src["best_sha256"] == summary["best_sha256_by_run"][rid] and
            lockrow["threshold"] == tgt["threshold"] == .5 and tgt["target_lock_sha256"] == lock_sha and
            lockrow["prediction_source"] == tgt["prediction_source"] and
            sha(rd/"source_extraction.json") == lockrow["source_extraction_sha256"] and
            sha(source_path) == src["source_predictions_sha256"] and sha(target_path) == tgt["predictions_sha256"],
            f"Locked predictions/provenance changed: {rid}")
    if reuse:
        require(tgt["predictions_sha256"] == lockrow["prediction_source_sha256"] ==
                reuse["readback_files"]["predictions_target_test.jsonl"], "Reused historical target drift")
    dataset = cfg["dataset"]
    split = plan["inputs"][dataset]
    def score(which, path, recorded, source=False):
        key = which+".ids"
        return prediction_check(path, ROOTS.asset/split["split_path"]/key, split["split"][key], recorded, source)
    source, spop = score("source_val", source_path, src["source_metrics"], True)
    target, tpop = score("target_test", target_path, tgt["target_metrics"])
    history = selected_history(m, original_dir, cfg["num_domains"], bool(reuse), cfg["cell"] in ("R2", "R3"))
    last = m["last"]
    require(m["best"]["status"] == "retained_local" and not m["best"]["backed_up"] and
            not (last["status"] == "not_retained" and Path(last["path"]).exists()), "Checkpoint archive status drift")
    result = dict(**ident, parent_variant=cfg["parent_variant"], source=source, target=target,
                  source_population_sha256=spop, target_population_sha256=tpop,
                  source_predictions=brief(source_path), target_predictions=brief(target_path),
                  reused_from=job.get("reused_from"), batch_size=cfg["batch_size"],
                  training_precision=m.get("precision",m.get("runtime",{})), actual_budgets=m["execution_budgets"],
                  training_source_coverage=m.get("source_coverage",m.get("token_coverage")),
                  best=m["best"], last=last, retries=[{k:v for k,v in a.items() if k in
                  ("retry_id","status","error","started_at","ended_at","parent_run","recovery_step",
                   "resume_step","previously_observed_step","resume_sha256","execution_budgets")}
                  for a in m["attempts"]],
                  operational_execution_refs=[(a.get("operational_runtime") or {}).get("execution_code_ref",
                                               ident["training_execution_code_ref"]) for a in m["attempts"]],
                  prediction_source=tgt["prediction_source"], core=core_scores(rid, slots),
                  health=health(src, read_json(rd/"best_gradients.json"), summary["mechanism_by_run"][rid], protocol))
    result.update(history)
    return result


def budget(summary):
    ledger = read_json(OUT/"ledger.json")
    require(ledger["active"]["stage"] == "archive" and len(ledger["phases"]) == 18 and
            all(r["status"] == "completed" for r in ledger["phases"]), "Earlier phase ledger is incomplete")
    spent = {k:sum(row["seconds"] for row in ledger["phases"] if row["kind"] == k) for k in ("gpu","cpu")}
    training = ledger["training_gpu_seconds"]
    overlap = sum(row.get("cpu_overlap_seconds", 0.) for row in ledger["phases"] if row["kind"] == "gpu")
    cpu = ledger["intake_cpu_seconds"] + spent["cpu"] + overlap
    fit = summary["accounting"]["fit_seconds"]
    active = max(0.,time.time() - ledger["active"]["start"])
    require(training <= 44*3600 and spent["gpu"] <= 4*3600 and training+spent["gpu"] <= 48*3600 and
            cpu+active <= 8*3600 and cpu+active-fit <= 3600 and fit <= 7*3600, "Resource allowance exceeded")
    return dict(training_gpu_seconds=training, post_gpu_seconds=spent["gpu"], closed_cpu_seconds=cpu,
                fit_seconds=fit, cpu_overlap_in_gpu_phases=overlap, closed_nonfit_cpu_seconds=cpu-fit,
                archive_active_seconds_at_snapshot=active,
                closed_ledger_after_return="reports/issue-6/postprocess/phase_ledger.json",
                final_queue_state="reports/issue-6/postprocess/terminal_state.json",
                training_storage=read_json(ROOTS.run/"storage.json"),
                post_storage_snapshots=[r["storage_at_start"] for r in (*ledger["phases"],ledger["active"])])


def inventory(data, guard):
    paths = {p for p in R.rglob("*") if p.is_file() and FINAL not in p.parents and
             p.suffix.lower() not in (".tmp",".lock") and p.name not in ("phase_ledger.json","terminal_state.json")}
    for fold in data["folds"].values():
        for row in fold["rows"]:
            method = ROOTS.code/"CIRM-FND/variants"/row["variant_id"]
            paths.update(p for p in method.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
            if row["reused_from"]:
                rd = Path(row["source_report_dir"])
                paths.update(rd/name for name in ("run_manifest.json","learning_curve.jsonl","train_log.jsonl",
                              "metrics_source_val.json","predictions_source_val.jsonl","predictions_target_test.jsonl",
                              "target_result.json"))
    paths.update([ROOTS.run/"gpu_ledger.json",ROOTS.run/"TRAINING_COMPLETE",ROOTS.run/"queue_state.json"])
    paths.update(p for p in ROOTS.run.glob("*.retry*") if p.is_file())
    hashes = {}
    for i,path in enumerate(sorted(paths)):
        if i%50 == 0:
            guard.check(seconds=5)
        hashes[brief(path)] = sha(path)
    # Storage and final queue phase ledgers continue changing until the parent closes the archive worker.
    return dict(task_revision=1,created_at=now(),files_sha256=hashes,
                source_locks=[brief(R/"launch_lock.json"),brief(R/"recovery_r1/runtime_lock.json"),brief(LOCK)],
                checkpoint_rows=[dict(run_id=r["run_id"],best=r["best"],last=r["last"]) for fold in data["folds"].values()
                                 for r in fold["rows"]], archive_scope="Local artifacts; weights retained locally",
                publication="Requires immutable Git tag, registry update and remote readback by the delivering actor")


def update_round(path, section, body):
    marker = f"<!-- issue6 generated {section} -->"
    end = f"<!-- /issue6 generated {section} -->"
    previous = path.read_text(encoding="utf-8-sig")
    if marker in previous:
        prefix, remainder = previous.split(marker, 1)
        _, suffix = remainder.split(end,1)
    else:
        prefix, suffix = previous.rstrip()+"\n\n", "\n"
    atomic_text(path, prefix + marker + "\n" + body + "\n" + end + suffix)


def archive():
    guard = PhaseGuard()
    guard.check(seconds=30,extra=16*2**20)
    bind_archive(ROOTS)
    plan, seal = read_json(TRAIN_PLAN), read_json(LOCK)
    target_lock = R/"target_evaluation_lock.json"
    locked = read_json(target_lock)
    lock_sha = sha(target_lock)
    summary_path = REPORT/"probes/summary.json"
    summary = read_json(summary_path)
    protocol = read_json(R/"probe_protocol.json")
    require(locked["source_diagnostics_sha256"] == sha(summary_path) and
            locked["training_plan_sha256"] == sha(TRAIN_PLAN) and locked["threshold"] == .5 and
            locked["post_execution_code_ref"] == seal["execution_code_ref"] and
            sha(ROOTS.code/"issue6_post/evaluate.py") == locked["evaluation_code_sha256"] and
            [r["run_id"] for r in locked["rows"]] == [j["id"] for j in plan["jobs"]], "Target lock drift")
    slots, statuses = probes(plan, protocol, summary)
    folds = {f["id"]:dict(rows=[],chance_ba=f["chance_ba"]) for f in protocol["folds"]}
    for job, target in zip(plan["jobs"],locked["rows"],strict=True):
        guard.check(seconds=5)
        row = verified_row(plan,job,target,lock_sha,slots,summary,protocol)
        fold = row["dataset"]+"_"+row["target_domain"]
        folds[fold]["rows"].append(row)
    for fold in folds.values():
        cells = {r["cell"]:r for r in fold["rows"]}
        require(set(cells) == {"R0","R1","R2","R3"} and len(fold["rows"]) == 4 and
                all(len({r[key] for r in fold["rows"]}) == 1 for key in
                    ("source_population_sha256","target_population_sha256","batch_size")), "Unmatched comparison slots")
        fold["comparisons"] = [compare(cells[a],cells[b],fold["chance_ba"]) for a,b in (*PRIMARY,*EXTRA)]
    data = dict(attempt_id="issue-6",task_revision=1,generated_at=now(),contract_ref=plan["contract_ref"],
                training_execution_code_ref=plan["execution_code_ref"],measurement_ref=plan["measurement_execution_code_ref"],
                post_execution_code_ref=seal["execution_code_ref"],training_plan_sha256=sha(TRAIN_PLAN),
                target_lock_sha256=lock_sha,slot_statuses=statuses,probe_claimed=summary["claimed_slot_count"],
                probe_evaluable=summary["evaluable"],probe_converged=summary["converged"],folds=folds,
                archive_acceptance="local evidence checked, includes explicitly unevaluated slots",
                default_promotion="not_in_scope",budget=budget(summary))
    evidence = inventory(data,guard)
    guard.check(seconds=3,extra=8*2**20)
    FINAL.mkdir(exist_ok=True)
    data["budget"] = budget(summary)
    write_json(FINAL/"results.json",data)
    atomic_text(FINAL/"report.md",render(data, slots))
    evidence["files_sha256"].update({brief(FINAL/name):sha(FINAL/name) for name in ("results.json","report.md")})
    write_json(FINAL/"evidence.json",evidence)
    require(read_json(FINAL/"results.json")["target_lock_sha256"] == lock_sha, "Archive readback drift")
    href = "../../../../reports/issue-6/final/"
    verdicts = "\n".join(f"- {name} · "+", ".join(f"{c['new']}−{c['old']} {c['status']}" for c in group["comparisons"][:3])
                         for name,group in folds.items())
    update_round(ROUND/"response.md","results","## 修订 1 的本地结果\n\n" + verdicts +
                 f"\n\n[逐折指标、收敛状态、解释限制与证据]({href}report.md)。默认晋升为 `not_in_scope`。")
    update_round(ROUND/"delivery.md","archive",f"## 修订 1 的本地归档\n\n后处理提交 `{seal['execution_code_ref']}`。"
                 f"8 个源选 best 及锁定目标预测已核对。权重保存在原本机路径。\n\n"
                 f"[全版本证据索引]({href}evidence.json) · [机器可读结果]({href}results.json)。"
                 "队列终态和最终 CPU 墙时在 archive worker 退出后写入。")
    print("Eight source-selected comparisons archived at", FINAL, flush=True)


if __name__ == "__main__":
    archive()
