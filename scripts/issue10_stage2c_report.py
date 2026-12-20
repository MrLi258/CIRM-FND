"""CPU-only expansion of the locked confirmation from saved predictions.

Run python -m scripts.issue10_stage2c_report after issue10.eval_stage2c.
The comparison index refers to the local read-only sibling worktrees.
"""
import csv
from statistics import fmean
from datetime import datetime

import numpy as np

from issue10.eval_stage2c import (
    EN_FOLDS, FOLDS, SEEDS, aggregate, audit_temperature, check_pair, paired,
    sorted_rows, stage2c_roots, temperature,
)
from issue10.status_io import read_json, sha, write_json

KEYS = ("accuracy", "macro_f1", "auroc", "ece", "ece_T_src")
ZERO = ("base_encoder_max_delta", "emb_delta", "reload_max_abs_logit_diff")
MODES = ("domain_equal", "sample_weighted")


def historical_paths(roots):
    """Only full-variant runs at the matching split. Missing folds stay missing."""
    with (roots.asset / "reports/openresearch_20261119/runs.csv").open(encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            if row["split_seed"] != "2021" or row["seed"] not in map(str, SEEDS):
                continue
            dataset = {"weibo21_lodo_v1": "weibo21", "en3_m3fend_lodo_v1": "en3"}.get(row["protocol"])
            campaign, model = row["campaign"], row["model"]
            if not dataset or model not in ("erm", "cirm_fnd", "plain_moe"):
                continue
            if model == "cirm_fnd" and row["variant"] != "full":
                continue
            if campaign == "cirm_full_20261109" and model == "cirm_fnd":
                name = "frozen_cirm_fnd"
            elif campaign in ("finetune_fulltext_v1", "finetune_fulltext_batch_ceiling_v1"):
                name = "ft_" + model
            else:
                continue
            if dataset == "en3" and name == "ft_plain_moe":
                continue
            yield dataset, name, row["domain"], int(row["seed"]), (roots.asset / row["result_path"]).parent
    old_a = roots.asset.parent / "cirm-issue-10/reports/issue-10"
    old_b = roots.code.parent / "issue-10-stage2b-maxperf/reports/issue-10/stage2b"
    for dataset, folds in (("en3", EN_FOLDS), ("weibo21", FOLDS)):
        for f in folds:
            yield dataset, "Final", f, 2021, old_a / "stage2a" / f"issue-10_s2a_{dataset}_{f}_Final_s2021_r01"
            if dataset == "en3":
                yield dataset, "S0_plain", f, 2021, old_a / f"issue-10_s0_en3_{f}_S0_plain_s2021_r01"
            else:
                yield dataset, "G2", f, 2021, old_b / f"issue-10_s2b_weibo21_{f}_G2_s2021_r01"


def historical_metrics(rd, rows):
    audit = audit_temperature([r["logit"] for r in rows], [r["label"] for r in rows], temperature(rd))
    if any(x["prediction"] != int(x["logit"] >= 0) for x in rows):
        raise ValueError(f"Threshold mismatch in {rd}")
    return dict(audit["raw"], n=len(rows), ece_T_src=audit["calibrated"]["ece"],
                T_src=audit["T_src"], prediction_changes=audit["prediction_changes"],
                target_sha256=sha(rd / "predictions_target_test.jsonl"),
                source_sha256=sha(rd / "predictions_source_val.jsonl"))


def historical_results(roots, data):
    tables = {"weibo21": {}, "en3": {}}
    available = {"ft_erm": [], "ft_cirm_fnd": []}
    comparisons = {}
    for dataset, name, f, seed, rd in historical_paths(roots):
        path = rd / "predictions_target_test.jsonl"
        if dataset == "weibo21" and name in available and path.is_file():
            available[name].append([f, seed])
        if seed != 2021:
            continue
        rows = sorted_rows(path)
        check_pair(data[f, seed], rows)
        by_fold = tables[dataset].setdefault(name, {})
        if f in by_fold:
            raise ValueError(f"Duplicate baseline {name} {f}")
        by_fold[f] = dict(historical_metrics(rd, rows), path=rd.relative_to(roots.asset.parent).as_posix())
        if dataset == "weibo21":
            matrix = comparisons.setdefault(name, {})
            matrix[f] = []
            for i, row in enumerate(rows):
                seeds = [data[f, s][i] for s in SEEDS]
                ensemble = int(np.mean([x["p_fake"] for x in seeds]) >= 0.5)
                matrix[f].append([row["label"], *(x["prediction"] for x in seeds), row["prediction"], ensemble])
    if any(len(set(map(tuple, v))) == 27 for v in available.values()):
        raise ValueError("Historical inventory changed. Recheck three-seed comparison scope")
    return tables, available, {n: paired(v) for n, v in comparisons.items()}


def health(runs):
    diagnostics = [r["mechanisms"] for r in runs]
    routing = [d["routing_target_test"] for d in diagnostics]
    # Per-module gates in the archived diagnostics are rounded to four decimals.
    gates = np.array([r["per_module_mean_gates"] for r in routing])
    gates /= gates.sum(-1, keepdims=True)
    return dict(
        runs=len(runs),
        anchor_gain_pp={k: fmean(d["anchor_gain_pp"][k] for d in diagnostics) for k in ("macro_f1", "auroc")},
        target_entropy_nats=float(-(gates * np.log(np.maximum(gates, 1e-30))).sum(-1).mean()),
        max_single_expert_share=max(r["max_single_expert_share"] for r in routing),
        min_effective_experts=min(r["min_effective_experts"] for r in routing),
        cf_pred_flip_rate=fmean(d["cf_pred_flip_rate"] for d in diagnostics),
        cf_route_js=fmean(d["cf_route_js"] for d in diagnostics),
        **{k: max(r[k] for r in runs) for k in ZERO},
    )


def claims(roots, plan):
    src = roots.report / "source_lock.json"
    digest = sha(src)
    source = read_json(src)
    if source["plan_sha256"] != sha(roots.report / "run_plan.json") or len(source["inputs"]) != 21:
        raise ValueError("Source inventory drift")
    observed = {}
    for job in plan["jobs"]:
        rd = roots.report / job["id"]
        claim = rd / "target_once.lock"
        timestamp, locked = claim.read_text().split()
        metrics = read_json(rd / "metrics_target_test.json")
        chosen = source["inputs"][job["id"]]
        if (chosen["source_sha256"] != sha(rd / "predictions_source_val.jsonl")
                or chosen["best_sha256"] != metrics["best_sha256"]
                or chosen["T_src"] != temperature(rd)
                or locked != digest or metrics["lock_sha256"] != digest
                or sha(rd / "predictions_target_test.jsonl") != metrics["predictions_sha256"]
                or src.stat().st_mtime_ns >= claim.stat().st_mtime_ns
                or src.stat().st_mtime >= datetime.fromisoformat(timestamp).timestamp()):
            raise ValueError(f"Claim audit failed for {rd}")
        observed[job["id"]] = timestamp
    if len(observed) != 21 or len(list(roots.report.glob("*/target_once.lock"))) != 21:
        raise ValueError("Claim count mismatch")
    return dict(sha256=digest, source_lock_mtime_ns=src.stat().st_mtime_ns, claims=observed)


def expand(roots, report, plan):
    data, en, groups = {}, {}, {}
    report["lock_audit"] = claims(roots, plan)
    if report["source_lock"] != report["lock_audit"]["sha256"]:
        raise ValueError("Source lock mismatch")
    for entry in plan["stage2b_reuse"].values():
        old = roots.report.parent / "stage2b" / entry["job"]["id"]
        if any(sha(old / k) != v for k, v in entry["hashes"].items()):
            raise ValueError("Stage 2B inputs changed")
    for name, run in report["runs"].items():
        rd = (roots.report.parent / "stage2b" if "_s2b_" in name else roots.report) / name
        manifest = read_json(rd / "run_manifest.json")
        cfg = manifest["cfg"]
        f, s = cfg["target_domain"], cfg["seed"]
        data[f, s] = rows = sorted_rows(rd / "predictions_target_test.jsonl")
        audit = audit_temperature([x["logit"] for x in rows], [x["label"] for x in rows], temperature(rd))
        if any(run[k] != v for k, v in audit.items()) or run["mechanisms"] != read_json(rd / "mechanisms.json"):
            raise ValueError(f"Changed saved results in {rd}")
        run.update({k: manifest[k] for k in (*ZERO, "best_sha256", "best_kind", "optimizer_steps")})
        run.update(domain=f, seed=s, dataset=cfg["dataset"], epochs=read_json(rd / "metrics_target_test.json")["epochs"])
        if run["prediction_changes"] or any(run[k] != 0 for k in ZERO):
            raise ValueError(name)
        groups.setdefault(f"{cfg['dataset']}_{s}", []).append(run)
        if f in EN_FOLDS:
            en[f] = dict(run["raw"], n=run["n"], ece_T_src=run["calibrated"]["ece"])
    if len(data) != 30:
        raise ValueError("Incomplete run matrix")
    groups["weibo21_all"] = [x for s in SEEDS for x in groups[f"weibo21_{s}"]]
    report["health"] = {k: health(v) for k, v in groups.items()}
    tables, coverage, tests = historical_results(roots, data)
    for key, original in report["paired"].items():
        if tests[key] != original:
            raise ValueError("Bootstrap replay mismatch")
    report["provenance"] = {
        "plan_sha256": sha(roots.report / "run_plan.json"),
        "continuation_sha256": sha(roots.report / "stage2c_continuation_lock.json"),
        "runs_csv_sha256": sha(roots.asset / "reports/openresearch_20261119/runs.csv"),
        "report_script_sha256": sha(__file__),
        "scope": plan["protocol_scope"],
        "paired_metric": "domain_equal_macro_f1",
        "comparator_seed": 2021,
        "paired_resampling": "within fold, shared rows across models, fixed training seeds",
    }
    report.update(paired=tests, historical_seed_coverage=coverage, historical_by_dataset=tables,
                  prediction_changes=sum(x["prediction_changes"] for x in report["runs"].values()))
    report["en3_comparison"] = {
        name: dict(folds=rows, aggregates=aggregate(list(rows.values())) if set(rows) == set(EN_FOLDS) else None)
        for name, rows in {"G1": en, **tables["en3"]}.items()
    }
    ensemble = report["ensemble_reference"]
    report["ensemble_aggregate"] = {
        mode: {k: float(np.average([ensemble[f][k] for f in FOLDS], weights=w)) for k in KEYS[:3]}
        for mode, w in zip(MODES, [None, [len(data[f, 2021]) for f in FOLDS]])
    }
    return report

def markdown(report):
    lines = [
        "# Issue 10 · Stage 2C · G1 confirmation",
        "",
        "Weibo21 measures seed stability after target-informed selection of G1. "
        "En-3 tests the fixed G1 recipe at one seed. Prior methods have already used these domains. "
        "No promotion or independent external replication is implied.",
        "",
        "We reuse nine Stage 2B runs at seed 2021. The 21 new claims all follow the shared source lock "
        f"`{report['source_lock']}`. Across 30 G1 runs, positive source-only temperature scaling changed "
        f"{report['prediction_changes']} predictions. Raw threshold = 0.5. ECE uses ten equal-width bins.",
        "",
        "## Weibo21 · nine folds per seed",
        "",
        "Entries are percentages. Weighted means weight each fold metric by its target size. "
        "SD is the sample standard deviation over three independently trained seeds with a fixed split.",
    ]

    def header(label):
        lines.extend(["", f"| {label} | Accuracy | Macro-F1 | AUROC | Raw ECE | ECE@T_src |",
                      "|---|---:|---:|---:|---:|---:|"])

    def values(label, row):
        cells = [f"{row[k]*100:.3f}" if row and k in row else "—" for k in KEYS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    header("Single model")
    for mode in MODES:
        for seed in SEEDS:
            values(f"{mode} · {seed}", report["weibo21"][str(seed)][mode])
        moments = report["single_model"][mode]
        cells = [f"{moments[k]['mean']*100:.3f} ± {moments[k]['sd']*100:.3f}" for k in KEYS]
        lines.append(f"| **{mode} · mean ± SD** | " + " | ".join(cells) + " |")
    lines.extend(["", "## Probability ensemble reference", "",
                  "Three raw probabilities averaged per item. No temperature was fitted for this ensemble."])
    header("Ensemble")
    for mode in MODES:
        values(mode, report["ensemble_aggregate"][mode])
    lines.extend(["", "## Paired Weibo21 differences", "",
                  "G1 minus each 2021 baseline in domain-equal Macro-F1 points. "
                  "20,000 paired within-fold row draws use seed 20211219 and preserve cross-seed pairing. "
                  "Percentile intervals and centered two-sided p-values condition on these folds and fits. "
                  "The exact two-sided sign-flip test flips fold differences over all 512 sign patterns. "
                  "Unadjusted exploratory comparisons. Training budgets and frozen versus fine-tuned "
                  "text representations differ across historical methods.",
                  "",
                  "| G1 estimate | Baseline | Δ pp | 95% CI pp | Bootstrap p | Exact sign-flip p |",
                  "|---|---|---:|---:|---:|---:|"])
    for name, tests in report["paired"].items():
        for kind, stat in tests.items():
            lo, hi = stat["ci95"]
            lines.append(f"| {kind} | {name} | {100*stat['delta']:+.3f} | "
                         f"[{100*lo:+.3f}, {100*hi:+.3f}] | {stat['p_centered']:.5f} | "
                         f"{stat['p_exact_fold_signflip']:.5f} |")
    coverage = report["historical_seed_coverage"]
    lines.extend(["", f"Available Weibo21 fold and seed pairs total {len(coverage['ft_erm'])}/27 for ft_erm "
                  f"and {len(coverage['ft_cirm_fnd'])}/27 for ft_cirm_fnd. "
                  "Neither supports a matched three-seed comparison.",
                  "", "## En-3 · seed 2021", "",
                  "Each method uses its own saved source validation logits to fit T_src. "
                  "The historical ft_erm record lacks PolitiFact. Dashes indicate unavailable results."])
    header("Fold / method")
    for f in (*EN_FOLDS, *MODES):
        for name, group in report["en3_comparison"].items():
            row = (group["aggregates"] or {}).get(f) if f in MODES else group["folds"].get(f)
            values(f"{f} · {name}", row)
    lines.extend(["", "## Mechanism checks", "",
                  "Anchor gains subtract the same model with adapters disabled. Entropy averages target "
                  "module gate distributions in nats using rounded archived gates. Share is the largest "
                  "target expert share across modules and folds. CF rates and route JS average source "
                  "validation mask-hit diagnostics. Balanced routing alone cannot establish specialization.",
                  "", "| Group | Runs | F1 gain pp | AUROC gain pp | Entropy | Peak share | Min effective experts | CF flips | CF JS |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for key, m in report["health"].items():
        lines.append(f"| {key} | {m['runs']} | {m['anchor_gain_pp']['macro_f1']:+.3f} | "
                     f"{m['anchor_gain_pp']['auroc']:+.3f} | {m['target_entropy_nats']:.4f} | "
                     f"{m['max_single_expert_share']:.2%} | {m['min_effective_experts']:.3f} | "
                     f"{m['cf_pred_flip_rate']:.2%} | {m['cf_route_js']:.6f} |")
    lines.extend(["", "All 30 manifests have base_encoder_max_delta, emb_delta and reload_max_abs_logit_diff equal to 0.0.",
                  "", "## G1 run inventory", "",
                  "Selected epochs follow source validation ranking. Run IDs resolve to sibling stage2b or stage2c directories."])
    header("Run / n / epochs / T_src")
    for entry in plan["stage2b_reuse"].values():
        old = roots.report.parent / "stage2b" / entry["job"]["id"]
        if any(sha(old / k) != v for k, v in entry["hashes"].items()):
            raise ValueError("Stage 2B inputs changed")
    for name, run in report["runs"].items():
        values(f"`{name}` / {run['n']} / {run['epochs']} / {run['T_src']:.4f}",
               dict(run["raw"], ece_T_src=run["calibrated"]["ece"]))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    roots = stage2c_roots()
    out = roots.report / "confirmation.json"
    report = expand(roots, read_json(out), read_json(roots.report / "run_plan.json"))
    rendered = markdown(report)
    write_json(out, report)
    (roots.report / "stage2c_summary.md").write_text(rendered, encoding="utf-8", newline="\n")

