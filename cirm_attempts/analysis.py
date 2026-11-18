"""Honest four-cell and mechanism summaries; never drives model selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .diagnostics import REPRESENTATIONS, write_csv, write_json


VARIANTS = {"A": "cirm_mask_uncond_v1", "B": "cirm_dual_uncond_v1",
            "C": "cirm_mask_cond_v1", "D": "cirm_dual_cond_v1"}
METRICS = ("macro_f1", "auroc", "accuracy", "real_false_positive_rate", "fake_recall", "predicted_fake_ratio")


def conditional_probe(rows, representation, kind):
    values = [next((r for r in rows if r.get("representation") == representation and
                    r.get("kind") == kind and r.get("condition") == f"y={y}"), None) for y in (0, 1)]
    if any(r is None or r.get("status") != "ok" for r in values):
        return {"status": "unavailable", "reason": "both true-label conditions must be evaluable", "per_class": values}
    if values[0]["effective_domains"] != values[1]["effective_domains"]:
        return {"status": "unavailable", "reason": "conditional domain sets differ", "per_class": values}
    return {"status": "ok", "balanced_accuracy": sum(r["balanced_accuracy"] for r in values) / 2,
            "chance_reference": values[0]["chance_reference"], "per_class": values}


def mechanism_screen(a, d, a_probes, d_probes):
    """Predeclared exploratory screen, retaining all representations and classes."""
    result = {"status": "inconclusive", "exploratory": True,
              "criterion": "D versus A: >=0.03 conditional BA drop in e_concat or z; source domain Macro-F1 drop <=0.01",
              "representations": {}}
    av, dv = a.get("source_metrics", {}).get("domain_macro_f1"), d.get("source_metrics", {}).get("domain_macro_f1")
    if av is None or dv is None:
        result["reason"] = "missing source-selected best evaluation"
        return result
    result["source_domain_macro_f1_D_minus_A"] = dv - av
    result["task_retained"] = dv - av >= -0.01
    supported, assessable = [], []
    # Preserve the full predeclared representation picture, not only winning cells.
    for representation in REPRESENTATIONS:
        observed = {}
        for kind in ("linear", "mlp"):
            aa, dd = conditional_probe(a_probes, representation, kind), conditional_probe(d_probes, representation, kind)
            entry = {"A": aa, "D": dd, "status": "unavailable"}
            if aa["status"] == dd["status"] == "ok":
                drop = aa["balanced_accuracy"] - dd["balanced_accuracy"]
                near = aa["balanced_accuracy"] <= aa["chance_reference"] + 0.03
                entry.update(status="inconclusive" if near else "evaluable", drop_A_minus_D=drop,
                             baseline_near_chance=near, passes_drop=drop >= 0.03 and not near)
            observed[kind] = entry
        result["representations"][representation] = observed
        if representation in ("e_concat", "z"):
            linear, mlp = observed["linear"], observed["mlp"]
            if linear["status"] == "evaluable" and mlp["status"] == "evaluable":
                assessable.append(representation)
                # MLP challenge must also be compatible with reduced leakage.
                if linear["passes_drop"] and mlp["drop_A_minus_D"] >= 0 and result["task_retained"]:
                    supported.append(representation)
    if supported:
        result.update(status="exploratory_support", supporting_representations=supported,
                      reason="predeclared linear engineering threshold with compatible fixed MLP challenge and task retention")
    elif not result["task_retained"]:
        result.update(status="task_retention_failed", reason="source validation task loss exceeds one percentage point")
    elif assessable:
        result.update(status="not_supported", reason="engineering threshold or MLP compatibility not met in assessable representations")
    else:
        result["reason"] = "missing probe groups, near-chance baseline, or unavailable MLP challenge"
    result["limits"] = ["single training seed", "previously observed targets", "source_val participated in checkpoint selection",
                        "capacity and optimization remain alternative explanations", "low probe accuracy does not prove independence"]
    return result


def paired_rows(records):
    """Records are per-run manifest-normalized results, including not-run rows."""
    rows = []
    for r in records:
        row = {k: r.get(k) for k in ("run_id", "variant_id", "dataset", "target_domain", "status",
                                    "execution_code_ref", "checkpoint_sha256", "epoch", "optimizer_steps",
                                    "tokens", "gpu_seconds", "peak_allocated_gib", "retry_id")}
        row.update(train_seed=2021, split_seed=2021, logical_batch=32, threshold=0.5,
                   encoder_state="finetuned", input="full text / independent nonoverlapping windows",
                   precision="CUDA BF16 encoder / FP32 downstream")
        row["source_domain_macro_f1"] = r.get("source_metrics", {}).get("domain_macro_f1")
        for metric in METRICS:
            row["target_" + metric] = r.get("target_metrics", {}).get(metric)
        row["failure_or_missing_reason"] = r.get("reason")
        rows.append(row)
    return rows


def four_cell_differences(records):
    groups = {}
    for r in records:
        groups.setdefault((r["dataset"], r["target_domain"]), {})[r["variant_id"]] = r
    results = []
    contrasts = (("B-A", {"B": 1, "A": -1}), ("C-A", {"C": 1, "A": -1}),
                 ("D-B", {"D": 1, "B": -1}), ("D-C", {"D": 1, "C": -1}),
                 ("interaction_D-B-C+A", {"D": 1, "B": -1, "C": -1, "A": 1}))
    for (dataset, target), runs in sorted(groups.items()):
        for contrast, weights in contrasts:
            for field, metric in [("source_metrics", "domain_macro_f1"), *[("target_metrics", m) for m in METRICS]]:
                values = {code: runs.get(VARIANTS[code], {}).get(field, {}).get(metric) for code in weights}
                available = all(v is not None for v in values.values())
                results.append({"dataset": dataset, "target_domain": target, "contrast": contrast,
                                "metric": field + "." + metric, "status": "ok" if available else "unavailable",
                                "difference_pp": 100 * sum(weights[k] * values[k] for k in weights) if available else None,
                                "missing_cells": [k for k, v in values.items() if v is None]})
    return results


def write_analysis(records, probe_by_run, output_dir):
    output_dir = Path(output_dir)
    rows, contrasts = paired_rows(records), four_cell_differences(records)
    write_csv(output_dir / "paired_results.csv", rows)
    write_csv(output_dir / "four_cell_contrasts.csv", contrasts)
    probe_rows = [r for values in probe_by_run.values() for r in values]
    if probe_rows:
        write_csv(output_dir / "probe_results.csv", probe_rows)
    elif not (output_dir / "probe_results.csv").exists():
        (output_dir / "probe_results.csv").write_text("run_id,variant_id,representation,condition,kind,status,balanced_accuracy,reason\n", encoding="utf-8")
    if not (output_dir / "expert_diagnostics.csv").exists():
        (output_dir / "expert_diagnostics.csv").write_text("run_id,intervention,status,macro_f1,domain_macro_f1,reason\n", encoding="utf-8")
    groups = {}
    for record in records:
        groups.setdefault((record["dataset"], record["target_domain"]), {})[record["variant_id"]] = record
    screens = []
    for (dataset, target), group in sorted(groups.items()):
        a, d = group.get(VARIANTS["A"], {}), group.get(VARIANTS["D"], {})
        screen = mechanism_screen(a, d, probe_by_run.get(a.get("run_id"), []), probe_by_run.get(d.get("run_id"), []))
        screens.append({"dataset": dataset, "target_domain": target, **screen})
    write_json(output_dir / "mechanism_screen.json", screens)
    lines = ["# Issue #3 mechanism review", "", "This attempt is exploratory, single seed, and does not promote the default model.",
             "Source-selected best checkpoints and fixed threshold 0.5 are the only allowed result source.", "",
             "| Dataset / target | Screen | Reason |", "|---|---|---|"]
    for s in screens:
        lines.append(f"| {s['dataset']} / {s['target_domain']} | {s['status']} | {s.get('reason', '')} |")
    lines += ["", "Full per-class domain probes and all representations are in probe_results.csv and per-run probe_results.json.",
              "B−A, C−A, D−B, D−C and D−B−C+A are reported per fold in four_cell_contrasts.csv. Missing cells remain unavailable.",
              "", "Independent dual maps add 1,082,623 parameters over the mask. Performance alone cannot identify disentanglement.",
              "Source validation also selected CIRM weights; it is mechanism diagnosis, not independent confirmation.",
              "Conditional probe summaries weight y=0/y=1 equally only when both are evaluable. Low probe scores do not prove independence.",
              "Expert oracle analysis uses true labels and is not a deployable router. Routing balance does not establish semantic expertise.",
              "No cross-seed standard deviation, significance claim, combined Chinese/English improvement, or causal conclusion is inferred."]
    if not any(r.get("source_metrics") for r in records):
        lines += ["", "No source-selected trained best checkpoint has been evaluated in this snapshot. No real probe fit or mechanism/performance evidence is claimed.",
                  "Empty probe/expert CSV tables are schemas only; the eight not-run records are not experiment results."]
    (output_dir / "mechanism_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"runs": len(records), "screens": screens}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records_json", type=Path, help="normalized per-run records; no training is launched")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.records_json.read_text(encoding="utf-8"))
    write_analysis(payload["records"], payload.get("probe_by_run", {}), args.output_dir)


if __name__ == "__main__":
    main()
