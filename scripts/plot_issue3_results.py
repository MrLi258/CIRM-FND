"""Plot saved Issue 3 summaries after terminal audits; never run a model.

Default: require all eight source-best, diagnostic and target results plus passing
source/diagnostic audits. --allow-partial permits an audited terminal subset;
it does not bypass failed audits or turn unavailable probe values into zeros.
--check-only validates inputs without importing matplotlib or writing anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"A": "cirm_mask_uncond_v1", "B": "cirm_dual_uncond_v1",
            "C": "cirm_mask_cond_v1", "D": "cirm_dual_cond_v1"}
FOLDS = (("weibo21", "disasters", "Weibo21 / disasters"), ("en3", "covid", "En3 / covid"))
INPUTS = ("normalized_results.json", "attempt_status.json", "source_result_audit.json",
          "diagnostics_result_audit.json")
CAPTION = ("Single training seed (2021); exploratory. Checkpoints selected by source-validation "
           "domain-equal Macro-F1; fixed decision threshold 0.5. No cross-seed uncertainty is estimated.")


class PlotInputError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise PlotInputError(message)


def metric(value, name):
    if value is None:
        return None
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and 0 <= value <= 1, f"Invalid probability-scale metric: {name}")
    return float(value)


def unique(rows, field, name):
    result = {}
    for row in rows:
        key = row.get(field)
        require(key and key not in result, f"Missing/duplicate {field} in {name}: {key}")
        result[key] = row
    return result


def prepare(payloads, allow_partial=False):
    """Validate only saved metadata and return the exact values to be drawn."""
    normalized, status, source_audit, diagnostic_audit = (payloads[n] for n in INPUTS)
    require(status.get("attempt_id") == source_audit.get("attempt_id")
            == diagnostic_audit.get("attempt_id") == "issue-3", "Attempt identity mismatch")
    require(diagnostic_audit.get("terminal_gate_passed") is True,
            "Diagnostic audit is not terminal; finish the workflow and audit first")
    require(diagnostic_audit.get("audit_status") == "passed" and diagnostic_audit.get("errors") == [],
            "Diagnostic/target structural audit did not pass (unavailable probes alone are permitted)")
    require(source_audit.get("audited_checks_passed") is True, "Saved source audit did not pass")
    require(status.get("status") in {"completed", "partial"}, "Reporter is not in a terminal result state")
    records = unique(normalized.get("records", []), "run_id", "normalized results")
    stages = unique(status.get("stages", []), "run_id", "reporter stages")
    source_rows = unique(source_audit.get("runs", []), "run_id", "source audit")
    diagnostic_rows = unique(diagnostic_audit.get("runs", []), "run_id", "diagnostic audit")
    expected = {f"issue-3_{dataset}_{target}_{cell}_s2021_r01"
                for dataset, target, _ in FOLDS for cell in VARIANTS}
    require(set(records) == set(stages) == set(source_rows) == set(diagnostic_rows) == expected,
            "All eight planned run IDs must remain indexed, including missing/failed runs")
    completed = {rid for rid, row in records.items() if row.get("status") == "completed"}
    require(status.get("formal_completed") == diagnostic_audit.get("formal_completed")
            == source_audit.get("audited_completed_count") == len(completed), "Completed-count mismatch")
    require(status.get("diagnostics_completed") == status.get("target_evaluated") == len(completed),
            "Every completed source-best run must finish diagnostics and unified target evaluation")
    partial = len(completed) != 8 or status.get("status") != "completed"
    require(not partial or allow_partial, "Incomplete matrix: pass --allow-partial only for an audited terminal subset")
    if not partial:
        require(source_audit.get("all_eight_completed_and_audited") is True,
                "Source audit has not reached the eight-run terminal state")
    require(status.get("formal_planned") == 8, "Unexpected formal matrix size")
    execution_ref = diagnostic_audit.get("execution_code_ref")
    require(isinstance(execution_ref, str) and len(execution_ref) == 40
            and status.get("execution_code_ref") == execution_ref, "Execution-code identity mismatch")
    points, missing, probes = [], [], []
    for dataset, target, label in FOLDS:
        for cell, variant in VARIANTS.items():
            rid = f"issue-3_{dataset}_{target}_{cell}_s2021_r01"
            row, stage, sa, da = records[rid], stages[rid], source_rows[rid], diagnostic_rows[rid]
            require((row.get("dataset"), row.get("target_domain"), row.get("variant_id"))
                    == (dataset, target, variant), f"Fold/variant mismatch: {rid}")
            require(row.get("status") == stage.get("formal_status") == da.get("formal_status"),
                    f"Formal status mismatch: {rid}")
            source = metric(row.get("source_metrics", {}).get("domain_macro_f1"), rid + ":source")
            target_score = metric(row.get("target_metrics", {}).get("macro_f1"), rid + ":target")
            if rid in completed:
                require(source is not None and target_score is not None, f"Completed result missing scores: {rid}")
                require(stage.get("diagnostics_complete") is True and stage.get("target_evaluated") is True,
                        f"Reporter stage incomplete: {rid}")
                require(sa.get("passed") is True and sa.get("audit_status") == "passed"
                        and sa.get("execution_code_ref") == row.get("execution_code_ref") == execution_ref,
                        f"Source audit identity/status mismatch: {rid}")
                audited_source = metric(sa.get("recomputed_source_metrics", {}).get("domain_macro_f1"), rid + ":audit_source")
                require(audited_source is not None and abs(source - audited_source) <= 1e-12,
                        f"Source summary differs from saved audit: {rid}")
                best_check = [c for c in sa.get("checks", []) if c.get("name") == "best_actual_retention_and_hash"]
                require(len(best_check) == 1 and best_check[0].get("passed") is True
                        and best_check[0].get("sha256") == row.get("checkpoint_sha256") == da.get("best_sha256_rehashed"),
                        f"Selected-best hash mismatch: {rid}")
                require(da.get("eligible_for_diagnostics") is True and da.get("target_lock_member") is True
                        and da.get("target_marker_exists") is True and da.get("target_result_exists") is True,
                        f"Target/diagnostic audit evidence missing: {rid}")
            else:
                require(source is None and target_score is None, f"Noncompleted run has plotted scores: {rid}")
                missing.append({"run_id": rid, "kind": "formal_result", "reason": row.get("reason") or row.get("status")})
            points.append({"run_id": rid, "dataset": dataset, "target_domain": target, "fold_label": label,
                           "cell": cell, "source": source, "target": target_score,
                           "checkpoint_sha256": row.get("checkpoint_sha256")})
            if cell not in {"A", "D"}:
                continue
            rows = normalized.get("probe_by_run", {}).get(rid, [])
            selected = {}
            for probe in rows:
                key = (probe.get("representation"), probe.get("condition"), probe.get("kind"))
                require(key not in selected, f"Duplicate probe slot: {rid} {key}")
                selected[key] = probe
            for representation in ("e_concat", "z"):
                for condition in ("y=0", "y=1"):
                    for kind in ("linear", "mlp"):
                        key = (representation, condition, kind)
                        probe = selected.get(key)
                        require(probe is not None or rid not in completed, f"Missing declared probe row: {rid} {key}")
                        if probe:
                            require(probe.get("run_id") == rid and probe.get("variant_id") == variant,
                                    f"Probe identity mismatch: {rid} {key}")
                            require(probe.get("status") in {"ok", "unavailable"}, f"Unknown probe status: {rid} {key}")
                        available = bool(probe and probe.get("status") == "ok")
                        value = metric(probe.get("balanced_accuracy"), str(key)) if available else None
                        chance = metric(probe.get("chance_reference"), str(key) + ":chance") if probe else None
                        require(not available or (value is not None and chance is not None and chance > 0),
                                f"Valid probe lacks BA or saved chance: {rid} {key}")
                        reason = None if available else ((probe or {}).get("reason") or row.get("reason") or "run not completed")
                        if not available:
                            missing.append({"run_id": rid, "kind": kind, "representation": representation,
                                            "condition": condition, "reason": reason})
                        probes.append({"run_id": rid, "dataset": dataset, "cell": cell,
                                       "representation": representation, "condition": condition, "kind": kind,
                                       "balanced_accuracy": value, "chance_reference": chance,
                                       "effective_domains": (probe or {}).get("effective_domains"), "reason": reason})
    return {"partial": partial, "formal_completed": len(completed), "execution_code_ref": execution_ref,
            "report_observed_at": normalized.get("recorded_at"), "points": points, "probes": probes,
            "unavailable": missing, "source_audit_observed_at": source_audit.get("recorded_at"),
            "diagnostic_audit_observed_at": diagnostic_audit.get("observed_at")}


def draw(data, output_dir):
    # Deliberately after all gates. No project modules, torch or data loaders.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as error:
        raise PlotInputError("matplotlib is unavailable in this interpreter; use an existing approved plotting environment. "
                             "This script does not install packages.") from error
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200, "pdf.fonttype": 42})
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_partial" if data["partial"] else ""
    prefix = f"PARTIAL ({data['formal_completed']}/8 formal results) - " if data["partial"] else ""
    artifacts = []

    def save(fig, stem):
        for extension in ("png", "pdf"):
            path = output_dir / (stem + suffix + "." + extension)
            fig.savefig(path, bbox_inches="tight", facecolor="white")
            artifacts.append(path)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, (dataset, _, label) in zip(axes, FOLDS):
        for i, cell in enumerate(VARIANTS):
            row = next(p for p in data["points"] if p["dataset"] == dataset and p["cell"] == cell)
            for field, offset, color, marker in (("source", -.12, "#176B98", "o"), ("target", .12, "#C15B26", "s")):
                value = row[field]
                if value is None:
                    ax.text(i + offset, .04 if field == "source" else .12, field + " N/A",
                            transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="#666666", rotation=90)
                else:
                    ax.scatter(i + offset, value, color=color, marker=marker, s=55, zorder=3)
                    ax.annotate(f"{value:.3f}", (i + offset, value), xytext=(-7 if field == "source" else 7, 9 if field == "source" else -17),
                                textcoords="offset points", ha="center", fontsize=8, color=color)
        ax.set(title=label, xticks=range(4), xticklabels=list(VARIANTS), ylim=(0, 1.05), xlim=(-.5, 3.5), xlabel="Method cell")
        ax.grid(axis="y", color="#DDDDDD", linewidth=.7)
    axes[0].set_ylabel("Macro-F1")
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", color="#176B98", label="Source validation (domain equal)"),
                        Line2D([], [], marker="s", linestyle="", color="#C15B26", label="Held-out target")],
               loc="upper center", bbox_to_anchor=(.5, .94), ncol=2, frameon=False)
    fig.suptitle(prefix + "Source and target task performance", fontsize=14)
    fig.text(.5, .02, CAPTION + "\nA: mask/unconditional; B: dual/unconditional; C: mask/conditional; D: dual/conditional.",
             ha="center", va="bottom", fontsize=8)
    fig.subplots_adjust(top=.79, bottom=.25, wspace=.13)
    save(fig, "task_macro_f1")

    fig, axes = plt.subplots(2, 4, figsize=(15, 8.1), sharey=True)
    panel_keys = [(rep, condition) for rep in ("e_concat", "z") for condition in ("y=0", "y=1")]
    for row_index, (dataset, _, label) in enumerate(FOLDS):
        for col_index, (representation, condition) in enumerate(panel_keys):
            ax = axes[row_index, col_index]
            rows = [p for p in data["probes"] if (p["dataset"], p["representation"], p["condition"])
                    == (dataset, representation, condition)]
            chances = sorted({p["chance_reference"] for p in rows if p["chance_reference"] is not None})
            if len(chances) == 1:
                ax.axhline(chances[0], color="#777777", linestyle="--", linewidth=1)
                ax.text(.03, chances[0] - .055, f"saved chance {chances[0]:.3f}",
                        transform=ax.get_yaxis_transform(), ha="left", color="#666666", fontsize=8)
            elif not chances:
                ax.text(.5, .9, "chance unavailable", transform=ax.transAxes, ha="center", fontsize=8, color="#666666")
            for i, cell in enumerate(("A", "D")):
                for kind, offset, color, marker in (("linear", -.13, "#176B98", "o"), ("mlp", .13, "#A1487C", "s")):
                    p = next(p for p in rows if p["cell"] == cell and p["kind"] == kind)
                    value, chance = p["balanced_accuracy"], p["chance_reference"]
                    if len(chances) > 1 and chance is not None:
                        ax.plot([i + offset - .08, i + offset + .08], [chance, chance], color=color, linestyle="--", linewidth=1)
                        ax.annotate(f"chance {chance:.3f}", (i + offset, chance), xytext=(0, -12),
                                    textcoords="offset points", ha="center", fontsize=7, color=color)
                    if value is None:
                        ax.text(i + offset, .045 if kind == "linear" else .13, kind + " N/A", transform=ax.get_xaxis_transform(),
                                ha="center", fontsize=8, color="#666666", rotation=90)
                    else:
                        ax.scatter(i + offset, value, color=color, marker=marker, s=45, zorder=3)
                        ax.annotate(f"{value:.3f}", (i + offset, value), xytext=(-5, 9) if kind == "linear" else (7, -2),
                                    textcoords="offset points", ha="center" if kind == "linear" else "left", fontsize=8, color=color)
            condition_label = "real (y=0)" if condition == "y=0" else "fake (y=1)"
            ax.set(title=f"{representation} | {condition_label}", xticks=[0, 1], xticklabels=["A", "D"],
                   ylim=(0, 1.08), xlim=(-.5, 1.5))
            ax.grid(axis="y", color="#DDDDDD", linewidth=.7)
            if col_index == 0:
                ax.set_ylabel(label + "\nDomain balanced accuracy")
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", color="#176B98", label="Linear probe"),
                        Line2D([], [], marker="s", linestyle="", color="#A1487C", label="Fixed MLP challenge"),
                        Line2D([], [], linestyle="--", color="#777777", label="Recorded chance reference")],
               loc="upper center", bbox_to_anchor=(.5, .94), ncol=3, frameon=False)
    fig.suptitle(prefix + "Class-conditional domain probes on source validation", fontsize=14)
    manifest_name = "plot_manifest_partial.json" if data["partial"] else "plot_manifest.json"
    fig.text(.5, .015, CAPTION + "\nBA averages source-domain recall within the shown true class; chance uses each saved probe row."
             "\nSource validation also selected CIRM weights. Low probe scores do not establish independence. N/A is not zero; reasons are in " + manifest_name + ".",
             ha="center", va="bottom", fontsize=8)
    fig.subplots_adjust(top=.83, bottom=.19, wspace=.15, hspace=.35)
    save(fig, "conditional_domain_probes")
    return artifacts, matplotlib.__version__


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/issue-3")
    parser.add_argument("--output-dir", type=Path, help="Default: <report-dir>/figures")
    parser.add_argument("--allow-partial", action="store_true", help="Permit only an audited terminal subset; label all figures PARTIAL")
    parser.add_argument("--check-only", action="store_true", help="Validate metadata only; no matplotlib import and no writes")
    args = parser.parse_args(argv)
    try:
        payloads, digests = {}, {}
        for name in INPUTS:
            path = args.report_dir / name
            require(path.is_file(), f"Required saved report missing: {path}")
            raw = path.read_bytes()
            payloads[name] = json.loads(raw.decode("utf-8-sig"))
            digests[name] = hashlib.sha256(raw).hexdigest()
        data = prepare(payloads, args.allow_partial)
        if args.check_only:
            print(json.dumps({"passed": True, "partial": data["partial"], "formal_completed": data["formal_completed"],
                              "unavailable_count": len(data["unavailable"]), "matplotlib_imported": False, "writes": []}))
            return 0
        output_dir = args.output_dir or args.report_dir / "figures"
        artifacts, version = draw(data, output_dir)
        manifest = {"attempt_id": "issue-3", "created_at": datetime.now(timezone.utc).isoformat(),
                    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "input_directory": str(args.report_dir.resolve()), "input_sha256": digests,
                    "python": sys.version, "matplotlib": version, "caption": CAPTION, **data,
                    "artifacts": [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in artifacts],
                    "limits": ["No model, torch, raw news, prediction rows or cache tensor payloads were loaded.",
                               "Plots do not add experiment evidence, uncertainty estimates or semantic expert labels."]}
        manifest_path = output_dir / ("plot_manifest_partial.json" if data["partial"] else "plot_manifest.json")
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"manifest": str(manifest_path), "artifacts": [str(p) for p in artifacts]}))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Refusing to render Issue 3 figures: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
