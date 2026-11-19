"""Frozen source-only mechanism comparisons for Issue 6, task revision 1."""

import math

CORE = ("c", "e_all", "z")
PRIMARY = {("R1", "R2"): ("c",), ("R2", "R3"): ("e_all", "z"),
           ("R0", "R3"): CORE}
EXTRA = (("R1", "R3"), ("R0", "R2"), ("R0", "R1"))
EPS = 1e-12


def delta(old, new):
    return None if old is None or new is None else old - new


def probe_value(row, metric):
    value = (row.get("metrics") or {}).get(metric)
    if value is not None and not math.isfinite(value):
        raise ValueError(f"Non-finite probe metric in {row['run_id']}")
    return value


def usable(row):
    return row.get("evaluable") is True and row.get("converged") is True


def core_scores(run_id, slots):
    scores = {}
    for rep in CORE:
        rep_scores = {}
        for kind in ("linear_domain", "mlp_domain"):
            pair = [slots[run_id, kind, rep, label] for label in ("y0", "y1")]
            vals = [probe_value(row, "balanced_accuracy") for row in pair]
            cond = sum(vals) / 2 if all(v is not None for v in vals) else None
            rep_scores[kind] = {"y0": vals[0], "y1": vals[1], "conditional_ba": cond,
                                "usable": cond is not None and all(map(usable, pair)),
                                "statuses": [r["status"] for r in pair]}
        row = slots[run_id, "linear_task", rep, "all"]
        rep_scores["task"] = {metric: probe_value(row, metric) for metric in ("macro_f1", "auroc")}
        rep_scores["task"].update(status=row["status"], usable=usable(row))
        scores[rep] = rep_scores
    return scores


def compare(old, new, chance):
    a, b = old["cell"], new["cell"]
    required = PRIMARY.get((a, b))
    missing, challenges, failures = [], [], []
    drops = {}
    task_drop = {"formal_source_domain_macro_f1":
                 delta(old["source"]["domain_macro_f1"], new["source"]["domain_macro_f1"])}
    for rep in CORE:
        before, after = old["core"][rep], new["core"][rep]
        ds = drops[rep] = {}
        for kind in ("linear_domain", "mlp_domain"):
            prev, curr = before[kind], after[kind]
            d = ds[kind] = delta(prev["conditional_ba"], curr["conditional_ba"])
            gate = required and rep in required
            c_guard = (a, b) == ("R2", "R3") and rep == "c"
            if gate or c_guard:
                if d is None or not (prev["usable"] and curr["usable"]):
                    missing.append(f"{rep}/{kind}: unavailable or nonconverged")
                elif gate and kind == "linear_domain":
                    if prev["conditional_ba"] <= chance + .03 + EPS:
                        challenges.append(f"{rep}: near-chance baseline")
                    if d < .03 - EPS:
                        failures.append(f"{rep}: linear decrease below .03")
                elif gate and d < -EPS:
                    challenges.append(f"{rep}: MLP increases (cross-probe conflict)")
                elif gate and d <= EPS:
                    failures.append(f"{rep}: zero MLP decrease")
                elif c_guard and d < -.01 - EPS:
                    failures.append(f"c: {kind} increases by more than .01")
        for metric in ("macro_f1", "auroc"):
            t = delta(before["task"][metric], after["task"][metric])
            task_drop[f"{rep}/{metric}"] = t
            if required and (t is None or not(before["task"]["usable"] and after["task"]["usable"])):
                missing.append(f"{rep}/task/{metric}: unavailable or nonconverged")
    retention_fail = [k for k, v in task_drop.items() if v is not None and v > .01 + EPS]
    if required:
        for row in (old, new):
            if row["cell"] in ("R2", "R3") and row["coverage"]["passes_selected_gate"] is not True:
                missing.append(f"{row['cell']}: insufficient active selected-step coverage")
    verdict = None
    if required:
        if missing or challenges:
            verdict = "inconclusive"
        elif retention_fail:
            verdict = "task_retention_failed"
        elif failures:
            verdict = "not_supported"
        else:
            verdict = "exploratory_support"
    out = {"old": a, "new": b, "status": verdict or "descriptive_only", "required": required,
           "c_guard_max_increase": .01 if (a,b) == ("R2", "R3") else None,
           "domain_ba_old_minus_new": drops, "task_old_minus_new": task_drop,
           "task_retention_violations": retention_fail, "missing_or_insufficient": missing,
           "challenge_evidence": challenges, "domain_gate_failures": failures}
    # Target scores are attached only after constructing the source-only verdict.
    for role in ("source", "target"):
        out[f"{role}_new_minus_old"] = {
            k: delta(new[role][k], old[role][k]) for k in
            ("macro_f1", "auroc", "accuracy", "true_news_false_positive_rate",
             "fake_news_recall", "predicted_fake_fraction")}
    f1_auc = out["target_new_minus_old"]
    out["opposite_target_macro_f1_auroc"] = (f1_auc["macro_f1"] * f1_auc["auroc"] < 0
        if f1_auc["macro_f1"] is not None and f1_auc["auroc"] is not None else None)
    return out
