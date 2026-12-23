"""Rebuild Issue 19 tables from archived JSON/JSONL. Run with Python from this checkout.
No asset root, model creation, checkpoint access or inference is needed.
"""
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(ROOT))
from cirm_v3.calibration import calibrate
from cirm_v3.eval_bilingual import paired, subgroups, DRAWS
from issue10.stage2c_calibration import metrics

MODELS = {
    "weibo21": "A0 A1 A2 A3 G1 V3_hetero V3_debiased V3_full V3_debiased_zero V3_full_zero".split(),
    "finefake": "FT_ERM A0 G1 V3_full V3_full_zero".split(),
}
EXTRA = {
    "weibo21": ["V3_hetero-A0", "V3_hetero-A1", "V3_debiased-A0", "V3_debiased-A3", "V3_debiased-G1"],
    "finefake": ["A0-FT_ERM", "G1-FT_ERM", "G1-A0"],
}
LABELS = ["Real", "Text-Image Inconsistency", "Content-Knowledge Inconsistency",
          "Text-Based Fake", "Image-Based Fake", "Others"]
SEALED = "25039c7e8771faaf324f496fb9107e8c343d4137"
PLAN_SHA = "90230f65ed0396eb8e6fd074ccb5b52fddcc805c61111bc54c76cd4eed5fd213"


def require(value, context):
    if not value:
        raise ValueError(context)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def column(rows, key):
    return np.asarray([row[key] for row in rows])


def oracle_f1(z, y):
    """Post-hoc diagnostic. Sweep all distinct score splits, keeping ties together."""
    order = np.argsort(z)
    cuts = np.r_[0, np.flatnonzero(np.diff(z[order])) + 1, len(y)]
    fn = np.r_[0, y[order].cumsum()][cuts]
    tn, tp = cuts - fn, y.sum() - fn
    err = len(y) - tn - tp
    return float(np.max(tn / (2 * tn + err) + tp / (2 * tp + err)))


def verify_locks(plan):
    source = read(REPORT / "source_lock.json")
    digest = sha(REPORT / "source_lock.json")
    once = read(REPORT / "target_once.lock")
    runs = [j["id"] for j in plan["jobs"]]
    require(len(set(runs)) == 51 and runs == once["run_ids"] == list(source["runs"]), "run order")
    require(sha(REPORT / "run_plan.json") == source["plan_sha256"] == PLAN_SHA, "plan")
    require(once["source_lock_sha256"] == digest, "once")
    for name, expected in plan["source_hashes"].items():
        require(sha(ROOT / name) == expected, name)
    for name in ("metrics_target_test.json", "predictions_target_test.jsonl"):
        require({p.parent.name for p in REPORT.glob("*/" + name)} == set(runs), name)
    return source["runs"], digest


def summarize_fold(path, fold, name, lock, digest, job=None):
    run = path.name
    manifest = read(path / "run_manifest.json")
    test = read(path / "metrics_target_test.json")
    src_path = path / "predictions_source_val.jsonl"
    pred_path = path / "predictions_target_test.jsonl"
    src, target = records(src_path), records(pred_path)
    require(test["run_id"] == manifest["run_id"] == run and manifest["status"] == "completed", run)
    require(test["best_sha256"] == manifest["best_sha256"] == lock["best_sha256"], run)
    require(test["predictions_sha256"] == sha(pred_path) and len(target) == test["n"], run)
    require(all(t["domain"] == fold for t in target) and all(s["domain"] != fold for s in src), run)
    require(len(src) == manifest["source_val"]["n"] and manifest["reload_max_abs_logit_diff"] == 0, run)
    if "source_predictions_sha256" in manifest:
        require(sha(src_path) == manifest["source_predictions_sha256"], run)
    if job:
        require(sha(path / "run_manifest.json") == lock["manifest_sha256"], run)
        require(sha(src_path) == lock["source_predictions_sha256"] == manifest["source_predictions_sha256"], run)
        require(test["source_lock_sha256"] == digest and job["cfg"] == manifest["cfg"], run)
        fit = calibrate(src, fold, job["cfg"]["use_loso_tau"], allow_target=False)
        require(all(lock[k] == v for k, v in fit.items()), run)
        require(all(test["calibration"][k] == fit[k] for k in ("T_src", "tau_src")), run)
        require(all(t["split"] == "target_test" for t in target), run)
    else:
        # Apply the identical positive source-only temperature to archived controls for BCE/ECE.
        fit = calibrate([dict(s, split="source_val") for s in src], fold, False, allow_target=False)
    y, raw = column(target, "label"), column(target, "logit")
    require(set(y) == {0, 1} and np.isfinite(raw).all(), run)
    scaled = raw / fit["T_src"]
    final = scaled - fit["tau_src"]
    require(np.array_equal(final >= 0, column(target, "prediction")), run)
    if job:
        require(np.array_equal(final, column(target, "calibrated_logit")), run)
        require(np.array_equal(raw >= 0, column(target, "raw_prediction")), run)
    pre = metrics(raw, y)
    oracle = oracle_f1(raw, y)
    params = manifest["param_counts"]
    # Historical Stage 2B G1 lacks the active count. Match A1's four-expert Top-2 FFN.
    active = params.get("active_trainable_including_router")
    if active is None:
        require(name == "G1" and params["trainable"] == 9929499 and
                params["moe_adapter_params"] == 4055056, run)
        active = params["trainable"] - 3932160 // 2
    info = dict(run_id=run, target_sha256=test["target_split"]["jsonl_sha256"],
                execution_code_ref=manifest["identity"]["execution_code_ref"],
                manifest_sha256=sha(path / "run_manifest.json"),
                predictions_sha256=sha(pred_path), source_predictions_sha256=sha(src_path),
                n=len(y), trainable=params["trainable"], active_per_token=active,
                source_domain_f1=manifest["source_val"]["domain_macro_f1"],
                raw_ece=pre["ece"], raw_bce=pre["bce"], oracle_f1_posthoc=oracle,
                best_kind=manifest["best_kind"], steps=manifest["optimizer_steps"],
                stop=manifest["stop_reason"], calibration=fit,
                routing_effE=test.get("routing", {}).get("effE") if job else None)
    if fit["use_loso_tau"]:
        fit["pass"] = fit["loso_f1"] > fit["zero_f1"] + .0005
        require(fit["pass"] or fit["tau_src"] == 0, run)
    result = {}
    for zero in ([False, True] if fit["use_loso_tau"] else [False]):
        z = scaled if zero else final
        rows = [dict(t, prediction=t["raw_prediction"]) for t in target] if zero else target
        m = metrics(z, y)
        expected = test["calibration"]["tau_zero"] if zero else test
        for key in ("accuracy", "macro_f1", "auroc", "bce", "ece"):
            check = m if job else pre
            require(abs(check[key] - expected[key]) < 1e-10, (run, key))
        require(abs(m["auroc"] - pre["auroc"]) < 1e-12, run)
        m.update(info, applied_tau=0 if zero else fit["tau_src"],
                 real_fpr=float(np.mean(z[y == 0] >= 0)), fake_recall=float(np.mean(z[y == 1] >= 0)),
                 oracle_gap_pp_posthoc=100 * (oracle - m["macro_f1"]))
        result[name + ("_zero" if zero else "")] = (rows, m)
    return result


def aggregate(folds, rows):
    means = {k: float(column(folds, k).mean()) for k in (
        "macro_f1", "accuracy", "auroc", "raw_bce", "bce", "raw_ece", "ece",
        "real_fpr", "fake_recall", "source_domain_f1", "oracle_gap_pp_posthoc")}
    y, pred = column(rows, "label"), column(rows, "prediction")
    for k in ("trainable", "active_per_token"):
        require(len(set(column(folds, k))) == 1, k)
        means[k] = folds[0][k]
    pooled = metrics(pred - .5, y)  # Only thresholded metrics are used here.
    return dict(means, n=len(y), pooled_macro_f1=pooled["macro_f1"], pooled_accuracy=pooled["accuracy"],
                weighted_fold_f1=float(np.average(column(folds, "macro_f1"), weights=column(folds, "n"))),
                selection=dict(Counter(column(folds, "best_kind"))), stop=dict(Counter(column(folds, "stop"))),
                steps=[int(min(column(folds, "steps"))), int(max(column(folds, "steps")))])


def weighted_auc(weights, y, z):
    """Empirical pair ranking with half credit for ties and integer bootstrap weights."""
    pos, neg = z[y == 1], z[y == 0]
    order = neg.argsort()
    lo = np.searchsorted(neg[order], pos, side="left")
    hi = np.searchsorted(neg[order], pos, side="right")
    count = np.pad(weights[:, y == 0][:, order].cumsum(1), ((0, 0), (1, 0)))
    wins = (count[:, lo] + count[:, hi]) / 2
    w = weights[:, y == 1]
    return (wins * w).sum(1) / (w.sum(1) * count[:, -1])


def auc_contrast(data, left, right):
    rng = np.random.default_rng(2021)
    dist = np.zeros(DRAWS)
    points = {}
    for fold, cells in data.items():
        a, b = cells[left], cells[right]
        y = column(a, "label")
        za, zb = column(a, "logit"), column(b, "logit")
        points[fold] = 100 * (metrics(za, y)["auroc"] - metrics(zb, y)["auroc"])
        for i in range(0, DRAWS, 250):
            w = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=250)
            dist[i:i+250] += (weighted_auc(w, y, za) - weighted_auc(w, y, zb)) * 100 / len(data)
    d = np.array(list(points.values()))
    flips = np.array(list(product((-1, 1), repeat=len(d)))) @ d / len(d)
    return dict(delta_pp=float(d.mean()), fold_delta_pp=points,
                bootstrap_ci95_pp=np.quantile(dist, [.025, .975]).tolist(),
                bootstrap_p_two_sided=float(min(1, 2 * min(np.mean(dist >= 0), np.mean(dist <= 0)))),
                exact_p_two_sided=float(np.mean(np.abs(flips) >= abs(d.mean()) - 1e-12)))


def contrasts(ds, data, sealed):
    result = {}
    for pair in list(sealed) + EXTRA[ds]:
        left, right = pair.split("-")
        stats = paired(data, left, right)
        if pair in sealed:
            require(stats == sealed[pair], pair)
        if pair == "V3_debiased-A3":
            stats["auroc"] = auc_contrast(data, left, right)
        for s in stats.values():
            d = np.array(list(s["fold_delta_pp"].values()))
            s["wins_ties_losses"] = [int((d > 1e-10).sum()), int((abs(d) <= 1e-10).sum()),
                                     int((d < -1e-10).sum())]
        result[pair] = stats
    return result


def distribution(x):
    return {k: float(v) for k, v in zip(("mean", "std", "p10", "p50", "p90"),
                                       [x.mean(), x.std(), *np.quantile(x, [.1, .5, .9])])}


def routing(rows, moe=False):
    g = column(rows, "moe_gates" if moe else "doc_gates")
    require(g.shape == (len(rows), 4 if moe else 3) and np.isfinite(g).all()
            and (g >= 0).all() and np.allclose(g.sum(1), 1, atol=1e-5), "gate simplex")
    eff = np.exp(-(g * np.log(np.maximum(g, 1e-12))).sum(1))
    if moe:
        require(np.allclose(eff, column(rows, "effE")), "effE")
    masks = {"all": np.ones(len(rows), dtype=bool)}
    for field in ("domain", "label", "prediction", "fine_grained_label"):
        if field in rows[0]:
            values = column(rows, field)
            for v in np.unique(values):
                masks[f"{field}={v}"] = values == v
    masks["tokens<=510"] = column(rows, "body_tokens") <= 510
    masks["tokens>510"] = ~masks["tokens<=510"]
    result = {}
    for key, mask in masks.items():
        stats = dict(n=int(mask.sum()))
        if mask.any():
            stats["effective"] = distribution(eff[mask])
            if not moe:
                for k, col in zip(("sem", "lex", "disc"), g.T):
                    stats[k] = distribution(col[mask])
        result[key] = stats
    return result


def dataset(ds, plan, locks, digest):
    official = read(REPORT / (ds + "_summary.json"))
    require(official["source_lock_sha256"] == digest and official["draws"] == DRAWS == 20000
            and official["seed"] == 2021 and not official["adjusted"], ds)
    data, folds = {}, {}
    for job in plan["jobs"]:
        cfg, run = job["cfg"], job["id"]
        if cfg["dataset"] != ds:
            continue
        fold = cfg["target_domain"]
        cells = summarize_fold(REPORT / run, fold, cfg["cell"], locks[run], digest, job)
        if ds == "weibo21" and fold not in data:
            for name, ref in plan["controls"][fold].items():
                path = ROOT / ref["directory"] / ref["id"]
                ident = read(path / "run_manifest.json")["identity"]
                for i, split in enumerate(("source_train", "source_val")):
                    require(ident[split + "_manifest_sha256"] == job["source_splits"][i]["manifest_sha256"], path)
                cells.update(summarize_fold(path, fold, name, ref, digest))
        for name, (rows, stats) in cells.items():
            data.setdefault(fold, {})[name] = rows
            folds.setdefault(fold, {})[name] = stats
    require(2 ** len(folds) == official["patterns"], ds)
    models = MODELS[ds]
    for f in folds:
        require(set(data[f]) == set(models) and len({m["target_sha256"] for m in folds[f].values()}) == 1, f)
        fields = ["sample_id", "domain", "label", "body_tokens"]
        if ds == "finefake":
            fields.extend(["fine_grained_label", "platform"])
        for k in fields:
            ref = column(data[f][models[0]], k)
            require(all(np.array_equal(ref, column(data[f][m], k)) for m in models), (f, k))
    totals, gates, groups = {}, {}, {}
    for name in models:
        rows = [row for f in data for row in data[f][name]]
        require(len({t["sample_id"] for t in rows}) == len(rows), name)
        totals[name] = aggregate([folds[f][name] for f in folds], rows)
        for k, v in official["equal_domain"][name].items():
            require(abs(totals[name][k] - v) < 1e-12, (name, k))
        if name in ("V3_full", "V3_hetero") or (ds == "finefake" and name == "G1"):
            gates[name] = routing(rows, name == "G1")
        if ds == "finefake" and not name.endswith("_zero"):
            groups[name] = subgroups(rows)
            require(groups[name] == official["subgroups"][name], name)
            for field, group in groups[name].items():
                for key, item in group.items():
                    subset = [t for t in rows if str(t[field]) == key]
                    item["class_counts"] = [sum(t["label"] == c for t in subset) for c in (0, 1)]
                require(sum(x["n"] for x in group.values()) == len(rows), field)
    return dict(aggregate=totals, folds=folds, contrasts=contrasts(ds, data, official["contrasts"]),
                routing=gates, subgroups=groups, exact_patterns=2 ** len(folds))


def table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
    for row in rows:
        require(len(row) == len(headers), row)
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def pct(v):
    return "—" if v is None else f"{v*100:.3f}"


def interval(s):
    lo, hi = s["bootstrap_ci95_pp"]
    return f"[{lo:+.3f}, {hi:+.3f}]"


def performance(lines, ds, d):
    names = MODELS[ds]
    folds, totals = d["folds"], d["aggregate"]
    lines.extend([f"## {ds} · {len(folds)} folds · {totals[names[0]]['n']:,} documents", "",
                  "Rates in %. Domain means give each fold one vote. Pooled F1 uses one confusion matrix. "
                  "Weighted F1 averages fold F1 by sample count. Source F1 uses unshifted source validation."])
    table(lines, ["Model", "Domain F1", "Domain Acc", "Pooled F1", "Pooled Acc", "Weighted F1",
                  "AUROC", "Real FPR", "Fake recall", "Source F1"],
          [[name] + [pct(m[k]) for k in ("macro_f1", "accuracy", "pooled_macro_f1", "pooled_accuracy",
                                         "weighted_fold_f1", "auroc", "real_fpr", "fake_recall",
                                         "source_domain_f1")] for name, m in totals.items()])
    table(lines, ["Model", "BCE raw", "BCE calibrated", "ECE raw %", "ECE calibrated %",
                  "Oracle gap pp¹", "Trainable", "Active/token", "Updates min–max"],
          [[name, f"{m['raw_bce']:.5f}", f"{m['bce']:.5f}", pct(m["raw_ece"]), pct(m["ece"]),
            f"{m['oracle_gap_pp_posthoc']:.3f}", f"{m['trainable']:,}", f"{m['active_per_token']:,}",
            "–".join(map(str, m["steps"]))] for name, m in totals.items()])
    lines.extend(["¹ Post-hoc diagnostic only. For each target fold, the best F1 over all distinct score "
                  "splits (ties kept together) minus locked F1, averaged in points. No oracle settings are "
                  "saved or applied. Active counts include routers and all shared trainable parameters, "
                  "excluding inactive FFN experts. They are a parameter proxy, not FLOPs. Historical G1 "
                  "uses A1’s matching Top-2 accounting (9,929,499 minus half of 3,932,160 FFN weights).",
                  "", "### Held-out fold Macro-F1 (%)"])
    main = [m for m in names if not m.endswith("_zero")]
    table(lines, ["Fold", "n", *main],
          [[f, c[main[0]]["n"]] + [pct(c[m]["macro_f1"]) for m in main] for f, c in folds.items()])
    lines.append(f"### Paired differences · left minus right · {d['exact_patterns']} sign patterns")
    for metric in ("macro_f1", "accuracy", "auroc"):
        rows = []
        for pair, stats in d["contrasts"].items():
            if metric in stats:
                s = stats[metric]
                rows.append([pair, f"{s['delta_pp']:+.3f}", interval(s),
                             f"{s['bootstrap_p_two_sided']:.5f}", f"{s['exact_p_two_sided']:.6f}",
                             "/".join(map(str, s["wins_ties_losses"]))])
        if rows:
            table(lines, [metric, "Δ pp", "95% paired CI pp", "Bootstrap p", "Exact p", "W/T/L"], rows)
    lines.extend(["### Source calibration and safety gate", "",
                  "T is fitted on all selected source validation logits. LOSO holds out each source domain "
                  "for shift validation only. Pass requires mean LOSO F1 > zero F1 + 0.0005. "
                  "Only the eligible cells use the gate. Target Δ compares the locked decision to τ=0."])
    audit = []
    for name in main:
        for f, c in folds.items():
            a = c[name]["calibration"]
            if not a["use_loso_tau"]:
                continue
            change = 100 * (c[name]["macro_f1"] - c[name + "_zero"]["macro_f1"])
            audit.append([name, f, f"{a['T_src']:.5f}", pct(a["zero_f1"]), pct(a["loso_f1"]),
                          "pass" if a["pass"] else "fallback", f"{a['tau_src']:+.2f}",
                          pct(c[name + "_zero"]["macro_f1"]), f"{change:+.3f}"])
    table(lines, ["Model", "Fold", "T_src", "Zero % src", "LOSO % src", "Gate", "τ_src",
                  "Zero % target", "Target Δ pp"], audit)
    others = [m for m in main if not next(iter(folds.values()))[m]["calibration"]["use_loso_tau"]]
    lines.append("Source temperatures for fixed τ=0 cells. Historical Weibo21 controls use the same "
                 "source-only fit in this CPU audit. Their archived decisions are unchanged.")
    table(lines, ["Fold", *others], [[f] + [f"{c[m]['calibration']['T_src']:.5f}" for m in others]
                                       for f, c in folds.items()])


def breakdown(lines, groups):
    lines.extend(["### FineFake subgroups", "",
                  "Pooled within each subgroup. Each entry gives accuracy / real recall / fake recall in %. "
                  "A dash marks an absent class. Counts show the denominator for each recall. The classifier "
                  "sees body text only. Subgroup outcomes cannot establish image or knowledge verification."])
    for field in ("fine_grained_label", "platform"):
        rows = []
        for key, item in groups["FT_ERM"][field].items():
            label = key if field == "platform" else f"{key} {LABELS[int(key)]}"
            row = [label, *item["class_counts"]]
            for model in groups:
                g = groups[model][field][key]
                row.append(" / ".join(map(pct, [g["accuracy"], *g["recall"].values()])) if g["n"] else "—")
            rows.append(row)
        table(lines, [field, "n real", "n fake", *groups], rows)


def gates_table(lines, d):
    lines.extend(["### Target routing", "",
                  "Each cell gives **mean ± population SD · p10 / p50 / p90** over individual documents. "
                  "Effective counts are exp(−Σ g log g) per document. Length uses body tokens before windowing. "
                  "Label and prediction groups use 0 real and 1 fake."])
    for model, groups in d["routing"].items():
        keys = ["effective"] if model == "G1" else ["sem", "lex", "disc", "effective"]
        rows = []
        for group, stats in groups.items():
            row = [group, stats["n"]]
            for k in keys:
                if stats["n"]:
                    s = stats[k]
                    row.append(f"{s['mean']:.4f} ± {s['std']:.4f} · "
                               f"{s['p10']:.4f} / {s['p50']:.4f} / {s['p90']:.4f}")
                else:
                    row.append("—")
            rows.append(row)
        table(lines, [model, "n", *keys], rows)
        if model == "G1":
            lines.append("G1 also reports layer routing aggregated over target batches. Its effE uses a "
                         "different averaging order from document-level MoE entropy above.")
            table(lines, ["Fold", "G1 routing effE / 4"],
                  [[f, f"{v['G1']['routing_effE']:.5f}"] for f, v in d["folds"].items()])


def render(result, receipt, findings):
    lines = ["# Issue 19 · Bilingual held-out domain evaluation", "",
             "Revision 1 · seed and split 2021 · exploratory single seed · no default promotion", "",
             *findings, "", "## Reading the evidence", "",
             "The sealed evaluator checked 51 source-selected checkpoints, locked all source fits, "
             "then compared a fresh source reload row for row before each target evaluation. "
             "Weibo21 adds 45 archived controls from Issues 10 and 15. See run_plan.json, source_lock.json, "
             "target_once.lock, training_receipt.json and each run_manifest.json in this directory.", "",
             "LODO uses full body text in independent encoder windows. B32 natural sampling, BF16 autocast, "
             "head dropout 0.1, LoRA dropout 0.1 where applicable. Weibo21 and FineFake use epoch cap / "
             "patience / cosine horizon 24/6/18 and 16/5/14. Source validation domain F1 then lower BCE "
             "selects a single epoch or top-3/5 soup. FT_ERM updates all layers with plain BCE and BF16 "
             "snapshots. Adapter cells freeze the encoder and retain the task regularizers.", "",
             "Calibrated scores use z/T_src − τ_src. Temperatures minimize source NLL in [0.25, 10]. "
             "ECE uses ten equal-width bins. The zero rows reuse the same logits and temperature with no shift. "
             "LOSO uses the sealed 121-point grid, 0.01τ² penalty and absolute-shift tie-break.", "",
             "Differences use equal-domain means and 20,000 paired within-fold resamples, seed 2021. "
             "F1 and accuracy resample joint label and decision counts. The additional H2 AUROC analysis "
             "resamples paired documents with half credit for ties. Intervals are percentile intervals. "
             "Bootstrap p doubles the smaller tail at zero, capped at 1. Exact p enumerates fold sign flips "
             "using absolute mean differences. All tests are two-sided and unadjusted. W/T/L uses a 1e−10 pp "
             "tie tolerance. Sample intervals condition on fixed folds and models. Folds share training data. "
             "Neither test measures seed variability. Weibo21 targets were previously examined.", ""]
    for ds in MODELS:
        d = result[ds]
        performance(lines, ds, d)
        if ds == "finefake":
            breakdown(lines, d["subgroups"])
        gates_table(lines, d)
    lines.extend(["## Execution and recovery", "",
                  f"Execution {result['execution_code_ref']}. Sealed plan {SEALED}. Plan SHA-256 {PLAN_SHA}.",
                  "", f"Training including preflight charged {receipt['gpu_ledger']['charged_seconds']:.2f} / "
                  f"129,600 s. Evaluation charged {receipt['postprocessing_ledger']['seconds']:.2f} / 7,200 s. "
                  + receipt["recovery_audit"]["interpretation"], "",
                  "48 early stops and three epoch caps. Nine runs missed C1 (timing of the best single epoch "
                  "relative to patience). All passed C2 and C3. Sixteen fell outside the descriptive C4 step "
                  "range. training_receipt.json lists these IDs, checkpoint hashes and the single retry. "
                  "All 51 best checkpoints remain local. No weights or raw articles are archived here.", "",
                  "Rebuild this report and bilingual_summary.json from the repository root with "
                  "python reports/issue-19/bilingual/summarize_bilingual.py in the locked environment. "
                  "The script reads archived evidence and uses CPU statistics only."])
    return "\n".join(lines) + "\n"


def interpretation(result):
    zh, en = result["weibo21"], result["finefake"]

    def effect(d, key, metric="macro_f1"):
        s = d["contrasts"][key][metric]
        return f"{s['delta_pp']:+.3f} pp (95% CI {interval(s)}, exact p={s['exact_p_two_sided']:.6f})"

    def gates(d, name):
        a = d["routing"][name]["all"]
        return " / ".join(f"{a[k]['mean']:.3f}" for k in ("sem", "lex", "disc"))

    def lead(d):
        names = [m for m in d["aggregate"] if not m.endswith("_zero")]
        top = max(names, key=lambda m: d["aggregate"][m]["macro_f1"])
        return f"{top} ({pct(d['aggregate'][top]['macro_f1'])}%)"

    def shifts(d, name):
        fits = [f[name]["calibration"] for f in d["folds"].values()]
        return (f"{sum(a['pass'] for a in fits)}/{len(fits)} passed, "
                f"{sum(a['tau_src'] != 0 for a in fits)} shifted, "
                f"ΔF1 {d['contrasts'][name+'-'+name+'_zero']['macro_f1']['delta_pp']:+.3f} pp")

    ff = en["routing"]["V3_full"]
    moe = en["routing"]["G1"]["all"]["effective"]["mean"]
    layer = np.mean([c["G1"]["routing_effE"] for c in en["folds"].values()])
    sub = en["subgroups"]
    a0 = en["contrasts"]["A0-FT_ERM"]["macro_f1"]["fold_delta_pp"]
    class_deltas = [100 * (sub["V3_full"]["fine_grained_label"][str(i)]["accuracy"] -
                           sub["G1"]["fine_grained_label"][str(i)]["accuracy"]) for i in range(6)]
    return [
        f"Highest observed domain F1 in the main rows was {lead(zh)} on Weibo21 and {lead(en)} on FineFake. "
        f"V3_full versus G1 was {effect(zh, 'V3_full-G1')} on Weibo21 and {effect(en, 'V3_full-G1')} "
        "on FineFake. These datasets have different language, topic, sample and encoder distributions.", "",
        f"**H1.** Weibo21 V3_hetero trailed A0 by {-zh['contrasts']['V3_hetero-A0']['macro_f1']['delta_pp']:.3f} "
        f"pp and A1 by {-zh['contrasts']['V3_hetero-A1']['macro_f1']['delta_pp']:.3f} pp. "
        "Both comparisons lost six of nine folds. The predicted transfer improvement lacks support. "
        "The A1 comparison changes both backbone routing and aggregation. The heterogeneous head adds "
        "2,533,261 trainable parameters over A0.", "",
        f"**H2.** V3_debiased versus A3 gave F1 {effect(zh, 'V3_debiased-A3')} but AUROC "
        f"{effect(zh, 'V3_debiased-A3', 'auroc')}. AUROC declined in eight folds. "
        "This fails the joint claim of higher F1 with preserved ranking. A positive temperature and a "
        "constant shift preserve within-fold rank. The models also differ in backbone routing and training "
        "objectives, so the ranking change cannot be assigned to PS-Ortho alone.", "",
        f"**LOSO.** Weibo21 V3_debiased {shifts(zh, 'V3_debiased')}. Weibo21 V3_full "
        f"{shifts(zh, 'V3_full')}. FineFake V3_full {shifts(en, 'V3_full')}. "
        "The source gate tests source transfer only. Each zero comparison isolates the shift on fixed logits.", "",
        f"**English transfer.** A0 versus FT_ERM gave {effect(en, 'A0-FT_ERM')}. "
        "The feature-distortion hypothesis is not identified by this comparison. Encoder updates, learning "
        "rates, regularization and snapshot precision differ. No representation drift intervention was run.", "",
        f"A0 minus FT_ERM varied from {a0['society']:+.3f} pp on society to {a0['health']:+.3f} pp "
        "on health. V3_full beat A0 only on business. Relative to G1, V3_full increased pooled real "
        f"recall by {class_deltas[0]:.3f} pp and lost fake recall across all five fake categories. "
        f"The largest drop was {class_deltas[4]:+.3f} pp on image-based fake items. "
        "Platform prevalence varies sharply. For example, cdc_gov has only three fake examples among "
        "217 documents, so its high accuracy gives little evidence about fake recall.", "",
        f"**Routing.** Pooled semantic / lexical / discourse weights were {gates(zh, 'V3_hetero')} for "
        f"Weibo21 V3_hetero, {gates(zh, 'V3_full')} for Weibo21 V3_full and "
        f"{gates(en, 'V3_full')} for FineFake V3_full. FineFake semantic weight averaged "
        f"{ff['tokens<=510']['sem']['mean']:.3f} for single windows and "
        f"{ff['tokens>510']['sem']['mean']:.3f} for longer documents. G1 averaged {moe:.3f}/4 "
        f"effective experts per document and {layer:.3f}/4 by equal-fold module summary. "
        f"FineFake semantic means ranged from {ff['domain=entertainment']['sem']['mean']:.3f} on "
        f"entertainment to {ff['domain=business']['sem']['mean']:.3f} on business. "
        "Averages can hide conditional routing. Length, topic, class and platform are intertwined. "
        "Unequal gates cannot establish domain-agnostic reasoning specialization or causal utility.", "",
    ]


def main():
    plan = read(REPORT / "run_plan.json")
    locks, digest = verify_locks(plan)
    receipt = read(REPORT / "training_receipt.json")
    require(receipt["postprocessing_ledger"]["status"] == "completed" and
            receipt["source_lock_sha256"] == digest, "receipt")
    require(set(receipt["checkpoints"]) == set(locks), "receipt coverage")
    for run, check in receipt["checkpoints"].items():
        require(sha(REPORT / run / "metrics_target_test.json") == check["metrics_sha256"], run)
    result = dict(attempt_id="issue-19", task_revision=1, seed=2021, draws=DRAWS, adjusted=False,
                  primary="equal-domain macro_f1", units="fractions except pp, counts and losses",
                  evidence_level="exploratory_single_seed", fine_grained_labels=dict(enumerate(LABELS)),
                  sealed_plan_commit=SEALED, execution_code_ref=plan["execution_code_ref"],
                  plan_sha256=PLAN_SHA, source_lock_sha256=digest)
    for ds in MODELS:
        result[ds] = dataset(ds, plan, locks, digest)
    require(len(result["weibo21"]["contrasts"]) == 14 and len(result["finefake"]["contrasts"]) == 7,
            "contrast coverage")
    result["findings"] = interpretation(result)
    doc = render(result, receipt, result["findings"])
    (REPORT / "bilingual_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    (REPORT / "bilingual_summary.md").write_text(doc, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
