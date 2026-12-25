"""Rebuild Issue 22 from Git without models, raw data or inference.

Run with the execution environment from the repository root. Only the initial
--capture-receipt needs the three original local JSON ledger files. Default
mode checks the archived receipt and rebuilds all statistics on CPU.
"""
import argparse
import csv
import json
import os
import platform
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import sklearn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORTS = ROOT / "reports"
PRIOR = REPORTS / "issue-19/bilingual"
LOCAL = ROOT / "outputs/issue-22/completion"
ROUND = ROOT / "docs/research_handoff/rounds/2026-12-25_issue22_finefake_completion_eval.md"
sys.path[:0] = [str(ROOT), str(PRIOR)]
from summarize_bilingual import (aggregate, column, metrics, oracle_f1, read, records,
                                 require, sha, paired, calibrate, LABELS, DRAWS)

BASE = "b2c2c20d719a4be676e59e386599cb20a6f8f52e"
CODE = "f196b7e39696f95186aa9dec14258b9576742d49"
SEAL = "06c26f595ae3826e72f799d3ff3df3f7db6587e4"
PLAN = "5be0f1c331408da5133041935242bfa9b0024393b61d973b04a29548586117c2"
LOCK = "014b82b3b040c64d5d658490d49da13209222cf54826ad4ecdbe04b293863ea3"
FOLDS = "business conflict entertainment health politics society".split()
EXT = "FT_ERM EANN_Text MDFEND PlainMoE VREx GroupDRO".split()
MAIN = EXT + "A0 V3_debiased V3_debiased_zero G1 V3_full V3_full_zero".split()
REP = ["FT_ERM", "A0", "G1"]
SEEDS = ["2021", "2022", "2023"]
KEYS = ["macro_f1", "accuracy", "auroc"]
ALL = ["macro_f1", "accuracy", "pooled_macro_f1", "pooled_accuracy", "weighted_fold_f1",
       "auroc", "raw_bce", "bce", "raw_ece", "ece", "real_fpr", "fake_recall",
       "trainable", "active_per_token", "source_domain_f1", "oracle_gap_pp_posthoc"]
TRIOS = ["A0-FT_ERM", "G1-FT_ERM", "G1-A0"]
PAIRS = list(dict.fromkeys([m + "-FT_ERM" for m in MAIN if m != "FT_ERM"] +
                           [a + "-" + b for a in ["G1", "A0", "V3_debiased"] for b in EXT] +
                           ["V3_debiased-A0", "V3_debiased-G1", "V3_debiased-V3_debiased_zero", "G1-A0"]))
RECEIPT = HERE / "training_receipt.json"


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def relative(p):
    return p.relative_to(ROOT).as_posix()


def verify(capture):
    plan = read(HERE / "run_plan.json")
    source = read(HERE / "source_lock.json")
    once = read(HERE / "target_once.lock")
    summary = read(HERE / "completion_summary.json")
    ids = [j["id"] for j in plan["jobs"]]
    require(len(set(ids)) == 72 and ids == once["run_ids"] == list(source["runs"]), "matrix")
    require(plan["execution_code_ref"] == CODE and plan["base_commit"] == BASE, "code")
    require(sha(HERE / "run_plan.json") == source["plan_sha256"] == summary["plan_sha256"] == PLAN, "plan")
    require(sha(HERE / "source_lock.json") == once["source_lock_sha256"] ==
            summary["source_lock_sha256"] == LOCK, "source")
    require(summary["draws"] == DRAWS == 20000 and summary["patterns"] == 64 and
            not summary["adjusted"], "statistics")
    for name, digest in plan["source_hashes"].items():
        require(sha(ROOT / name) == digest, name)
    for name in ("metrics_target_test.json", "predictions_target_test.jsonl"):
        require({p.parent.name for p in HERE.glob("*/" + name)} == set(ids), name)
    files = ["TRAINING_COMPLETE", "gpu_ledger.json", "postprocessing_ledger.json"]
    if capture:
        require(not RECEIPT.exists(), "Refuse to replace receipt")
        logs = {Path(k).stem: read(LOCAL / k) for k in files}
        hashes = {relative(LOCAL / k): sha(LOCAL / k) for k in files}
    else:
        old = read(RECEIPT)
        logs = {Path(k).stem: old[Path(k).stem] for k in files}
        hashes = old["receipt_sha256"]
    marker, gpu, post = logs.values()
    require(marker["status"] == "TRAINING_COMPLETE" and marker["completed"] == ids and
            marker["plan_sha256"] == PLAN and gpu["active"] is None and
            marker["gpu_spent_seconds"] == gpu["charged_seconds"] <= 194400, "training")
    require(post["status"] == "completed" and 0 < post["seconds"] <= post["cap"] == 7200, "eval")
    require([p["run_id"] for p in gpu["phases"]] == ids and
            all(p["status"] == "completed" for p in gpu["phases"]), "training phases")
    times = Counter()
    checks = {}
    for j, phase in zip(plan["jobs"], gpu["phases"], strict=True):
        run = j["id"]
        d = HERE / run
        m = read(d / "run_manifest.json")
        curve = read(d / "learning_curve.json")
        require(m["cfg"] == j["cfg"] and m["identity"]["execution_code_ref"] == CODE and
                m["identity"]["plan_sha256"] == PLAN and m["identity"]["source_hashes"] == plan["source_hashes"]
                and [x["retry_id"] for x in m["attempts"]] == [0], run)
        times[j["cfg"]["cell"]] += phase["seconds"]
        check = {k: m[k] for k in ("best_sha256", "best_epoch", "best_step", "best_kind", "stop_reason",
                                  "optimizer_steps", "exposures", "convergence", "peak_allocated_bytes",
                                  "reload_max_abs_logit_diff", "emb_delta", "base_encoder_max_delta")}
        check.update(epochs=source["runs"][run]["epochs"], retry_id=0, gpu_seconds=phase["seconds"],
                     final_epoch=curve[-1]["epoch"], curve_sha256=sha(d / "learning_curve.json"),
                     last_source_f1=curve[-1]["domain_macro_f1"], best_source_f1=m["source_val"]["domain_macro_f1"],
                     min_curve_bce_epoch=min(curve, key=lambda x: x["bce"])["epoch"],
                     metrics_sha256=sha(d / "metrics_target_test.json"),
                     predictions_sha256=sha(d / "predictions_target_test.jsonl"),
                     fresh_source_row_match=True)
        checks[run] = check
    require(abs(sum(times.values()) + gpu["preflight_seconds"] - gpu["charged_seconds"]) < .001, "time")
    receipt = dict(validation={"pytest": "15 passed, 2026-12-25", "command": "python -m pytest tests/test_finefake_completion.py",
                               "best_sha256_rechecked": 72, "source_files_verified": len(plan["source_hashes"]),
                               "cpu_archive_note": "Initial report rendering stopped before writing outputs because ledger keys retained the .json suffix. Fixed CPU mapping only, no inference repeated."},
                   attempt_id="issue-22", task_revision=1, base_commit=BASE, execution_code_ref=CODE,
                   sealed_plan_commit=SEAL, plan_sha256=PLAN, source_lock_sha256=LOCK,
                   target_once_sha256=sha(HERE / "target_once.lock"),
                   completion_summary_sha256=sha(HERE / "completion_summary.json"),
                   authorization="Issue #22 r1, reports/issue-22/task_contract.md. User resume 2026-12-25 "
                                 "relayed to Codex for English evaluation and LODO archive only.",
                   command="python -m finefake_completion.eval_completion --after-user-resume",
                   receipt_sha256=hashes, **logs, method_training_seconds=dict(times),
                   checkpoint_status="retained_local", checkpoint_path="outputs/issue-22/completion/<run_id>/best.pt",
                   reload_evidence="Sealed target() requires exact fresh source_val rows before any target output. "
                                   "Reload logit difference is the separate training-time manifest check.",
                   checkpoints=checks)
    if not capture:
        receipt["cpu_archive"] = old["cpu_archive"]
        require(receipt["cpu_archive"]["script_sha256"] == sha(Path(__file__)) and
                receipt["cpu_archive"]["dependency_sha256"] == sha(PRIOR / "summarize_bilingual.py"),
                "CPU summary source drift")
        require(receipt == old, "receipt drift")
    return plan, source["runs"], summary, receipt


def check_metrics(got, expected, keys, where):
    for k in keys:
        require(abs(got[k] - expected[k]) < 1e-10, (where, k, got[k], expected[k]))


def fold_scores(y, raw, z):
    pre, final = metrics(raw, y), metrics(z, y)
    return dict(final, n=len(y), raw_bce=pre["bce"], raw_ece=pre["ece"],
                real_fpr=float(np.mean(z[y == 0] >= 0)), fake_recall=float(np.mean(z[y == 1] >= 0)),
                oracle_gap_pp_posthoc=100 * (oracle_f1(z, y) - final["macro_f1"]))


def load_run(d, lock, digest, fold, name, seed):
    run = d.name
    m = read(d / "run_manifest.json")
    test = read(d / "metrics_target_test.json")
    cfg = m["cfg"]
    require(m["status"] == "completed" and m["run_id"] == test["run_id"] == run and
            test["source_lock_sha256"] == digest and m["reload_max_abs_logit_diff"] == 0 and
            m["best_sha256"] == lock["best_sha256"] == test["best_sha256"], run)
    require((cfg["seed"], cfg["split_seed"], cfg["target_domain"], cfg["cell"], cfg["protocol"],
             cfg["batch_size"]) == (int(seed), 2021, fold, name, "finefake_lodo_v1", 32), run)
    require(sha(d / "run_manifest.json") == lock["manifest_sha256"] and
            sha(d / "predictions_source_val.jsonl") == lock["source_predictions_sha256"] ==
            m["source_predictions_sha256"] and
            sha(d / "predictions_target_test.jsonl") == test["predictions_sha256"], run)
    src = records(d / "predictions_source_val.jsonl")
    require(len(src) == m["source_val"]["n"], run)
    fit = calibrate(src, fold, cfg["use_loso_tau"], allow_target=False)
    require(all(lock[k] == v for k, v in fit.items()) and
            all(test["calibration"][k] == fit[k] for k in ("T_src", "tau_src")), run)
    if fit["use_loso_tau"]:
        fit["passed"] = fit["loso_f1"] > fit["zero_f1"] + .0005
        require(fit["passed"] or fit["tau_src"] == 0, run)
    rows = records(d / "predictions_target_test.jsonl")
    require(len(rows) == test["n"] == test["target_split"]["n"] and
            all(r["domain"] == fold and r["split"] == "target_test" for r in rows), run)
    y, raw = column(rows, "label"), column(rows, "logit")
    scaled = raw / fit["T_src"]
    z = scaled - fit["tau_src"]
    require(set(y) == {0, 1} and np.isfinite(z).all() and
            np.array_equal(z, column(rows, "calibrated_logit")) and
            np.array_equal(raw >= 0, column(rows, "raw_prediction")) and
            np.array_equal(z >= 0, column(rows, "prediction")) and
            np.allclose(np.exp(-np.logaddexp(0., -z)), column(rows, "calibrated_p_fake"), rtol=0, atol=1e-14), run)
    params = m["param_counts"]
    active = params.get("active_trainable_including_router")
    if active is None:
        require(name in EXT[1:], run)
        active = params["trainable"]  # Dense parameter proxy, including auxiliary heads.
    info = dict(run_id=run, calibration=fit, source_domain_f1=m["source_val"]["domain_macro_f1"],
                trainable=params["trainable"], active_per_token=active, best_kind=m["best_kind"],
                steps=m["optimizer_steps"], stop=m["stop_reason"], routing_effE=test["routing"].get("effE"),
                execution_code_ref=m["identity"]["execution_code_ref"], manifest_sha256=lock["manifest_sha256"],
                predictions_sha256=test["predictions_sha256"], metrics_sha256=sha(d / "metrics_target_test.json"),
                target_sha256=test["target_split"]["jsonl_sha256"])
    check_metrics(metrics(raw, y), test["calibration"]["raw"], KEYS + ["bce", "ece"], run)
    out = {}
    for zero in ([False, True] if fit["use_loso_tau"] else [False]):
        logits = scaled if zero else z
        scores = fold_scores(y, raw, logits)
        expected = test["calibration"]["tau_zero"] if zero else test
        check_metrics(scores, expected, KEYS + ["bce", "ece", "fake_recall", "real_fpr"], run)
        points = [dict(r, prediction=r["raw_prediction"], calibrated_logit=float(x),
                       calibrated_p_fake=float(np.exp(-np.logaddexp(0., -x))))
                  for r, x in zip(rows, scaled)] if zero else rows
        out[name + ("_zero" if zero else "")] = (points, dict(scores, **info, applied_tau=0 if zero else fit["tau_src"]))
    return out, test["target_split"]


def mean_sd(xs):
    if all(x is None for x in xs):
        return None
    require(len(xs) == 3 and all(x is not None for x in xs), "seed coverage")
    return dict(mean=float(np.mean(xs)), sample_sd=float(np.std(xs, ddof=1)))


def subgroup(rows, moe):
    out = {}
    for field in ("fine_grained_label", "platform"):
        groups = defaultdict(list)
        for r in rows:
            groups[str(r[field])].append(r)
        require(set(groups) == set("012345") if field == "fine_grained_label" else len(groups) == 7, field)
        out[field] = {}
        for key, subset in sorted(groups.items()):
            y, p = column(subset, "label"), column(subset, "prediction")
            if field == "fine_grained_label":
                require(np.all(y == int(key != "0")), key)
            out[field][key] = dict(n=len(y), real=int(sum(y == 0)), fake=int(sum(y == 1)),
                                   accuracy=float(np.mean(y == p)),
                                   real_recall=float(np.mean(p[y == 0] == 0)) if 0 in y else None,
                                   fake_recall=float(np.mean(p[y == 1] == 1)) if 1 in y else None,
                                   doc_effE=float(column(subset, "effE").mean()) if moe else None)
    return out


def ensemble(parts):
    y = column(parts[0], "label")
    raw = np.mean([np.exp(-np.logaddexp(0., -column(p, "logit"))) for p in parts], axis=0)
    cal = np.mean([column(p, "calibrated_p_fake") for p in parts], axis=0)

    def logit(p):
        return np.log(np.maximum(p, 1e-15)) - np.log(np.maximum(1 - p, 1e-15))

    z = logit(cal)
    rows = [dict(sample_id=r["sample_id"], domain=r["domain"], label=r["label"], prediction=int(p >= .5),
                 calibrated_logit=float(x), calibrated_p_fake=float(p), fine_grained_label=r["fine_grained_label"],
                 platform=r["platform"]) for r, p, x in zip(parts[0], cal, z, strict=True)]
    return rows, fold_scores(y, logit(raw), z)


def assemble(plan, locks, official):
    data = {s: {f: {} for f in FOLDS} for s in SEEDS + ["ensemble"]}
    folds = {s: {f: {} for f in FOLDS} for s in data}
    old_lock = sha(PRIOR / "source_lock.json")
    old_entries = read(PRIOR / "source_lock.json")["runs"]
    seen = set()
    for fold in FOLDS:
        jobs = [(HERE / j["id"], locks[j["id"]], LOCK, j["cfg"]["cell"], str(j["cfg"]["seed"]))
                for j in plan["jobs"] if j["cfg"]["target_domain"] == fold]
        for method, ref in plan["controls"][fold].items():
            d = ROOT / ref["directory"] / ref["id"]
            require(ref["source_lock_sha256"] == old_lock and sha(d / "metrics_target_test.json") ==
                    ref["metrics_sha256"] and sha(d / "predictions_target_test.jsonl") == ref["predictions_sha256"], d)
            jobs.append((d, old_entries[d.name], old_lock, method, "2021"))
        require(len(jobs) == 16, fold)
        reference = None
        for d, entry, digest, m, s in jobs:
            cells, split = load_run(d, entry, digest, fold, m, s)
            for name, (rows, stats) in cells.items():
                keys = [(r["sample_id"], r["label"], r["fine_grained_label"], r["platform"]) for r in rows]
                if reference is None:
                    reference = keys, split
                    ids = {k[0] for k in keys}
                    require(len(ids) == len(keys) and not seen.intersection(ids), fold)
                    seen.update(ids)
                require((keys, split) == reference and name not in data[s][fold], d)
                data[s][fold][name] = rows
                folds[s][fold][name] = stats
        for m in REP:
            rows, scores = ensemble([data[s][fold][m] for s in SEEDS])
            data["ensemble"][fold][m] = rows
            folds["ensemble"][fold][m] = scores
    require(len(seen) == 15283, "document count")
    tables, groups, routing = {}, {}, {}
    for s in data:
        methods = MAIN if s == "2021" else REP
        tables[s], groups[s] = {}, {}
        for m in methods:
            fs = [folds[s][f][m] for f in FOLDS]
            rows = [r for f in FOLDS for r in data[s][f][m]]
            if s != "ensemble":
                result = aggregate(fs, rows)
                groups[s][m] = subgroup(rows, m == "G1")
                if m == "G1":
                    gates = column(rows, "moe_gates")
                    eff = np.exp(-(gates * np.log(np.maximum(gates, 1e-12))).sum(1))
                    require(gates.shape == (15283, 4) and np.allclose(gates.sum(1), 1, atol=1e-5) and
                            np.allclose(eff, column(rows, "effE")), s)
                    routing[s] = dict(doc_mean=float(eff.mean()),
                                      module_fold_mean=float(column(fs, "routing_effE").mean()),
                                      by_fold={f: dict(module=folds[s][f][m]["routing_effE"],
                                                       doc=float(column(data[s][f][m], "effE").mean())) for f in FOLDS})
            else:
                result = {k: float(column(fs, k).mean()) for k in ALL if k in fs[0]}
                pooled = metrics(column(rows, "calibrated_logit"), column(rows, "label"))
                result.update(n=len(rows), pooled_macro_f1=pooled["macro_f1"], pooled_accuracy=pooled["accuracy"],
                              weighted_fold_f1=float(np.average(column(fs, "macro_f1"), weights=column(fs, "n"))))
            tables[s][m] = result
            if not m.endswith("_zero"):
                expected = (official["calibrated_probability_ensemble"] if s == "ensemble" else
                            official["main_2021"] if s == "2021" else official["per_seed"][s])[m]
                check_metrics(result, expected["equal_domain"], expected["equal_domain"].keys(), (s, m))
                for f in FOLDS:
                    check_metrics(folds[s][f][m], expected["folds"][f], expected["folds"][f].keys(), (s, m, f))
    previous = read(PRIOR / "bilingual_summary.json")["finefake"]["aggregate"]
    for m, row in previous.items():
        check_metrics(tables["2021"][m], row, ALL, m)
    stability = {}
    for m in REP:
        def summarize(rows, fields):
            return {k: mean_sd([row[k] for row in rows]) for k in fields}
        avg = summarize([tables[s][m] for s in SEEDS], ALL)
        for k, v in official["three_seed"][m].items():
            check_metrics(avg[k], v, v.keys(), m)
        by_fold = {f: summarize([folds[s][f][m] for s in SEEDS], [k for k in ALL if k in folds["2021"][f][m]])
                   for f in FOLDS}
        sub = {}
        for field, items in groups["2021"][m].items():
            sub[field] = {}
            for label, item in items.items():
                xs = [groups[s][m][field][label] for s in SEEDS]
                sub[field][label] = dict(**{k: item[k] for k in ("n", "real", "fake")},
                                          **summarize(xs, ["accuracy", "real_recall", "fake_recall", "doc_effE"]))
        stability[m] = dict(aggregate=avg, folds=by_fold, subgroups=sub)
    return data, dict(aggregate=tables, folds=folds, subgroups=groups, G1_effE=routing, three_seed=stability)


def sign_test(d):
    flips = np.array(list(product([-1, 1], repeat=len(d)))) @ d
    return float(np.mean(abs(flips) >= abs(d.sum()) - 1e-10))


def win_counts(d):
    return [int((d > 1e-10).sum()), int((abs(d) <= 1e-10).sum()), int((d < -1e-10).sum())]


def inference(d, samples):
    return dict(delta_pp=float(d.mean()), fold_delta_pp=dict(zip(FOLDS, d.tolist())),
                bootstrap_ci95_pp=np.quantile(samples, [.025, .975]).tolist(),
                bootstrap_p_two_sided=float(min(1, 2 * min(np.mean(samples <= 0), np.mean(samples >= 0)))),
                exact_p_two_sided=sign_test(d), wins_ties_losses=win_counts(d))


def rank_index(y, z):
    # Each positive beats all lower-scored negatives and half the tied negatives.
    pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
    neg = neg[z[neg].argsort()]
    return pos, neg, np.searchsorted(z[neg], z[pos], "left"), np.searchsorted(z[neg], z[pos], "right")


def resample(data):
    """One multinomial sample of document IDs shared by all methods and seeds per draw/fold."""
    rng = np.random.default_rng(2021)
    groups = [(s, m) for s, fs in data.items() for m in fs[FOLDS[0]]]
    scores = {key: np.zeros((DRAWS, 3)) for key in groups}
    for f in FOLDS:
        y = column(data["2021"][f]["G1"], "label")
        n = len(y)
        indices = {}
        for s, m in groups:
            rows = data[s][f][m]
            pred = column(rows, "prediction")
            indices[s, m] = (np.flatnonzero((y == 1) & (pred == 1)), np.flatnonzero((y == 0) & (pred == 0)),
                             rank_index(y, column(rows, "calibrated_logit")))
        for i in range(0, DRAWS, 250):
            w = rng.multinomial(n, np.full(n, 1 / n), size=250).astype(np.int32).T.copy()
            positives = w[y == 1].sum(0)
            denom = positives * (n - positives)
            require(np.all(denom > 0), f)
            for key, (tp_ix, tn_ix, (pos, neg, lo, hi)) in indices.items():
                tp, tn = w[tp_ix].sum(0), w[tn_ix].sum(0)
                err = n - tp - tn
                f1 = tp / np.maximum(2 * tp + err, 1) + tn / np.maximum(2 * tn + err, 1)
                counts = np.empty((len(neg) + 1, 250), dtype=np.int32)
                counts[0] = 0
                np.cumsum(w[neg], axis=0, dtype=np.int32, out=counts[1:])
                auc = ((counts[lo] + counts[hi]) * w[pos]).sum(0) / (2 * denom)
                scores[key][i:i+250] += np.column_stack([f1, (tn + tp) / n, auc]) * (100 / len(FOLDS))
        print("Paired resampling complete", f, flush=True)
    return scores


def comparisons(data, folds, official):
    draws = resample(data)
    results = {}
    for s in data:
        results[s] = {}
        for pair in PAIRS if s == "2021" else TRIOS:
            a, b = pair.split("-")
            # Preserve the exact sealed joint-count RNG stream for decision metrics.
            stats = paired(data[s], a, b)
            if pair in official["contrasts"].get(s, {}):
                require(stats == official["contrasts"][s][pair], (s, pair))
            for i, k in enumerate(KEYS):
                d = np.array([100 * (folds[s][f][a][k] - folds[s][f][b][k]) for f in FOLDS])
                if k == "auroc":
                    stats[k] = inference(d, draws[s, a][:, i] - draws[s, b][:, i])
                else:
                    require(abs(d.mean() - stats[k]["delta_pp"]) < 1e-10, pair)
                    stats[k]["wins_ties_losses"] = win_counts(d)
            results[s][pair] = stats
    results["seed_mean"] = {}
    for pair in TRIOS:
        a, b = pair.split("-")
        mean_draws = np.mean([draws[s, a] - draws[s, b] for s in SEEDS], axis=0)
        stats = {}
        for i, k in enumerate(KEYS):
            parts = [results[s][pair][k] for s in SEEDS]
            d = np.mean([[x["fold_delta_pp"][f] for f in FOLDS] for x in parts], axis=0)
            ds = np.array([x["delta_pp"] for x in parts])
            stats[k] = dict(inference(d, mean_draws[:, i]), seed_delta_pp=dict(zip(SEEDS, ds.tolist())),
                            seed_sd_pp=float(ds.std(ddof=1)), seed_exact_p_two_sided=sign_test(ds),
                            seed_wins_ties_losses=win_counts(ds))
        results["seed_mean"][pair] = stats
    return results


def history():
    """Index observed Weibo21 LODO runs. Never average an incomplete track as nine folds."""
    groups = defaultdict(dict)
    archive = REPORTS / "finetune_fulltext_20261113/completed_records_20261117"
    index = archive / "INDEX.csv"
    hashes = {x["archive"]: x["sha256"] for x in read(archive / "manifest.json")["files"]}

    def insert(stage, name, cfg, path, result, ref):
        target = cfg["target_domain"]
        cells = groups[stage, name, cfg["seed"]]
        require(target not in cells and cfg["protocol"] == "weibo21_lodo_v1", path)
        cells[target] = dict(path=relative(path), sha256=sha(path), execution_code_ref=ref,
                             batch_size=cfg["batch_size"], n=result["n"],
                             recipe={k: cfg[k] for k in ("profile", "split_seed", "sampler", "dropout", "lora_dropout",
                                     "compute_dtype", "use_bf16", "max_epochs", "epochs", "patience",
                                     "unfreeze_top_layers", "encoder_token_budget") if k in cfg},
                             **{k: result[k] for k in KEYS})

    with index.open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            if r["protocol"] != "weibo21_lodo_v1":
                continue
            p = archive / r["result_path"]
            manifest = p.parent / "run_manifest.json"
            for f in (p, manifest):
                require(sha(f) == hashes[f.relative_to(archive).as_posix()], f)
            record, m = read(p), read(manifest)
            cfg, result = m["cfg"], record["target_metrics"]
            require(m["identity"] == record["training"]["identity"] and record["profile"] == cfg["profile"]
                    and record["model"] == r["model"] and cfg["target_domain"] == r["target"] and
                    cfg["batch_size"] == int(r["batch_size"]) and cfg["seed"] == int(r["seed"]), p)
            check_metrics(result, {k: float(r[k]) for k in KEYS[:2]}, KEYS[:2], p)
            name = r["model"] + ("/" + r["ablation"] if r["ablation"] != "full" else "")
            insert(r["track"], name, cfg, p, result, None)
    stages = ["issue-10", "issue-10/stage1", "issue-10/stage15", "issue-10/stage2a",
              "issue-10/stage2b", "issue-10/stage2c", "issue-15/stage_a", "issue-19/bilingual"]
    for stage in stages:
        for p in sorted((REPORTS / stage).glob("*weibo21*/metrics_target_test.json")):
            m, t = read(p.parent / "run_manifest.json"), read(p)
            cfg = m["cfg"]
            require(m["status"] == "completed" and m["run_id"] == t["run_id"] == p.parent.name, p)
            if "predictions_sha256" in t:
                require(sha(p.parent / "predictions_target_test.jsonl") == t["predictions_sha256"], p)
            ref = m["identity"]["execution_code_ref"]
            insert(stage, cfg["cell"], cfg, p, t.get("target_metrics", t), ref)
            if stage == "issue-19/bilingual" and cfg["use_loso_tau"]:
                insert(stage, cfg["cell"] + "_zero", cfg, p, t["calibration"]["tau_zero"], ref)
    rows = []
    prior = read(PRIOR / "bilingual_summary.json")["weibo21"]["aggregate"]
    for (stage, name, seed), cells in groups.items():
        avg = None
        if len(cells) == 9:
            require(sum(x["n"] for x in cells.values()) == 8713, (stage, name))
            avg = {k: float(np.mean([x[k] for x in cells.values()])) for k in KEYS}
            if name in prior and seed == 2021:
                check_metrics(avg, prior[name], KEYS, name)
        rows.append(dict(stage=stage, model=name, seed=seed, folds=cells,
                         batches=dict(Counter(str(x["batch_size"]) for x in cells.values())), equal_domain=avg))
    conf = read(REPORTS / "issue-10/stage2c/confirmation.json")
    g1 = [r["equal_domain"] for r in rows if r["model"] == "G1"]
    for k in KEYS:
        result = mean_sd([r[k] for r in g1])
        expected = conf["single_model"]["domain_equal"][k]
        require(abs(result["mean"] - expected["mean"]) < 1e-10 and
                abs(result["sample_sd"] - expected["sd"]) < 1e-10, k)
    frozen = read(REPORTS / "issue-10/stage2b/stage2b_results.json")["means"]["frozen_cirm_fnd"]
    mixed = [x for r in rows if r["model"] == "cirm_fnd" and r["seed"] == 2021 for x in r["folds"].items()]
    require(len(mixed) == len(dict(mixed)) == 9 and sum(v["n"] for _, v in mixed) == 8713, "mixed CIRM")
    combined = {k: float(np.mean([v[k] for _, v in mixed])) for k in KEYS}
    return dict(frozen_reference=frozen, mixed_fulltext_cirm=combined, snapshot_commit=BASE, protocol="weibo21_lodo_v1", index=relative(index),
                index_sha256=sha(index), rows=rows, G1_single=conf["single_model"]["domain_equal"],
                G1_raw_ensemble=conf["ensemble_aggregate"]["domain_equal"],
                finefake_prior="reports/issue-19/bilingual/bilingual_summary.json",
                finefake_current="reports/issue-22/completion/completion_summary.json",
                finefake_protocol="finefake_lodo_v1", finefake_rows="aggregate", finefake_n=15283)


def fmt(v, k="rate"):
    if v is None:
        return "—"
    if isinstance(v, dict):
        return fmt(v["mean"], k) + " ± " + fmt(v["sample_sd"], k)
    if k in ("trainable", "active_per_token"):
        return f"{v:,.0f}"
    if k in ("bce", "raw_bce"):
        return f"{v:.5f}"
    return f"{v:.3f}" if k in ("effE", "oracle_gap_pp_posthoc") else f"{100*v:.3f}"


def table(lines, heading, headers, rows):
    lines.extend(["### " + heading, "", "| " + " | ".join(headers) + " |",
                  "|" + "---|" + "---:|" * (len(headers) - 1)])
    lines.extend("| " + " | ".join(map(str, r)) + " |" for r in rows)
    lines.append("")


def model_table(lines, title, rows, ensemble_only=False):
    names = ["Domain F1", "Acc", "Pooled F1", "Pooled Acc", "Weighted fold F1", "AUROC",
             "Raw BCE", "Cal BCE", "Raw ECE", "Cal ECE", "Real FPR", "Fake recall", "Trainable",
             "Active/token", "Source F1", "Post-hoc oracle gap (pp)"]
    keys = [k for k in ALL if not ensemble_only or k not in ALL[12:15]]
    table(lines, title, ["Model"] + [names[ALL.index(k)] for k in keys],
          [[m] + [fmt(x[k], k) for k in keys] for m, x in rows])


def historical_tables(lines, h):
    lines.extend(["## 双语留一域索引 · Bilingual LODO ledger", "",
                  "中文 Weibo21 · weibo21_lodo_v1 · 9 folds · 8,713 documents. "
                  "英文 FineFake · finefake_lodo_v1 · 6 folds · 15,283 documents. "
                  "Both use text and independent encoder windows. Language, labels, encoder, topics and recipes differ. "
                  "两库分列，不合并样本或跨库排名。下表只对同一轨道的完整九折计算域等权均值。", "",
                  "Historical evidence snapshot on origin/main at " + BASE + ". "
                  "The snapshot locates archived evidence. Each available execution SHA and run path is recorded in "
                  "lodo_archive_summary.json → bilingual → rows → folds. Early full-text records have manifest identities "
                  "and file hashes without an inferred execution commit. No historical checkpoints were loaded.", ""])
    for complete, title in [(True, "Weibo21 · 完整九折 / complete nine-fold records (%)"),
                            (False, "Weibo21 · 部分折 / partial coverage, no nine-fold estimate")]:
        rows = []
        for r in h["rows"]:
            a = r["equal_domain"]
            if (a is not None) != complete:
                continue
            batch = " + ".join(f"B{k} × {v}" for k, v in r["batches"].items())
            rows.append([r["stage"], r["model"], r["seed"], batch] +
                        ([fmt(a[k]) for k in KEYS] if complete else [", ".join(sorted(r["folds"]))]))
        table(lines, title, ["Track / stage", "Cell", "Seed", "Batch × folds"] +
              (["F1", "Acc", "AUROC"] if complete else ["Observed targets"]), rows)
    table(lines, "Separate historical CIRM references · seed 2021 (%)",
          ["Track", "F1", "Acc", "AUROC"],
          [["Frozen / truncated · #10 Stage 2B reference"] + [fmt(h["frozen_reference"]["domain_equal"][k]) for k in KEYS],
           ["Full text · mixed B32 × 2 + B256 × 7"] + [fmt(h["mixed_fulltext_cirm"][k]) for k in KEYS]])
    lines.extend(["The mixed row is a descriptive reconstruction from two disjoint sets of targets. "
                  "Its nine folds do not share one batch recipe. Freezing, length, precision and training also differ. "
                  "No single-factor interpretation or matched rerun is implied.", ""])
    table(lines, "Weibo21 · G1 · Stage 2B / 2C (%)", ["Estimator", "F1", "Acc", "AUROC"],
          [["Single model · 2021–23"] + [fmt(h["G1_single"][k]["mean"]) + " ± " +
                                           fmt(h["G1_single"][k]["sd"]) for k in KEYS],
           ["Raw probability ensemble"] + [fmt(h["G1_raw_ensemble"][k]) for k in KEYS]])
    lines.extend([
        "证据路径 / evidence paths at the snapshot", "",
        "- " + h["index"] + " and adjacent manifest.json. Checked each indexed LODO result and run manifest. "
        "Excluded seen-domain and En-3 jobs. ERM, TextCNN, BiGRU, VREx and GroupDRO mix disasters B32 with eight "
        "B128 folds under finetune_fulltext_baseline_autotuned_v1. The index track remains finetune_fulltext_v1. "
        "The original CIRM full rows span two tracks and are left separate. No complete MDFEND row in that index.",
        "- reports/issue-10/{stage0_results.json,stage1/stage1_results.json,stage15/stage15_results.json}. "
        "Early coverage only. M0 also referenced two S0_plain folds. No duplicate runs added.",
        "- reports/issue-10/{stage2a/stage2a_results.json,stage2b/stage2b_results.json,stage2c/confirmation.json}. "
        "Final uses B128. G1/G2 use B32. Source-selected G2 remains G_star. G1 in 2C reuses the nine 2B seed-2021 runs. "
        "The raw ensemble and the single-model average are different estimands.",
        "- reports/issue-15/stage_a/stage_a_summary.json covers B32 A0–A3. "
        "reports/issue-19/bilingual/bilingual_summary.json adds Weibo21 V3 cells, reuses A0–A3/G1, and supplies "
        "the 24 FineFake controls. The zero-shift rows reuse identical logits.",
        "- FineFake 见主表及 reports/issue-22/completion/{run_plan.json,source_lock.json,completion_summary.json}. "
        "The #22 plan is pinned at " + SEAL + ". The Issue #22 receipt pins the results commit. "
        "B32 全文微调基线与自然采样对照的采样、优化和选模配方不同。仅 FT_ERM、A0、G1 各有三个训练种子。", ""])


def render(result, receipt):
    a, folds, stability = result["aggregate"], result["folds"], result["three_seed"]
    post = receipt["postprocessing_ledger"]
    g = receipt["gpu_ledger"]
    checks = receipt["checkpoints"]
    extra = [run for run, c in checks.items() if c["stop_reason"] != "early_stopped"]
    diagnostics = [c["convergence"] for c in checks.values() if c["convergence"] is not None]
    lines = ["# FineFake 六折留一域终评 · Issue #22 · revision 1", "",
             "2026-12-25 · M5 · Exploratory archive · Draft PR #23 · no promotion", "",
             "用户唤起后仅归档留一域评测。72 项新训练与 #19 的 24 项只读复用合计 96 个不同模型。"
             "主表为十种方法和两个零偏移诊断，三种子表的 54 项与主表共享 18 项。目标域此前已观察，"
             "跨种子结果仅描述同一划分下的训练波动。", "",
             "## 1 · Main table / 英文主表", "",
             "finefake_lodo_v1 · B32 · train/split 2021 · 15,283 unique targets. "
             "Primary outcome is the unweighted mean of six binary Macro-F1 scores. Rates in %, BCE in nats, "
             "gaps in percentage points (pp). Pooled scores merge decisions first. Weighted F1 averages fold F1 by n. "
             "Other rates and losses give each fold one vote. Real = 0, fake = 1.", ""]
    model_table(lines, "Seed 2021 · 10 methods + 2 fixed-logit diagnostics", a["2021"].items())
    lines.extend(["Calibration uses source validation only, z/T_src − τ_src ≥ 0. ECE uses ten equal-width bins. "
                  "Source F1 is unshifted validation domain Macro-F1. Zero rows remove only τ. "
                  "Post-hoc oracle gap is the fold mean of best possible F1 over distinct score cuts minus locked F1. "
                  "Ties stay together. No target threshold is stored or applied.", "",
                  "Active/token is a trainable-parameter proxy including shared weights and routers. "
                  "For the five dense external models we use total trainable parameters, including training-only heads, "
                  "as an upper bound. This does not measure FLOPs. G1 counts the active Top-2 FFN experts.", ""])
    for k in KEYS:
        table(lines, k + " (%) · held-out domains", ["Domain", "n"] + MAIN,
              [[f, folds["2021"][f]["G1"]["n"]] + [fmt(folds["2021"][f][m][k]) for m in MAIN] for f in FOLDS])
    lines.extend(["### V3_debiased · LOSO-Cal 安全门", "",
                  "Pass only if held-source mean F1 exceeds source zero-shift F1 by more than 0.050 pp. "
                  "The sealed 121-point grid uses a 0.01τ² penalty. Passing permits a final fit on all sources. "
                  "The held-out target delta is reported only after locking.", ""])
    audit = []
    for f in FOLDS:
        v = folds["2021"][f]["V3_debiased"]
        c = v["calibration"]
        z = folds["2021"][f]["V3_debiased_zero"]
        audit.append([f, f'{c["T_src"]:.5f}', fmt(c["zero_f1"]), fmt(c["loso_f1"]),
                      f'{100*(c["loso_f1"]-c["zero_f1"]):+.3f}', c["passed"], f'{c["tau_src"]:.2f}',
                      fmt(z["macro_f1"]), fmt(v["macro_f1"]), f'{100*(v["macro_f1"]-z["macro_f1"]):+.3f}'])
    table(lines, "Source gate and locked outcomes", ["Fold", "T", "Source zero %", "LOSO %", "Δ pp",
          "Gate", "τ", "Target zero %", "Locked %", "Δ pp"], audit)
    lines.extend(["## 2 · 三种子复核 / Fixed-split stability", "",
                  "Seeds 2021, 2022, 2023 · split_seed 2021 · 3 × 6 × 3 = 54 runs. "
                  "Each single-model estimate is computed within seed first. SD uses ddof=1 across the three seeds. "
                  "The 18 seed-2021 controls come from #19.", ""])
    model_table(lines, "Single models · mean ± sample SD", [(m, stability[m]["aggregate"]) for m in REP])
    model_table(lines, "Single models · individual seeds", [(m + " " + s, a[s][m]) for m in REP for s in SEEDS])
    table(lines, "Per-fold mean ± sample SD (%)", ["Fold"] + [m + " " + k for m in REP for k in KEYS],
          [[f] + [fmt(stability[m]["folds"][f][k]) for m in REP for k in KEYS] for f in FOLDS])
    model_table(lines, "Separate reference · 3-seed calibrated-probability ensemble", a["ensemble"].items(), True)
    lines.extend(["Per document, average the three calibrated fake probabilities, then classify at 0.5. "
                  "Raw loss and ECE columns use the corresponding raw probability average. "
                  "No ensemble source fit or single-model parameter count is assigned.", "",
                  "## 3 · 配对差值 / Paired contrasts", "",
                  "Left minus right, equal domains, pp. Conditional percentile 95% intervals use 20,000 paired "
                  "within-fold document resamples with replacement (NumPy seed 2021). F1/Acc use joint label/decision "
                  "counts as in the sealed evaluator. AUROC uses empirical document counts with half credit for ties. "
                  "Mean-of-seed differences use the same document multiplicities across all seeds. "
                  "Exact two-sided p enumerates all 64 fold sign patterns under sign symmetry. W/T/L counts folds "
                  "with tolerance 1e−10 pp. All comparisons are exploratory and unadjusted. Training sets overlap, "
                  "so fold exchangeability is a working assumption. Intervals condition on observed models and domains. "
                  "They exclude uncertainty from new training runs or new domains.", ""])
    for s, pairs in result["contrasts"].items():
        rows = []
        for name, stats in pairs.items():
            for k, t in stats.items():
                lo, hi = t["bootstrap_ci95_pp"]
                rows.append([name, k, f'{t["delta_pp"]:+.3f}', f"[{lo:+.3f}, {hi:+.3f}]",
                             f'{t["exact_p_two_sided"]:.6f}', "/".join(map(str, t["wins_ties_losses"]))])
        table(lines, s + " · paired fold differences", ["Pair", "Metric", "Δ pp", "95% CI", "Exact p", "W/T/L"], rows)
    rows = []
    for pair, stats in result["contrasts"]["seed_mean"].items():
        for k, t in stats.items():
            rows.append([pair, k] + [f'{t["seed_delta_pp"][s]:+.3f}' for s in SEEDS] +
                        [f'{t["delta_pp"]:+.3f} ± {t["seed_sd_pp"]:.3f}', f'{t["seed_exact_p_two_sided"]:.3f}',
                         "/".join(map(str, t["seed_wins_ties_losses"]))])
    table(lines, "Paired training seeds · n=3, eight sign patterns, minimum two-sided p=0.25",
          ["Pair", "Metric"] + SEEDS + ["Mean ± SD (pp)", "Exact p", "Seed W/T/L"], rows)
    lines.extend(["## 4 · 造假策略与平台 / Pooled target subgroups", "",
                  "Accuracy within each group, pooling documents across folds. Label 0 measures specificity. "
                  "Labels 1–5 measure recall within each fake type. Platform class counts matter because prevalences differ. "
                  "All splits and methods have identical document IDs, labels and platforms. No causal or image-input "
                  "claim follows from a fabrication category. Dashes indicate an absent class.", ""])
    groups = result["subgroups"]["2021"]
    for field in ("fine_grained_label", "platform"):
        rows, means = [], []
        for label, item in groups["FT_ERM"][field].items():
            name = label + " " + LABELS[int(label)] if field == "fine_grained_label" else label
            base = [name, item["n"], item["real"], item["fake"]]
            rows.append(base + [fmt(groups[m][field][label]["accuracy"]) for m in MAIN])
            for m in REP:
                v = stability[m]["subgroups"][field][label]
                means.append([m] + base + [fmt(v[k]) for k in ("accuracy", "real_recall", "fake_recall")] +
                             [fmt(v["doc_effE"], "effE")])
        cols = [field, "n", "Real", "Fake"]
        table(lines, field + " · 2021 accuracy (%)", cols + MAIN, rows)
        table(lines, field + " · mean ± sample SD", ["Model"] + cols +
              ["Acc %", "Real recall %", "Fake recall %", "G1 doc effE"], means)
    routing = result["G1_effE"]
    for key in ("doc", "module"):
        agg = "doc_mean" if key == "doc" else "module_fold_mean"
        vals = [[routing[s]["by_fold"][f][key] for f in FOLDS] + [routing[s][agg]] for s in SEEDS]
        table(lines, "G1 target effE · " + key, ["Seed"] + FOLDS + [agg],
              [[s] + [fmt(x, "effE") for x in row] for s, row in zip(SEEDS, vals)] +
              [["Mean ± SD"] + [fmt(mean_sd(col), "effE") for col in zip(*vals)]])
    lines.extend(["Document effE is exp(entropy) of each document's four mean gate weights, pooled by item. "
                  "Module effE uses the archived per-module summary then averages folds equally. "
                  "Neither identifies domain-agnostic reasoning specialization.", ""])
    historical_tables(lines, result["bilingual"])
    lines.extend(["## 5 · 执行核验 / Execution receipt", "",
                  f"Training including preflight {g['charged_seconds']:.2f}/194400 s, preflight {g['preflight_seconds']:.2f} s. "
                  f"One-shot evaluation {post['seconds']:.2f}/7200 s, {post['started_at']} to {post['ended_at']}. "
                  "72/72 completed, zero retries. All source locks preceded the exclusive target claim. "
                  "Fresh reload reproduced every source row for each run before target access. "
                  "No additional inference in the CPU archive.", "",
                  f"Early stops {72-len(extra)}/72. Other stops " + ", ".join(extra) + " (epoch cap). "
                  f"Of {len(diagnostics)} runs reporting C1–C4, "
                  f"{sum(all(c[k] for k in ('C1','C2','C3')) for c in diagnostics)} passed C1–C3 and "
                  f"{sum(c['C4'] for c in diagnostics)} met the descriptive C4 range. "
                  "Five external baselines have no such flags. Their epoch, step, loss and stop records remain available. "
                  "Reaching a cap does not certify convergence.", ""])
    train = []
    for m, seconds in receipt["method_training_seconds"].items():
        selected = [c for run, c in checks.items() if "_" + m + "_s" in run]
        steps = [c["optimizer_steps"] for c in selected]
        train.append([m, len(steps), f"{seconds:.2f}", min(steps), max(steps),
                      ", ".join(f"{k} × {v}" for k, v in Counter(c["best_kind"] for c in selected).items())])
    table(lines, "New runs only · GPU ledger durations exclude preflight", ["Method", "Runs", "Seconds", "Min updates",
          "Max updates", "Source selection"], train)
    lines.extend(["RoBERTa-base · BF16 · independent full-text windows · cap/patience 16/5. "
                  "EANN_Text, MDFEND, PlainMoE, VREx and GroupDRO balance all five sources, use 2048-token microbatches "
                  "and select one epoch. MDFEND uses mean source embedding on unseen domains. "
                  "Other rows use natural sampling, 2048 tokens for FT_ERM/G1 and 4096 for A0/V3, head dropout 0.1 and LoRA dropout 0.1 where "
                  "applicable, with source-selected single or top-3/5 soup. FT_ERM updates the encoder. "
                  "Adapter models freeze the base. Recipe differences preclude attributing gaps to a single component. "
                  "Source domain F1, then lower BCE, determines selection.", "",
                  "Rebuild on CPU from the checkout with python reports/issue-22/completion/summarize_completion.py. "
                  "The script verifies the plan, source lock, exclusive claim, source fits, predictions and sealed "
                  "summary. The initial --capture-receipt used only local JSON ledgers. All best.pt files remain local. "
                  "The Git archive contains hashes and run evidence, excluding checkpoints and raw news.", "",
                  "Execution " + CODE, "", "Sealed plan " + SEAL, "", "Plan SHA-256 " + PLAN,
                  "", "Source lock SHA-256 " + LOCK, ""])
    return "\n".join(lines)


def round_note(r, receipt):
    agg, stability = r["aggregate"], r["three_seed"]
    contrasts = r["contrasts"]["seed_mean"]
    path = "../../../reports/issue-22/completion/"
    doc = ["# 2026-12-25 · Issue #22 · FineFake 六折统计归档", "",
           "修订 1，M5。用户在训练结束后要求继续英文终评并只做留一域统计归档，"
           "由上级会话转述。沿用 [工程书](../../../reports/issue-22/task_contract.md) 和 "
           "[启动回执](" + path + "launch_receipt.json)。保留 Draft PR #23、开放的 Issue #22 与原 champion。"
           "本轮不合并、不晋升、不新增实验。", "",
           "## 主要观测", "",
           "FineFake 六折共 15,283 条，split_seed=2021，B32。百分数均按目标域等权，主指标为 Macro-F1。"
           "2021 的 FT_ERM、A0、G1、V3_full 来自 #19。其余 36 项单种子运行与 36 项复核运行来自 #22。"
           "两条 zero 行只去掉源阈值偏移，不计作独立实验。", ""]
    table(doc, "2021 · 六折域等权（%）", ["方法", "Macro-F1", "Accuracy", "AUROC"],
          [[m] + [fmt(x[k]) for k in KEYS] for m, x in agg["2021"].items()])
    table(doc, "三个训练种子（2021–2023）", ["单模型", "F1 均值 ± 样本 SD", "Acc", "AUROC", "另列集成 F1"],
          [[m] + [fmt(stability[m]["aggregate"][k]) for k in KEYS] + [fmt(agg["ensemble"][m]["macro_f1"])] for m in REP])
    table(doc, "单模型配对差（百分点）", ["左减右", "指标", "均值 ± SD", "折胜/平/负", "折精确 p", "种子胜/平/负"],
          [[pair, k, f'{x["delta_pp"]:+.3f} ± {x["seed_sd_pp"]:.3f}', "/".join(map(str, x["wins_ties_losses"])),
            f'{x["exact_p_two_sided"]:.6f}', "/".join(map(str, x["seed_wins_ties_losses"]))]
           for pair, rows in contrasts.items() for k, x in rows.items()])
    gate = [r["folds"]["2021"][f]["V3_debiased"]["calibration"] for f in FOLDS]
    doc.extend([f'V3_debiased 的 LOSO-Cal 门禁通过 {sum(c["passed"] for c in gate)}/6 折，'
                f'最终非零偏移 {sum(c["tau_src"] != 0 for c in gate)}/6 折。'
                "主表按已锁定的源验证决策报告。目标最优阈值差只作事后诊断。", "",
                "样本区间基于折内配对重采样 20,000 次，随机种子 2021。折级双侧检验枚举 64 种符号，"
                "种子级枚举 8 种，未作多重校正。训练集跨折重叠，已观察目标不能充当独立重复。"
                "不能将配方差异归因于单个组件，也不能从 effE 推断专家语义分工。", "",
                "## 执行与核验", "",
                f'- 训练含预检 {receipt["gpu_ledger"]["charged_seconds"]:.2f}/194400 秒，72/72 完成，0 重试。'
                "71 项早停，entertainment 的 MDFEND 达到 16 轮上限。外部五基线未记录 C1–C4，保留学习曲线与停训原因。",
                f'- 后处理 {receipt["postprocessing_ledger"]["seconds"]:.2f}/7200 秒。执行命令 '
                "python -m finefake_completion.eval_completion --after-user-resume。全部 72 份源拟合锁定后排他认领一次目标评测，"
                "逐项新鲜重载并逐行核对 source_val 通过后才生成目标预测。72 份 best.pt 留在本机，Git 仅保存哈希和轻量证据。",
                "- 执行 " + CODE + "，封存计划 " + SEAL + "，旧档快照 " + BASE + "。",
                "- 计划 SHA-256 " + PLAN + "，源锁 SHA-256 " + LOCK + "。",
                "- [完整双语索引、逐折矩阵、区间、造假类别与平台表](" + path + "completion_summary.md)，"
                "[机器可读结果](" + path + "lodo_archive_summary.json)，[CPU 复算脚本](" + path + "summarize_completion.py)。",
                "- [训练与终评账本](" + path + "training_receipt.json)，[计划](" + path + "run_plan.json)，"
                "[源锁](" + path + "source_lock.json)，[目标锁](" + path + "target_once.lock)，"
                "[封存评测器输出](" + path + "completion_summary.json)，"
                "[版本登记](../../../CIRM-FND/variants/registry.yaml)。",
                "- [#22 远端回执](https://github.com/MrLi258/CIRM-FND/issues/22) 记录交付提交与读回状态。"
                "本记录仅供审阅，未推进后续阶段。", ""])
    historical_tables(doc, r["bilingual"])
    return "\n".join(doc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-receipt", action="store_true")
    args = parser.parse_args()
    plan, locks, official, receipt = verify(args.capture_receipt)
    data, result = assemble(plan, locks, official)
    result.update(attempt_id="issue-22", task_revision=1, protocol="finefake_lodo_v1", split_seed=2021,
                  seeds=[2021, 2022, 2023], batch_size=32, documents=15283, execution_code_ref=CODE,
                  sealed_plan_commit=SEAL, plan_sha256=PLAN, source_lock_sha256=LOCK, primary="equal-domain macro_f1",
                  units="fractions except counts, losses and pp", fine_grained_labels=dict(enumerate(LABELS)),
                  bootstrap="within-fold paired documents, percentile 95%, fixed models",
                  draws=DRAWS, rng_seed=2021, fold_patterns=64, seed_patterns=8, adjusted=False,
                  interpretation="exploratory fixed split, previously observed targets", bilingual=history(),
                  contrasts=comparisons(data, result["folds"], official))
    if args.capture_receipt:
        receipt["cpu_archive"] = dict(python=platform.python_version(), numpy=np.__version__,
                                      sklearn=sklearn.__version__, script_sha256=sha(Path(__file__)),
                                      dependency_sha256=sha(PRIOR / "summarize_bilingual.py"))
    report = render(result, receipt)
    note = round_note(result, receipt)
    encoded = dump(result)
    if args.capture_receipt:
        with RECEIPT.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(dump(receipt))
    for p, content in [(HERE / "lodo_archive_summary.json", encoded),
                       (HERE / "completion_summary.md", report), (ROUND, note)]:
        p.write_text(content.rstrip() + "\n", encoding="utf8", newline="\n")
        print(relative(p), sha(p))


if __name__ == "__main__":
    main()
