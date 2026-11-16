"""Consolidate saved CIRM-FND mechanism and En-3 paired diagnostics; no model execution."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("diagnostic_summary.json")
AUDIT = ROOT / "output" / "module_audit_20261116"
REPORTS = ROOT / "reports"
EN3_JOBS = (
    "027_en3_cirm_fnd_covid_2021",
    "030_en3_cirm_fnd_gossipcop_2021",
    "033_en3_cirm_fnd_politifact_2021",
    "seen_en3_cirm_fnd_seen_2021",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def provenance(path):
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}


def read_predictions(path):
    out = {}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            r = json.loads(line)
            label = int(r["label"])
            prediction = int(r["prediction"])
            assert label in (0, 1) and prediction in (0, 1)
            assert r["sample_id"] not in out
            out[r["sample_id"]] = r
    return out


def metrics(rows):
    if not rows:
        raise ValueError("Cannot score an empty sample")
    tn = sum((0, 0) == (r["label"], r["prediction"]) for r in rows)
    fp = sum((0, 1) == (r["label"], r["prediction"]) for r in rows)
    fn = sum((1, 0) == (r["label"], r["prediction"]) for r in rows)
    tp = sum((1, 1) == (r["label"], r["prediction"]) for r in rows)
    f = lambda n, d: n/d if d else 0.0
    negatives_below = 0
    concordant = 0.0
    # Formal metrics recompute sigmoid from logits using float64. The logged
    # p_fake is float32, creating tiny extra ties for some large logits.
    score = lambda r: 1 / (1 + math.exp(-r["logit"])) if r["logit"] > -709 else 0.0
    for _, vals in itertools.groupby(sorted(rows, key=score), key=score):
        vals = list(vals)
        pos = sum(r["label"] for r in vals)
        neg = len(vals) - pos
        concordant += pos * (negatives_below + neg / 2)
        negatives_below += neg
    return {
        "n": len(rows),
        "confusion_true0_true1_by_pred0_pred1": [[tn, fp], [fn, tp]],
        "accuracy": (tn+tp) / len(rows),
        "macro_f1": (f(2*tn, 2*tn+fp+fn) + f(2*tp, 2*tp+fp+fn))/2,
        "auroc_from_logits_float64_sigmoid": concordant / ((tn+fp)*(tp+fn)) if (tn+fp)*(tp+fn) else None,
        "false_positive_rate_real_to_fake": f(fp, tn+fp),
        "fake_recall": f(tp, tp+fn),
        "predicted_fake_rate": (fp+tp) / len(rows),
        "true_fake_rate": (fn+tp) / len(rows),
    }


def compare(a, b, ids):
    frozen = metrics([a[i] for i in ids])
    fulltext = metrics([b[i] for i in ids])
    return {
        "frozen": frozen,
        "fulltext": fulltext,
        "fulltext_minus_frozen_pp": {
            k: 100*(fulltext[k]-frozen[k])
            for k in ("accuracy", "macro_f1", "auroc_from_logits_float64_sigmoid", "false_positive_rate_real_to_fake")
            if frozen[k] is not None and fulltext[k] is not None
        },
    }


def match(a, b):
    assert set(a) == set(b)
    ids = sorted(a)
    rows_a = [[i, a[i]["domain"], a[i]["label"]] for i in ids]
    rows_b = [[i, b[i]["domain"], b[i]["label"]] for i in ids]
    assert rows_a == rows_b
    blob = json.dumps(rows_a, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return ids, {
        "sorted_ids_and_domain_labels_equal": True,
        "matched_sample_count": len(ids),
        "sorted_id_domain_label_tuple_sha256": hashlib.sha256(blob).hexdigest(),
    }


def paired_en3():
    rows = []
    for job in EN3_JOBS:
        seen = job.startswith("seen")
        archive = REPORTS / ("cirm_seen_20261113" if seen else "cirm_full_20261109") / "results" / (job + ".json")
        old = Path(read(archive)["run_dir"])
        if not old.is_dir():
            raise FileNotFoundError(old)
        candidates = list((ROOT / "outputs").glob("finetune_fulltext*/" + job + "/result.json"))
        assert len(candidates) == 1, (job, candidates)
        new_result = read(candidates[0])
        new = candidates[0].parent
        pair = new_result["paired_frozen_runs"][0]
        assert pair["job"] == job and new_result["seed"] == 2021 and new_result["model"] == "cirm_fnd"
        row = {
            "job": job,
            "protocol": new_result["protocol"],
            "target": new_result["target"],
            "seed": 2021,
            "frozen_max_length": pair["max_length"],
            "fulltext_batch": new_result.get("batch_size", 32),
            "frozen_run_record": provenance(archive),
            "fulltext_result": provenance(candidates[0]),
        }
        for split in ("source_val", "target_test"):
            paths = [rd / f"predictions_{split}.jsonl" for rd in (old, new)]
            a, b = map(read_predictions, paths)
            ids, checks = match(a, b)
            row[split] = compare(a, b, ids) | {
                "identity_checks": checks,
                "input_predictions": [provenance(path) for path in paths],
            }
            domains = {b[i]["domain"] for i in ids}
            by_domain = {d: compare(a, b, [i for i in ids if b[i]["domain"] == d]) for d in sorted(domains)}
            row[split]["fold_domain_equal_macro_f1"] = {
                k: st.mean(t[k]["macro_f1"] for t in by_domain.values()) for k in ("frozen", "fulltext")
            }
            row[split]["by_domain"] = by_domain
            if split == "source_val":
                continue
            old_bound = pair["max_length"]
            buckets = {
                f"<= {old_bound}": lambda n: n <= old_bound,
                f"{old_bound+1}..512": lambda n: old_bound < n <= 512,
                "> 512": lambda n: n > 512,
            }
            row[split]["length_measure"] = "Full tokenized body length + two special tokens, measured by the new run."
            for key, choose in buckets.items():
                members = [i for i in ids if choose(b[i]["body_tokens"]+2)]
                row[split].setdefault("by_full_token_count", {})[key] = compare(a, b, members)
            assert sum(x["fulltext"]["n"] for x in row[split]["by_full_token_count"].values()) == len(ids)
            assert abs(row[split]["frozen"]["macro_f1"] - pair["macro_f1"]) < 1e-10
            assert abs(row[split]["fulltext"]["macro_f1"] - new_result["target_metrics"]["macro_f1"]) < 1e-10
            assert abs(row[split]["fulltext"]["auroc_from_logits_float64_sigmoid"] - new_result["target_metrics"]["auroc"]) < 1e-6
        rows.append(row)
    return rows


def gate_interventions(rows):
    """Use saved CPU scores; reconstruct the linear head under replacement weights."""
    variants = {"uniform": [], "top1_only": [], "drop_top1_renormalized": []}
    for r in rows:
        g, logits = r["gate"], r["expert_standalone_logits"]
        top = max(range(len(g)), key=g.__getitem__)
        rest = [i for i in range(len(g)) if i != top]
        denominator = sum(g[i] for i in rest)
        values = {
            "uniform": st.mean(logits),
            "top1_only": logits[top],
            "drop_top1_renormalized": sum(g[i]*logits[i] for i in rest) / denominator if denominator else None,
        }
        for name, logit in values.items():
            if logit is not None:
                variants[name].append((r["cpu_logit"], logit))
    return {
        name: {
            "evaluated": len(vals),
            "skipped": len(rows)-len(vals),
            "decision_agreement_n": sum((a >= 0) == (b >= 0) for a, b in vals),
            "decision_agreement": st.mean((a >= 0) == (b >= 0) for a, b in vals),
            "mean_abs_logit_difference": st.mean(abs(a-b) for a, b in vals),
        }
        for name, vals in variants.items() if vals
    }


def main():
    frozen_path = AUDIT / "frozen_diagnostics.json"
    ft_path = AUDIT / "ft_diagnostics.json"
    probe_path = AUDIT / "ft_source_sample_probe.json"
    frozen, ft, probe = map(read, (frozen_path, ft_path, probe_path))
    samples = []
    for r in probe["runs"]:
        stats = r["stats"]
        pred = r["selected_ids_and_stats_in_order"]
        comparisons = list(stats["shared_classifier_on_individual_expert_outputs"].values())
        rows = [e for vals in ft["runs"].values() for e in vals if e["job"] == r["job"]]
        assert len(rows) == 1 and rows[0]["selected_step"] == r["selected_step"]
        terminal = rows[0]
        samples.append(
            {k: r[k] for k in ("job", "dataset", "target", "training_seed", "logical_training_batch",
                               "checkpoint", "checkpoint_sha256", "selected_step", "sample_n",
                               "examples_per_source_domain", "split_manifest_sha256",
                               "source_val_predictions_sha256")}
            | {
                "sample_body_tokens_total": sum(x["body_tokens"] for x in pred),
                "longest_sample_body_tokens": max(x["body_tokens"] for x in pred),
                "best_checkpoint_subset_statistics": stats,
                "counterfactual_replay": {k: v for k, v in r["counterfactual_replay"].items() if k != "batches"},
                "expert_pairs_pearson_min_max": [
                    min(x["logit_pearson"] for x in comparisons if x["logit_pearson"] is not None),
                    max(x["logit_pearson"] for x in comparisons if x["logit_pearson"] is not None),
                ],
                "expert_pairs_decision_agreement_min_max": [
                    min(x["decision_agreement"] for x in comparisons),
                    max(x["decision_agreement"] for x in comparisons),
                ],
                "replace_gate_at_eval_from_saved_logits": gate_interventions(pred),
                "terminal_training_telemetry_single_batch": {
                    k: terminal[k] for k in ("selected_step", "terminal_step", "steps_per_epoch", "gap_steps", "telemetry")
                },
            }
        )
    full_rows = [r for group, rows in ft["runs"].items() if group.endswith("/full") for r in rows]
    assert len(full_rows) == 14 and all(not r["selected_terminal_match"] for r in full_rows)
    stats = {
        "as_of_local_date": "2026-11-16",
        "intent": "Handoff of saved CIRM-FND mechanism diagnostics; no new inference, labels, parameter or threshold selection.",
        "source_audits": [provenance(p) for p in (frozen_path, ft_path, probe_path)],
        "unit_convention": "Fractions unless field names end in _pp. Entropies and JS divergences are natural-log units.",
        "frozen_source_validation": {
            "setting": "Frozen encoder, fixed 128-token text, unseen-domain LODO; archived best checkpoints and full source validation. Existing trained heads only.",
            "seed2021": {k: frozen["groups"][k] for k in ("weibo21_seed2021", "en3_seed2021")},
            "en3_all3seeds_context": frozen["groups"]["en3_all3seeds"],
            "five_expert_uniform_entropy_nats": frozen["five_expert_uniform_entropy_nats"],
        },
        "fulltext_best_source_validation_samples": {
            "measurement_scope": probe["scope"],
            "rng_seed": probe["rng_seed"],
            "sampling": probe["sampling"],
            "num_threads": probe["num_threads"],
            "token_measure": probe["token_measure"],
            "limitations": probe["limits"],
            "runs": samples,
        },
        "fulltext_terminal_training_snapshots": {
            "measurement_scope": ft["provenance"],
            "full_checkpoint_uses_earlier_step_count": len(full_rows),
            "total_full_runs": len(full_rows),
            "epochs_between_recorded_terminal_batch_and_best": ft["full_terminal_minus_selected_epochs"],
            "summary_by_dataset_protocol": {k: v for k, v in ft["summary"].items() if k.endswith("/full")},
            "per_run": [
                {k: r[k] for k in ("job", "dataset", "fold", "protocol", "batch", "selected_step",
                                    "terminal_step", "steps_per_epoch", "gap_steps", "telemetry")}
                for r in full_rows
            ],
        },
        "en3_seed2021_paired_predictions": paired_en3(),
        "interpretation_limits": [
            "Frozen captures cover full source validation for each archived fold; the new best probe covers just one full-text B32 fold per language (8 Chinese or 32 English samples per source domain). Do not characterize a population trend by subtracting these differently scoped averages.",
            "Existing heads are jointly learned, not independent retrained probes. High accuracy shows decodable domain information through that head; low accuracy or near-uniform cross entropy does not establish invariance. u/c cosine describes geometry, not statistical independence.",
            "MoE entropy, shares and standalone expert logit correlations are descriptive; equal-gate and top-1 replacements only measure thresholded agreement on the same 64 documents, not benefits on the held-out domain nor the causal effect of training with/no router.",
            "The counterfactual replay uses archived best weights, the original perturbation recipe and just two balanced source batches; small JS or probability change cannot distinguish intended stability from easy perturbations or weak regularization. It does not establish counterfactual correctness or unchanged gradients.",
            "The final live.json is a single last training batch after the source-selected checkpoint, not a validation measurement or a full training average. Epoch gaps are exact for these 14 archived completed full runs, not a general guarantee.",
            "Old/new En-3 identity was checked for target and source-val IDs, labels and domains; no target thresholds or hyperparameters were selected. AUROC changes also reflect ranking, so FPR shifts cannot by themselves explain all loss.",
            "Length bins are descriptive, not causal interventions. In particular, the 97 short PolitiFact test documents are noisy; original and new paired variants also differ in encoder trainability and length, and the PolitiFact run differs in batch size.",
            "CPU FP32 did not reproduce GPU BF16 logits exactly; the same-label agreement on the probe subset is only a sensitivity check.",
        ],
    }
    OUT.write_text(json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
