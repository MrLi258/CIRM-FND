"""Read the archived reports and completed result files; never run a model."""

from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "metrics.json"
FROZEN = ROOT / "reports/cirm_full_20261109"
FROZEN_SEEN = ROOT / "reports/cirm_seen_20261113"
NEW = ROOT / "reports/finetune_fulltext_20261113"
OUT_NAMES = [
    "finetune_fulltext_v1", "finetune_fulltext_large_batch_v1",
    "finetune_fulltext_batch_ceiling_v1",
]
OLD_METRIC_FIELDS = (
    "macro_f1", "accuracy", "auroc", "bce", "real_precision", "real_recall",
    "real_f1", "fake_precision", "fake_recall", "fake_f1", "source_domain_macro_f1",
)
SEEDS = (2021, 2022, 2023)
TOL = 1e-12


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=TOL)


def summary(records, fields=("accuracy", "macro_f1"), split_seed_means=False):
    seeds = sorted({x["seed"] for x in records})
    per_seed = {
        seed: {m: mean(x["metrics"][m] for x in records if x["seed"] == seed)
               for m in fields} for seed in seeds
    }
    return {
        "n_runs": len(records),
        "metrics": {
            m: {
                "mean": mean(per_seed[s][m] for s in seeds),
                "sample_sd_of_seed_means": stdev(per_seed[s][m] for s in seeds)
                if len(seeds) > 1 else None,
            } for m in fields
        },
        "fold_or_domain": {
            k: {
                m: mean(x["metrics"][m] for x in records if x["target"] == k)
                for m in fields
            } for k in sorted({x["target"] for x in records})
        },
        **({"seed_means": per_seed} if split_seed_means else {}),
    }


def main():
    old_rows = defaultdict(list)
    old_lookup = {}
    old_csv = FROZEN / "ALL_RUNS.csv"
    with old_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rec = {
                "job": row["job_id"], "model": row["model_id"], "dataset": row["dataset"],
                "protocol": row["protocol"], "variant": row["variant"], "target": row["target"],
                "seed": int(row["seed"]), "n_test": int(row["n"]), "batch_size": 32,
                "profile": row["profile"], "max_length": 128, "source": relative(old_csv),
                "source_row_id_field": "job_id",
                "metrics": {m: float(row[m]) for m in OLD_METRIC_FIELDS},
                "source_row": row,
            }
            old_rows[(rec["dataset"], rec["protocol"], rec["variant"])].append(rec)
            old_lookup[rec["job"]] = rec
    frozen_seen = []
    for dataset in ("weibo21", "en3"):
        for seed in SEEDS:
            path = FROZEN_SEEN / f"results/seen_{dataset}_cirm_fnd_seen_{seed}.json"
            raw = read(path)
            assert raw["status"] == "completed"
            rec = {
                "job": path.stem, "model": "cirm_fnd", "dataset": dataset,
                "protocol": "upstream_seen_domain", "variant": "full", "target": "seen",
                "seed": seed, "n_test": raw["target_metrics"]["n"], "batch_size": 32,
                "profile": "upstream_compat_v1", "max_length": 170, "source": relative(path),
                "metrics": raw["target_metrics"], "source_row": raw,
            }
            frozen_seen.append(rec)
            old_rows[(dataset, rec["protocol"], "full")].append(rec)
            old_lookup[rec["job"]] = rec

    frozen_full = {}
    frozen_ablation = {}
    main_keys = {"weibo21_lodo_v1", "en3_m3fend_lodo_v1"}
    archives = read(FROZEN / "aggregate.json")["groups"]
    archive_by_key = {(a["dataset"], a["variant"]): a for a in archives}
    for (dataset, protocol, variant), rows in old_rows.items():
        if protocol in main_keys:
            n = 9 if dataset == "weibo21" else 3
            assert len(rows) == len({(r["target"], r["seed"]) for r in rows}) == n * 3
            assert {r["seed"] for r in rows} == set(SEEDS)
            archive = archive_by_key[(dataset, variant)]
            value = summary(rows, OLD_METRIC_FIELDS, split_seed_means=True)
            a = value["metrics"]["macro_f1"]
            assert close(a["mean"], archive["mean_macro_f1"])
            assert close(a["sample_sd_of_seed_means"], archive["std_seed_means"])
            value["archived_group"] = archive
            value["source_records"] = rows
            if variant == "full":
                frozen_full[f"{dataset}/{protocol}"] = value
            if dataset == "weibo21":
                frozen_ablation[variant] = value
        else:
            assert variant == "full" and len(rows) == 3
            value = summary(rows, ("accuracy", "macro_f1", "auroc", "bce"),
                            split_seed_means=True)
            m = defaultdict(list)
            for r in rows:
                for domain, f1 in r["metrics"]["per_domain_macro_f1"].items():
                    m[domain].append(f1)
            value["mean_target_f1_by_known_domain"] = {d: mean(v) for d, v in m.items()}
            value["source_records"] = rows
            frozen_full[f"{dataset}/{protocol}"] = value
    old_weibo = old_rows[("weibo21", "weibo21_lodo_v1", "full")]
    reference = {(r["target"], r["seed"]): r for r in old_weibo}
    for variant, values in frozen_ablation.items():
        deltas = {}
        for metric in ("accuracy", "macro_f1"):
            pairs = [(r["target"], r["seed"],
                      100 * (reference[(r["target"], r["seed"])]["metrics"][metric] - r["metrics"][metric]))
                     for r in values["source_records"]]
            seed_avg = {s: mean(delta for _, seed, delta in pairs if seed == s) for s in SEEDS}
            deltas[metric] = dict(mean=mean(seed_avg.values()), sample_sd_of_seed_means=stdev(seed_avg.values()),
                                  seed_means=seed_avg, full_wins=sum(delta > TOL for _, _, delta in pairs),
                                  full_losses=sum(delta < -TOL for _, _, delta in pairs),
                                  ties=sum(abs(delta) <= TOL for _, _, delta in pairs))
        values["full_minus_variant_delta_pp"] = deltas

    allowed = {j["id"]: j for j in read(NEW / "campaign.json")["jobs"]
               if j["cfg"]["seed"] == 2021}
    assert len(allowed) == 226
    completed = {}
    for profile_dir in OUT_NAMES:
        for path in (ROOT / "outputs" / profile_dir).glob("*/result.json"):
            raw = read(path)
            if raw["seed"] != 2021:
                continue
            jid = raw["job"]
            assert jid in allowed and jid not in completed
            sealed = allowed[jid]["cfg"]
            assert tuple(raw[key] for key in ("dataset", "protocol", "target", "model")) == tuple(
                sealed[key] for key in ("dataset", "protocol", "target_domain", "model_id")
            )
            manifest_path = path.parent / "run_manifest.json"
            manifest = read(manifest_path)
            cfg = manifest["cfg"]
            assert cfg["profile"] == raw["profile"]
            if "batch_size" in raw:
                assert cfg["batch_size"] == raw["batch_size"]
            assert raw["training"]["identity"] == manifest["identity"]
            assert raw["reload_delta"] <= 1e-5
            assert raw.get("target_token_coverage", {}).get("truncated", 0) == 0
            paired = raw["paired_frozen_runs"]
            assert paired and raw.get("target_metrics", {}).get("macro_f1") is not None
            for a in paired:
                if a["job"] in old_lookup:
                    o = old_lookup[a["job"]]
                    assert o["seed"] == raw["seed"] and o["dataset"] == raw["dataset"]
                    assert close(o["metrics"]["accuracy"], a["accuracy"])
                    assert close(o["metrics"]["macro_f1"], a["macro_f1"])
                    assert o["n_test"] == raw["target_metrics"]["n"]
            completed[jid] = {
                "job": jid, "model": raw["model"], "dataset": raw["dataset"],
                "protocol": raw["protocol"], "target": raw["target"], "seed": raw["seed"],
                "variant": raw.get("ablation") or "full",
                "metrics": raw["target_metrics"], "source": relative(path),
                "manifest_source": relative(manifest_path), "profile": raw["profile"],
                "batch_size": cfg["batch_size"],
                "encoder_token_budget": cfg["encoder_token_budget"], "max_length": cfg["max_length"],
                "reload_delta": raw["reload_delta"], "identity": manifest["identity"],
                "selected_step": raw["training"]["selected_step"], "last_step": raw["training"]["steps"],
                "paired_frozen_runs": paired,
                "paired_changes": [{"frozen_job": a["job"], "frozen_variant": a["variant"],
                                    "frozen_accuracy": a["accuracy"], "frozen_macro_f1": a["macro_f1"],
                                    "accuracy_pp": 100 * (raw["target_metrics"]["accuracy"] - a["accuracy"]),
                                    "macro_f1_pp": 100 * (raw["target_metrics"]["macro_f1"] - a["macro_f1"])}
                                   for a in paired],
            }

    main = defaultdict(list)
    ablations = defaultdict(dict)
    for rec in completed.values():
        if rec["model"] == "cirm_fnd":
            if rec["variant"] == "full":
                main[(rec["dataset"], rec["protocol"])].append(rec)
            else:
                assert rec["dataset"] == "weibo21" and rec["protocol"] == "weibo21_lodo_v1"
                ablations[rec["variant"]][rec["target"]] = rec
    assert sum(map(len, main.values())) == 14 and sorted(map(len, main.values())) == [1, 1, 3, 9]
    assert len(ablations) == 8 and all(len(v) == 9 for v in ablations.values())
    assert "no_specialization" not in ablations
    assert all(len(r["paired_frozen_runs"]) == 2 for r in ablations["routing_consistency"].values())

    full_pairs = {}
    for (dataset, protocol), recs in main.items():
        recs.sort(key=lambda x: x["target"])
        metrics = {}
        for metric in ("accuracy", "macro_f1"):
            a = mean(r["paired_frozen_runs"][0][metric] for r in recs)
            b = mean(r["metrics"][metric] for r in recs)
            metrics[metric] = {"frozen_seed2021": a, "finetune_seed2021": b, "delta_pp": (b - a) * 100,
                               "n_improved": sum(r["metrics"][metric] > r["paired_frozen_runs"][0][metric]
                                                 for r in recs)}
        full_pairs[f"{dataset}/{protocol}"] = {
            "n_folds": len(recs), "metrics": metrics,
            "batches": sorted({r["batch_size"] for r in recs}), "records": recs,
        }

    weibo = {r["target"]: r for r in main[("weibo21", "weibo21_lodo_v1")]}
    matched = {d: r for d, r in weibo.items() if r["batch_size"] == 256}
    assert len(matched) == 7
    ablation_summary = {}
    for v, rs in {"full": weibo, **ablations}.items():
        assert set(rs) == set(weibo)
        common = [rs[d] for d in sorted(matched)]
        assert {r["batch_size"] for r in common} == {256}
        differences = {metric: {d: 100 * (matched[d]["metrics"][metric] - rs[d]["metrics"][metric])
                                for d in sorted(matched)}
                       for metric in ("accuracy", "macro_f1")}
        ablation_summary[v] = {
            "all_9_folds": summary(list(rs.values())),
            "all_9_folds_frozen_2021": {
                metric: mean(r["paired_frozen_runs"][0][metric] for r in rs.values())
                for metric in ("accuracy", "macro_f1")},
            "matched_B256_7_folds": summary(common),
            "full_minus_variant_matched_B256_delta_pp": {
                metric: {"per_fold": diff, "mean": mean(diff.values()),
                         "full_wins": sum(x > TOL for x in diff.values()),
                         "full_losses": sum(x < -TOL for x in diff.values()),
                         "ties": sum(abs(x) <= TOL for x in diff.values())}
                for metric, diff in differences.items()
            },
            "batch_sizes": sorted({r["batch_size"] for r in rs.values()}),
            "records": list(rs.values()),
        }

    targets = defaultdict(dict)
    for jid, job in allowed.items():
        c = job["cfg"]
        if c["model_id"] != "cirm_fnd":
            targets[(c["dataset"], c["protocol"], c["model_id"])][c["target_domain"]] = jid
    counts = Counter()
    full_baseline_groups = []
    incomplete_baseline_groups = []
    for (dataset, protocol, model), jobs in sorted(targets.items()):
        recs = [completed[jid] for jid in jobs.values() if jid in completed]
        n = len(jobs)
        counts["expected"] += n
        counts["completed"] += len(recs)
        row = dict(dataset=dataset, protocol=protocol, model=model,
                   n_expected_folds=n, n_completed_folds=len(recs))
        if len(recs) == n:
            f1s = [r["metrics"]["macro_f1"] for r in recs]
            accs = [r["metrics"]["accuracy"] for r in recs]
            bs = [r["batch_size"] for r in recs]
            row.update(batches=sorted(set(bs)), batch_range=[min(bs), max(bs)],
                       actual_profiles=sorted({r["profile"] for r in recs}),
                       mean_accuracy=mean(accs), mean_macro_f1=mean(f1s),
                       mean_frozen_accuracy=mean(r["paired_frozen_runs"][0]["accuracy"] for r in recs),
                       mean_frozen_macro_f1=mean(r["paired_frozen_runs"][0]["macro_f1"] for r in recs),
                       records=recs)
            full_baseline_groups.append(row)
        else:
            row.update(completed_folds=sorted(r["target"] for r in recs),
                       outstanding_folds=sorted(d for d, j in jobs.items() if j not in completed))
            incomplete_baseline_groups.append(row)
    assert counts["expected"] == 140 and len(completed) == counts["completed"] + 86

    out = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": {
            "scale": "Raw metrics: 0–1 proportion (for accuracy/F1/AUROC); *_pp is percentage points.",
            "old_seed_sd": "Average folds with equal weight per seed; sample SD across seed means.",
            "new_scope": "Only independently reloaded, completed seed 2021 final results; no new seed SD.",
            "causality": "Changes in encoder update, token handling, representation precision/dropout, and in some cases batch are bundled; mixed batches are not a single training condition.",
            "batch_source": "Effective run_manifest.json cfg.batch_size, checked against result field where present.",
            "full_text": "No document token truncation in the fine-tune path; long texts use positional-window segmentation and concatenate hidden features.",
            "baseline_group": "Only means for complete model × dataset × protocol groups. Incomplete groups listed by coverage only. No final ranking.",
            "aliases": {"routing_consistency": "no_specialization"},
        },
        "source_tables": {
            "old_lodo_rows": relative(old_csv), "old_lodo_aggregate": relative(FROZEN / "aggregate.json"),
            "old_seen_results": relative(FROZEN_SEEN / "results"),
            "new_sealed_plan": relative(NEW / "campaign.json"),
            "new_progress": relative(NEW / "progress_seed2021.json"),
        },
        "frozen_full_three_seeds": frozen_full,
        "frozen_weibo21_lodo_ablation_and_plainmoe_three_seeds": frozen_ablation,
        "same_seed_full_pairs": full_pairs,
        "finetune_weibo21_lodo_ablations": ablation_summary,
        "baseline_snapshot": {
            "counts": dict(counts),
            "total_seed2021_completed": len(completed),
            "total_seed2021_expected": len(allowed),
            "total_seed2021_remaining": len(allowed) - len(completed),
            "complete_groups": full_baseline_groups,
            "incomplete_groups": incomplete_baseline_groups,
        },
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{OUT} ({OUT.stat().st_size} bytes); baseline snapshot {counts['completed']}/{counts['expected']}; "
          f"complete groups {len(full_baseline_groups)}")
    for r in full_baseline_groups:
        print(r["dataset"], r["protocol"], r["model"], r["n_expected_folds"],
              round(100 * r["mean_accuracy"], 4), round(100 * r["mean_macro_f1"], 4), r["batch_range"])


if __name__ == "__main__":
    main()
