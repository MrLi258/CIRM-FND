"""CPU verification of the frozen source training histories and prediction records."""
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lines(path):
    with Path(path).open(encoding="utf-8-sig") as src:
        for raw in src:
            yield json.loads(raw)


def near(left, right):
    if left is None or right is None:
        return left is None and right is None
    return math.isclose(float(left), float(right), abs_tol=1e-9, rel_tol=1e-9)


def selected_history(manifest, directory, nd, reused, is_mmd):
    last = manifest["optimizer_steps"] if reused else manifest["last_step"]
    selected = manifest["selected_step"]
    ends = {a["retry_id"]: last for a in manifest["attempts"]}
    for first, successor in itertools.pairwise(manifest["attempts"]):
        ends[first["retry_id"]] = successor.get("resume_step", successor.get("recovery_step", 0))
    step_file = directory / ("train_log.jsonl" if reused else "steps.jsonl")
    epoch_file = directory / ("learning_curve.jsonl" if reused else "epochs.jsonl")
    total = {"samples": 0, "body_tokens": 0, "aux_scale_sum": 0., "active_steps": 0}
    selected_exposure = None
    valid = [0, 0]
    pairs = [Counter(), Counter()]
    groups = {}
    positions = unique = abandoned = 0
    sequential = 0
    total_loss_range = [math.inf, -math.inf]
    for r in lines(step_file):
        step = r["step"]
        if step > ends[r["retry_id"]]:
            abandoned += 1
            continue
        sequential += 1
        require(step == sequential, f"Non-contiguous successful source history in {step_file} at {step}")
        scale = r["auxiliary_scale"] if reused else r["scale"]
        n = len(r["sample_ids"]) if reused else r["samples"]
        require(math.isfinite(r["total"]) and math.isfinite(r["gradient_norm"]), f"Non-finite source step {step}")
        total_loss_range[0] = min(total_loss_range[0], r["total"])
        total_loss_range[1] = max(total_loss_range[1], r["total"])
        total["samples"] += n
        total["body_tokens"] += r["tokens"]
        total["aux_scale_sum"] += scale
        total["active_steps"] += int(scale > 0)
        if is_mmd and step <= selected and scale > 0:
            g = r["groups"]
            positions += g["positions"]
            unique += g["unique_ids"]
            for key, sub in g["groups"].items():
                summed = groups.setdefault(key, {"positions": 0, "unique_ids": 0})
                summed["positions"] += sub["positions"]
                summed["unique_ids"] += sub["unique_ids"]
            for y in (0, 1):
                observed = {tuple(p) for p in g["valid_pairs"][y]}
                pairs[y].update(observed)
                valid[y] += bool(observed)
        if step == selected:
            selected_exposure = total.copy()
    require(last == sequential and selected_exposure, f"Truncated successful history in {step_file}")
    if not reused:
        for recomputed, stored in ((selected_exposure, manifest["selected_exposure"]),
                                   (total, manifest["final_exposure"])):
            require(all(near(value, stored[k]) for k, value in recomputed.items()), "Exposure drift")
    epochs = [e for e in lines(epoch_file) if e["step"] <= ends[e["retry_id"]]]
    vals = [e if reused else e["validation"] for e in epochs]
    best_i = min(range(len(epochs)), key=lambda i: (-vals[i]["domain_macro_f1"], vals[i]["bce"], epochs[i]["step"]))
    require(epochs[best_i]["step"] == selected and epochs[-1]["step"] == last, "Source checkpoint selection drift")
    active = selected_exposure["active_steps"]
    cov = {"applicable": is_mmd, "passes_selected_gate": None}
    if is_mmd:
        expected = set(itertools.combinations(range(nd), 2))
        shares = [v / active if active else None for v in valid]
        require(all(set(p) <= expected for p in pairs), "Unexpected source domain pair")
        cov.update(active_steps=active, valid_steps_y0_y1=valid, valid_step_fractions_y0_y1=shares,
                   valid_pair_counts_by_label=[{f"{a},{b}": counts[a,b] for a,b in sorted(expected)}
                                               for counts in pairs],
                   passes_selected_gate=(active > 0 and min(shares) >= .5 and
                                        all(set(counts) == expected for counts in pairs)),
                   group_totals=groups, positions=positions, within_step_unique_id_sum=unique,
                   duplicate_fraction=1-unique/positions if positions else None)
    saturation = None if reused else [{"epoch": e["epoch"], "step": e["step"],
                    "streak": e["saturation_streak"], "persistent": e["persistent_saturation"]}
                    for e in epochs]
    return dict(last_step=last, selected_step=selected, selected_epoch=epochs[best_i]["epoch"],
                selected_exposure=selected_exposure, final_exposure=total, coverage=cov,
                training_saturation=saturation, discarded_replayed_log_rows=abandoned,
                final_lineage_loss_range=total_loss_range)


def prediction_check(path, ids_path, expected_id_hash, saved, is_source):
    from cirm_attempts.assets import sha
    from .evaluate import METRICS, metric_record
    require(sha(ids_path) == expected_id_hash, f"Split IDs changed for {path}")
    expected = ids_path.read_text(encoding="utf-8-sig").splitlines()
    predictions = list(lines(path))
    ids = [row["sample_id"] for row in predictions]
    require(len(ids) == len(expected) and set(ids) == set(expected), f"Wrong sample membership in {path}")
    metrics = metric_record(predictions)
    keys = (*METRICS[:-1], "domain_macro_f1", "bce") if is_source else METRICS
    for k in keys:
        require(metrics[k] == saved[k] if k == "confusion_matrix" else near(metrics[k], saved[k]),
                f"Prediction-derived {k} differs for {path}")
    population = hashlib.sha256()
    for row in sorted(predictions, key=lambda r: r["sample_id"]):
        population.update(json.dumps([row[k] for k in ("sample_id", "label", "domain", "body_tokens")],
                                     separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n")
    return metrics, population.hexdigest()
