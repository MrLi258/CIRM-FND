"""Post-handoff evaluation boundary. No training entry point imports this module."""

from statistics import fmean
import math
from .stage2b_runner import FOLDS, VARIANTS
from .status_io import now, read_json, sha, write_json


def lock_winner(report, plan, plan_sha):
    """Read only the 18 source metrics. Refuse a partial matrix or a changed lock."""
    path = report / "source_only_winner_lock.json"
    records = {c: {} for c in VARIANTS}
    inputs = {}
    for job in plan["jobs"]:
        cell = job["cfg"]["cell"]
        fold = job["cfg"]["target_domain"]
        if fold not in FOLDS or fold in records[cell]:
            raise ValueError("Unknown or duplicate fold")
        p = report / job["id"] / "metrics_source_val.json"
        metric = read_json(p)
        if metric["run_id"] != job["id"] or metric["plan_sha256"] != plan_sha:
            raise ValueError("Source identity mismatch")
        if not all(math.isfinite(metric[k]) for k in ("domain_macro_f1", "bce")):
            raise ValueError("Nonfinite source metric")
        inputs[job["id"]] = dict(source_sha256=sha(p), best_sha256=metric["best_sha256"])
        records[cell][fold] = metric
    if any(set(r) != set(FOLDS) for r in records.values()) or len(inputs) != 18:
        raise ValueError("Incomplete source matrix")
    scores = {
        c: {k: fmean(row[k] for row in r.values()) for k in ("domain_macro_f1", "bce")}
        for c, r in records.items()
    }
    winner = max(scores, key=lambda c: (scores[c]["domain_macro_f1"], -scores[c]["bce"]))
    body = dict(
        G_star=winner,
        scores=scores,
        plan_sha256=plan_sha,
        inputs=inputs,
        exact_tie="G1",
        selection="source_val only",
    )
    if path.exists():
        previous = read_json(path)
        if any(previous[k] != v for k, v in body.items()):
            raise RuntimeError("Existing winner lock disagrees")
    else:
        write_json(path, dict(body, locked_at=now()))
    return sha(path)


def claim_target(roots, job, lock_sha):
    """One exclusive claim per checkpoint. Requires prior post-run verification."""
    path = roots.report / "source_only_winner_lock.json"
    lock = read_json(path)
    if sha(path) != lock_sha or lock["plan_sha256"] != sha(roots.report / "run_plan.json"):
        raise ValueError("Invalid lock")
    run = job["id"]
    if sha(roots.out / run / "best.pt") != lock["inputs"][run]["best_sha256"]:
        raise ValueError("Wrong checkpoint")
    with (roots.report / run / "target_once.lock").open("x", encoding="utf-8") as f:
        f.write(f"{now()} {lock_sha}")
