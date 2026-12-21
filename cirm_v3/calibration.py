"""Source-only post-selection temperature and leave-one-source-domain-out threshold."""

import numpy as np
from issue10.stage2c_calibration import fit_source_temperature


def calibrate(rows, target_domain, enabled, *, split="source_val", allow_target=False):
    if (
        allow_target
        or split != "source_val"
        or any(r["domain"] == target_domain or r["split"] != split for r in rows)
    ):
        raise ValueError("Only source_val is permitted")
    z = np.array([r["logit"] for r in rows], dtype=np.float64)
    y = np.array([r["label"] for r in rows])
    domains = np.array([r["domain"] for r in rows])
    temp = fit_source_temperature(z, y)
    result = dict(T_src=temp, tau_src=0.0, use_loso_tau=enabled)
    if not enabled:
        return result
    grid = np.linspace(-0.60, 0.60, 121)
    names = sorted(set(domains.tolist()))
    if len(names) < 2:
        raise ValueError("Insufficient domains")
    scores = []
    for name in names:
        mask = domains == name
        pred = (z[mask, None] / temp) >= grid
        truth = y[mask, None].astype(bool)
        err = (pred != truth).sum(0)
        tp = (pred & truth).sum(0)
        tn = (~pred & ~truth).sum(0)
        scores.append(tp / np.maximum(1, 2 * tp + err) + tn / np.maximum(1, 2 * tn + err))
    scores = np.stack(scores)

    def best(a):
        obj = a.mean(0) - 0.01 * grid**2
        return min(range(121), key=lambda j: (-obj[j], abs(j - 60), j))

    indices = [best(np.delete(scores, i, axis=0)) for i in range(len(names))]
    held = scores[np.arange(len(names)), indices]
    base = scores[:, 60].mean()
    if held.mean() > base + 0.0005:
        result["tau_src"] = float(grid[best(scores)])
    result.update(
        loso_f1=float(held.mean()),
        zero_f1=float(base),
        held_out={name: dict(tau=float(grid[j]), f1=float(f)) for name, j, f in zip(names, indices, held)},
    )
    return result
