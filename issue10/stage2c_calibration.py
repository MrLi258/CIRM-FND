"""Single positive temperature, fitted only on the selected model's source validation set."""

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score


def nll(z, y):
    return float(np.mean(np.logaddexp(0.0, (1 - 2 * y) * z)))


def fit_source_temperature(source_val_logits, source_val_labels, bounds=(0.25, 10.0)) -> float:
    z = np.asarray(source_val_logits, dtype=np.float64)
    y = np.asarray(source_val_labels, dtype=np.float64)
    low, high = bounds
    if (
        not 0 < low < high
        or not np.isfinite(high)
        or z.ndim != 1
        or not z.size
        or z.shape != y.shape
        or not np.isfinite(z).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid source validation input or bounds")
    # Convex NLL in inverse temperature. Include both endpoints and the identity.
    a, b = 1 / high, 1 / low
    phi = (5**0.5 - 1) / 2
    for _ in range(72):
        x = b - phi * (b - a)
        t = a + phi * (b - a)
        if nll(z * x, y) <= nll(z * t, y):
            b = t
        else:
            a = x
    candidates = [min(high, max(low, 1.0)), low, high, 2 / (a + b)]
    temperature = float(min(candidates, key=lambda t: nll(z / t, y)))
    if not np.array_equal(z >= 0, z / temperature >= 0):
        raise AssertionError("Prediction changed on source_val")
    return temperature


def metrics(z, y):
    # Use logits for AUROC to avoid finite-precision sigmoid saturation.
    p = np.exp(-np.logaddexp(0.0, -z))
    pred = z >= 0
    f1 = f1_score(y, pred, labels=[0, 1], average=None, zero_division=0)
    ids = np.searchsorted(np.linspace(0, 1, 11)[1:-1], p, side="right")
    return dict(
        accuracy=float(np.mean(pred == y)),
        macro_f1=float(f1.mean()),
        f1_real=float(f1[0]),
        f1_fake=float(f1[1]),
        auroc=float(roc_auc_score(y, z)),
        ece=float(np.abs(np.bincount(ids, weights=p - y, minlength=10)).sum() / len(z)),
        bce=nll(z, y),
    )


def audit_temperature(logits, labels, temperature):
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if not 0 < temperature < np.inf or not np.isfinite(z).all():
        raise ValueError("Invalid temperature or logit")
    scaled = z / temperature
    if not (
        np.array_equal(z >= 0, scaled >= 0)
        and np.array_equal(np.unique(z, return_inverse=True)[1], np.unique(scaled, return_inverse=True)[1])
    ):
        raise AssertionError("Threshold or ranking drift")
    raw, cal = metrics(z, y), metrics(scaled, y)
    for key in ("accuracy", "macro_f1", "f1_real", "f1_fake", "auroc"):
        if raw[key] != cal[key]:
            raise AssertionError(key)
    return dict(T_src=temperature, raw=raw, calibrated=cal, prediction_changes=0)
