import numpy as np, torch
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def metrics(records, logits):
    y = np.array([r["class_id"] for r in records])
    x = np.array(logits)
    p = 1 / (1 + np.exp(-x))
    pred = (p >= 0.5).astype(int)
    pr, re, f, _ = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0
    )
    domains = sorted({r["domain"] for r in records})
    per = {}
    for d in domains:
        ix = np.array([r["domain"] == d for r in records])
        per[d] = float(
            f1_score(y[ix], pred[ix], labels=[0, 1], average="macro", zero_division=0)
        )
    return {
        "n": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(
            f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)
        ),
        "domain_macro_f1": float(np.mean(list(per.values()))),
        "per_domain_macro_f1": per,
        "precision": pr.tolist(),
        "recall": re.tolist(),
        "f1": f.tolist(),
        "bce": float(np.mean(np.logaddexp(0, x) - y * x)),
        "auroc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
    }
