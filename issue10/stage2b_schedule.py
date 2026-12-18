"""Stage 2B source-only schedule and diagnostic rules."""

import math


def cosine_to_floor_multiplier(step, cosine_steps, warmup_steps, min_lr_ratio=0.05):
    """One-based optimizer step, floor applies after warmup."""
    if not (0 < warmup_steps < cosine_steps and 0 < min_lr_ratio <= 1):
        raise ValueError("invalid schedule")
    if step <= warmup_steps:
        return max(1, step) / warmup_steps
    t = min(1.0, (step - warmup_steps) / (cosine_steps - warmup_steps))
    return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * t)) / 2


def rank(row):
    return row["domain_macro_f1"], -row["bce"]


def audit_convergence(learning_curve, cfg):
    """Single-epoch peak defines timing even when a soup wins. C4 is descriptive."""
    best = max(learning_curve, key=rank)
    last = learning_curve[-1]
    tail = [r["bce"] for r in learning_curve[-3:]]
    trough = min(learning_curve, key=lambda r: r["bce"])["epoch"]
    floor = cfg["adapter_lr"] * cfg["min_lr_ratio"]
    return dict(
        C1=cfg["stop_reason"] == "early_stopped"
        and best["epoch"] <= cfg["max_epochs"] - cfg["patience"]
        and last["epoch"] - best["epoch"] >= cfg["patience"],
        C2=min(best["lr_adapter"], last["lr_adapter"]) >= floor,
        C3=trough <= last["epoch"] - 2 or (len(tail) == 3 and max(tail) - min(tail) < 0.005),
        C4=cfg["batch_size"] == 32 and 1000 <= best["step"] <= 2800,
        C4_role="expected range only, never a stop or selection rule",
        min_val_bce_epoch=trough,
        best_step=best["step"],
        best_epoch=best["epoch"],
        val_f1_gain_vs_epoch1=best["domain_macro_f1"] - learning_curve[0]["domain_macro_f1"],
        lr_at_best=best["lr_adapter"],
        lr_at_stop=last["lr_adapter"],
        last_epoch=last["epoch"],
        stop_reason=cfg["stop_reason"],
    )
