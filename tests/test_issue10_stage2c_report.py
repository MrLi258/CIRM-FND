"""Synthetic software tests for the CPU-only archive report."""
import pytest

from scripts.issue10_stage2c_report import ZERO, health, historical_metrics
from issue10.status_io import write_jsonl


def test_health_uses_extrema_and_mean_entropy():
    runs = []
    for share, gains in ((0.25, 3), (0.75, -1)):
        routing = dict(per_module_mean_gates=[[0.25] * 4],
                       max_single_expert_share=share, min_effective_experts=2.5)
        diag = dict(anchor_gain_pp=dict(macro_f1=gains, auroc=gains),
                    routing_target_test=routing, cf_pred_flip_rate=0.25, cf_route_js=0.01)
        runs.append(dict(mechanisms=diag, **dict.fromkeys(ZERO, 0.0)))
    observed = health(runs)
    assert observed["target_entropy_nats"] == pytest.approx(1.38629436)
    assert observed["max_single_expert_share"] == 0.75
    assert observed["anchor_gain_pp"]["macro_f1"] == 1.0


def test_historical_temperature_independent_of_target(tmp_path):
    rows = [dict(logit=z, prediction=int(z >= 0), label=int(z >= 0)) for z in (-2, 2)]
    write_jsonl(tmp_path / "predictions_source_val.jsonl", rows)
    write_jsonl(tmp_path / "predictions_target_test.jsonl", rows)
    t = historical_metrics(tmp_path, rows)["T_src"]
    flipped = [dict(row, label=1-row["label"]) for row in rows]
    write_jsonl(tmp_path / "predictions_target_test.jsonl", flipped)
    assert historical_metrics(tmp_path, flipped)["T_src"] == t
    with pytest.raises(ValueError):
        historical_metrics(tmp_path, [dict(row, prediction=1) for row in rows])

