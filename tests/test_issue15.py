import random
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import pytest
import torch
from tests.test_issue10_stage0 import _TinyBackbone
from issue10.stage1_model import LoRAMoELinear, AnchoredLoRALinear
from issue10.stage2b_model import ClassDomainCentroidTracker
from issue10.stage2b_runner import frozen_snapshot, verify_freeze
from issue10.status_io import read_json, sha
from issue15.model import build_model, counts
from issue15.plan import config, VARIANTS, FOLDS
from issue15.runner import train_step, evaluate_stage2b_split
from issue15.eval_stage_a import paired, claim
from issue15.finefake_intake import TOPICS, audit, inspect

torch.set_num_threads(1)
tok = SimpleNamespace(pad_token_id=0, mask_token_id=99, all_special_ids=[0, 1, 2])


def make(cell):
    cfg = config(cell, "disasters")
    model = build_model(_TinyBackbone(n_layers=12), tok, cfg, "cpu", grad_checkpointing=True)
    return model, cfg


@pytest.mark.parametrize("cell", VARIANTS)
def test_architecture_and_update(cell):
    torch.manual_seed(2021)
    m, cfg = make(cell)
    assert len(m.attn_adapters) == 32
    assert all(a.r == 16 and a.scaling == 2 for a in m.attn_adapters)
    assert sum(isinstance(a, LoRAMoELinear) for a in m.modules()) == (0 if cell == "A0" else 16)
    if cell == "A0":
        assert all(isinstance(a, AnchoredLoRALinear) and a.r == 32 and a.scaling == 2 for a in m.ffn_adapters)
        assert len(m.ffn_adapters) == 16 and not m.moe_adapters
    else:
        assert all(a.top_k == 2 and a.num_experts == 4 and a.r == 16 for a in m.moe_adapters)
    witness = frozen_snapshot(m)
    opt = torch.optim.AdamW(m.build_llrd_param_groups())
    tr = SimpleNamespace(
        doc_chunks=[[[1, 4, 5, 4, 5, 2]] for _ in range(32)],
        d=[i % 8 for i in range(32)],
        y=[i % 2 for i in range(32)],
    )
    tracker = ClassDomainCentroidTracker(8, m.hidden_size)
    with patch.object(m, "forward_chunks", wraps=m.forward_chunks) as calls:
        stats, v2 = train_step(
            m,
            opt,
            tr,
            range(32),
            tok,
            dict(mode="cjk_bigram", items=[[4, 5]]),
            tracker,
            random.Random(4048),
            cfg,
            torch.device("cpu"),
            2,
            1.0,
        )
        assert calls.call_count == (2 if cfg["enable_view2"] else 1)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    assert not any(p.requires_grad for p in m.encoder.embeddings.parameters())
    assert verify_freeze(m, witness)["base_encoder_max_delta"] == 0
    if cell in ("A0", "A1"):
        assert not v2 and stats["cons_route"] == stats["cons_pred"] == 0
    elif cell == "A2":
        assert stats["masked_tok_frac"] == 0 and v2 == tr.doc_chunks[:8] and tracker.centroids
    else:
        assert stats["masked_tok_frac"] > 0 and not tracker.centroids
    if cell == "A0":
        assert stats["bal"] == stats["orth"] == stats["drift"] == 0
    tr.records = [dict(sample_id=str(i), domain="x", class_id=y) for i, y in enumerate(tr.y)]
    tr.body_lengths = [4] * 32
    _, preds, routing = evaluate_stage2b_split(m, tr, torch.device("cpu"))
    assert len(preds) == 32 and routing["num_moe_modules"] == len(m.moe_adapters)


def test_active_capacity():
    a, b = [counts(make(c)[0]) for c in ("A0", "A1")]
    assert a["router_params"] == 0 < b["router_params"]
    assert (
        a["ffn_lora_total"]
        == a["ffn_lora_active_per_token"]
        == b["ffn_lora_active_per_token"]
        == b["ffn_lora_total"] // 2
    )
    assert a["trainable"] == b["active_trainable_including_router"] - b["router_params"]


def test_lock(tmp_path):
    entries = {str(i): dict(T_src=1.0) for i in range(36)}
    once = tmp_path / "target_once.lock"
    with pytest.raises(ValueError):
        claim(tmp_path, "plan", {})
    assert not once.exists()
    claim(tmp_path, "plan", entries)
    assert read_json(once)["source_lock_sha256"] == sha(tmp_path / "source_lock.json")
    with pytest.raises(FileExistsError):
        claim(tmp_path, "plan", entries)


def test_paired():
    rows = {
        f: {
            c: [dict(sample_id=i, domain=f, label=i, prediction=i ^ j) for i in range(2)]
            for j, c in enumerate(("A1", "A0"))
        }
        for f in FOLDS
    }
    result = paired(rows, "A1", "A0")
    assert result["macro_f1"]["delta_pp"] == 100 and result["accuracy"]["exact_p_two_sided"] == 2 / 512
    rows[FOLDS[0]]["A0"].reverse()
    with pytest.raises(ValueError):
        paired(rows, "A1", "A0")


def test_intake(tmp_path):
    assert inspect(tmp_path)["status"] == "waiting_for_external_asset"
    frame = pd.DataFrame([dict(text=t + str(i), topic=t, label=i) for t in TOPICS for i in (0, 1)])
    frame = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
    p = tmp_path / "news.pkl"
    frame.to_pickle(p)
    assert inspect(tmp_path)["status"] == "waiting_for_trusted_sha256"
    res = inspect(tmp_path, sha(p))
    assert res["duplicates"] == 1 and len(res["folds"]) == 6
    assert res["manifest_sha256"] == audit(frame.iloc[::-1])["manifest_sha256"]
    for fold in res["folds"].values():
        assert len(fold["target_ids"]) == 2 and not set(fold["source_ids"]) & set(fold["target_ids"])
    frame.loc[12, "label"] = 1
    with pytest.raises(ValueError):
        audit(frame)
    with pytest.raises(ValueError):
        audit(frame.drop(columns="text"))
