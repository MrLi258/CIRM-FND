"""CPU unit tests for Stage 1.5: LLRD, L2-SP, bigram CF masking, ortho-w, LISA mixup, and reload."""
from __future__ import annotations

import random

import pytest
import torch

from issue10.data import TokenizedSplit
from issue10.stage15_cf import build_precision_domain_lexicon, mask_precision_domain_spans
from issue10.stage15_model import CIRMv2Stage15Model, ClassDomainCentroidTracker, compute_stage15_loss
from tests.test_issue10_stage0 import _TinyBackbone


class _FakeZhTokenizer:
    all_special_ids = [0, 1, 2, 3]
    mask_token_id = 3
    _map = {10: "地", 11: "震", 20: "股", 21: "市", 30: "公", 31: "司", 40: "消", 41: "息"}

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._map.get(tid, f"字{tid}")


def test_cjk_bigram_precision_lexicon_and_no_single_char_damage():
    tok = _FakeZhTokenizer()
    records, chunks, y, d, lens = [], [], [], [], []
    # Domain 0 always has bigram "地震" (10, 11); Domain 1 always has bigram "股市" (20, 21);
    # Both domains share "公司" (30, 31) and isolated char "市" (21) next to "消" (40)
    for i in range(60):
        dom = 0 if i < 30 else 1
        lbl = i % 2
        bg = [10, 11] if dom == 0 else [20, 21]
        records.append({"sample_id": f"z{i}", "domain": f"d{dom}", "class_id": lbl})
        chunks.append([[1, bg[0], bg[1], 30, 31, 40, 21, 2]])
        y.append(lbl)
        d.append(dom)
        lens.append(6)

    tr = TokenizedSplit(
        records=records,
        doc_chunks=chunks,
        body_lengths=lens,
        y=y,
        d=d,
        domain_mapping={"d0": 0, "d1": 1},
        split_info={"split": "source_train", "manifest_sha256": "m1"},
    )
    lex = build_precision_domain_lexicon(tr, tok, dataset="weibo21", top_k=10, min_df=5, max_global_df_frac=0.80, min_log_odds=1.0)
    assert lex["mode"] == "cjk_bigram"
    assert [10, 11] in lex["items"] and [20, 21] in lex["items"]
    assert [30, 31] not in lex["items"]

    # Masking must hit [20, 21] ("股市") but NEVER touch standalone "市" (21) after "消" (40)!
    masked, hits, _ = mask_precision_domain_spans(
        [[[1, 20, 21, 30, 31, 40, 21, 2]]],
        lex,
        mask_token_id=3,
        special_ids={0, 1, 2, 3},
        p_mask=1.0,
        max_frac=0.50,
        rng=random.Random(0),
    )
    assert hits == [True]
    assert masked[0][0] == [1, 3, 3, 30, 31, 40, 21, 2]


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_stage15_llrd_l2sp_ortho_mixup_and_roundtrip(grad_ckpt):
    torch.manual_seed(11)
    bb = _TinyBackbone(vocab=100, h=32, n_layers=4)
    model = CIRMv2Stage15Model(
        bb,
        pad_token_id=0,
        moe_start_layer=2,
        num_experts=4,
        top_k=2,
        r_expert=4,
        alpha_expert=8.0,
        lora_dropout=0.0,
        router_noise_std=0.05,
        drop_expert_prob=0.0,
        mix_layers=2,
        dropout=0.0,
        encoder_token_budget=64,
        use_bf16=False,
        grad_checkpointing=grad_ckpt,
    )
    # Embeddings must stay frozen; base layers 0..3 and MoE adapters must be trainable
    assert all(not p.requires_grad for p in model.encoder.embeddings.parameters())
    assert model.encoder.encoder.layer[0].attention.self.query.weight.requires_grad
    assert model.l2sp_loss().item() == 0.0

    pgs = model.build_llrd_param_groups(base_top_lr=2e-5, llrd_decay=0.85, adapter_lr=1.5e-4, weight_decay=0.01)
    lrs = sorted({round(g["lr"], 9) for g in pgs})
    assert len(lrs) == 5  # 4 distinct LLRD layer rates + 1 adapter/head rate
    assert lrs[0] < lrs[3] < lrs[4]

    docs = [
        [[1, 10, 11, 5, 6, 2]],
        [[1, 10, 11, 7, 8, 2], [1, 12, 13, 2]],
        [[1, 20, 21, 5, 6, 2]],
        [[1, 20, 21, 7, 8, 2]],
    ]
    v2_docs = [[[1, 3, 3, 5, 6, 2]], [[1, 3, 3, 5, 6, 2]]]
    y = torch.tensor([0, 1, 0, 1])
    d = torch.tensor([0, 0, 1, 1])
    v2_idx = torch.tensor([0, 2], dtype=torch.long)

    opt = torch.optim.AdamW(pgs)
    tracker = ClassDomainCentroidTracker(num_domains=2, hidden_size=32, momentum=0.9)

    model.train()
    for _ in range(2):
        opt.zero_grad()
        out = model.forward_chunks(docs, torch.device("cpu"))
        v2_out = model.forward_chunks(v2_docs, torch.device("cpu"))
        loss, stats = compute_stage15_loss(
            model,
            out,
            y,
            d,
            num_domains=2,
            view2_out=v2_out,
            view2_idx=v2_idx,
            centroid_tracker=tracker,
            l2sp_weight=0.01,
            bal_weight=0.01,
            orth_weight=0.01,
            rdrop_pred_weight=0.40,
            rdrop_route_weight=0.10,
            ortho_w_weight=1.0,
            logit_parity_weight=0.05,
            mixup_weight=0.25,
            label_smoothing=0.01,
            logit_l2=5e-5,
        )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    assert model.l2sp_loss().item() > 0.0
    assert model.encoder.encoder.layer[0].attention.self.query.weight.grad is not None
    assert model.moe_adapters[0].lora_b.grad is not None
    assert model.moe_adapters[0].router_weight.grad is not None
    assert stats["ortho_w"] >= 0.0 and stats["mixup"] > 0.0 and stats["parity"] >= 0.0

    # Exact save/reload roundtrip
    model.eval()
    with torch.no_grad():
        ref = model.forward_chunks(docs, torch.device("cpu"))
    saved = model.trainable_state_dict()
    bb2 = _TinyBackbone(vocab=100, h=32, n_layers=4)
    bb2.embeddings.load_state_dict(model.encoder.embeddings.state_dict(), strict=True)
    model2 = CIRMv2Stage15Model(
        bb2,
        pad_token_id=0,
        moe_start_layer=2,
        num_experts=4,
        top_k=2,
        r_expert=4,
        alpha_expert=8.0,
        lora_dropout=0.0,
        router_noise_std=0.0,
        drop_expert_prob=0.0,
        mix_layers=2,
        dropout=0.0,
        use_bf16=False,
        grad_checkpointing=False,
    )
    model2.load_trainable_state_dict(saved)
    model2.eval()
    with torch.no_grad():
        got = model2.forward_chunks(docs, torch.device("cpu"))
    assert torch.allclose(ref.logits, got.logits, atol=1e-6)
    assert torch.allclose(ref.doc_gates, got.doc_gates, atol=1e-6)
