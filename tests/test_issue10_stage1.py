"""CPU unit, gradient, checkpointing, adapter-drop, MoE routing, and CF-mask tests for Issue #10 Stage 1."""
from __future__ import annotations

import random

import pytest
import torch
from torch import nn

from issue10.data import TokenizedSplit
from issue10.stage1_cf import build_source_domain_lexicon, mask_domain_tokens
from issue10.stage1_model import (
    CIRMv2Stage1Model,
    LoRAMoELinear,
    compute_stage1_loss,
    routing_health_summary,
)
from tests.test_issue10_stage0 import _TinyBackbone


class _FakeTokenizer:
    all_special_ids = [0, 1, 2, 3]
    mask_token_id = 3

    def convert_ids_to_tokens(self, tid: int) -> str:
        if tid in (10, 11):
            return "covid"
        if tid in (20, 21):
            return "senate"
        return f"tok{tid}"


def test_loramoe_zero_init_identity_and_frozen_base():
    torch.manual_seed(0)
    base = nn.Linear(16, 32)
    x = torch.randn(2, 5, 16)
    ref = base(x).detach().clone()
    moe = LoRAMoELinear(base, num_experts=4, top_k=2, r=4, alpha=8.0, dropout=0.0, router_noise_std=0.0)
    out = moe(x)
    assert torch.allclose(ref, out, atol=1e-7)
    assert all(not p.requires_grad for p in moe.base.parameters())
    assert moe.lora_a.requires_grad and moe.lora_b.requires_grad and moe.router_weight.requires_grad
    assert moe.orthogonality_loss().item() >= 0.0


def test_adapter_drop_exact_pretrained_identity():
    torch.manual_seed(7)
    bb = _TinyBackbone(vocab=100, h=32, n_layers=4)
    model = CIRMv2Stage1Model(
        bb,
        pad_token_id=0,
        lora_start_layer=2,
        r_attn=4,
        alpha_attn=8.0,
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
    ).eval()
    docs = [[[1, 5, 6, 7, 2]], [[1, 8, 9, 2], [1, 10, 11, 12, 2]]]
    with torch.no_grad():
        # Step 0 with zero-init B matches drop_adapters=True identically
        o_init = model.forward_chunks(docs, torch.device("cpu"), drop_adapters=False).logits
        o_drop0 = model.forward_chunks(docs, torch.device("cpu"), drop_adapters=True).logits
        assert torch.allclose(o_init, o_drop0, atol=1e-6)
        # Perturb LoRA-MoE B weights -> active output changes, drop_adapters stays exact pretrained identity!
        for m in model.moe_adapters:
            m.lora_b.fill_(0.5)
        o_active = model.forward_chunks(docs, torch.device("cpu"), drop_adapters=False).logits
        o_drop1 = model.forward_chunks(docs, torch.device("cpu"), drop_adapters=True).logits
        assert not torch.allclose(o_active, o_drop0, atol=1e-4)
        assert torch.allclose(o_drop1, o_drop0, atol=1e-6)


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_stage1_two_step_grad_flow_cf_vrex_and_roundtrip(grad_ckpt):
    torch.manual_seed(42)
    bb = _TinyBackbone(vocab=100, h=32, n_layers=4)
    model = CIRMv2Stage1Model(
        bb,
        pad_token_id=0,
        lora_start_layer=2,
        r_attn=4,
        alpha_attn=8.0,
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
    docs = [
        [[1, 10, 5, 6, 2]],
        [[1, 10, 7, 8, 9, 2], [1, 11, 12, 2]],
        [[1, 20, 21, 2]],
        [[1, 20, 30, 31, 2]],
    ]
    cf_docs = [
        [[1, 3, 5, 6, 2]],
        [[1, 3, 21, 2]],
    ]
    y = torch.tensor([0, 1, 0, 1])
    d = torch.tensor([0, 0, 1, 1])
    cf_idx = torch.tensor([0, 2], dtype=torch.long)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)

    # Run 2 steps so lora_b moves off zero on step 0 and router_weight gets full task+bal+cf gradients on step 1
    model.train()
    for _ in range(2):
        opt.zero_grad()
        out = model.forward_chunks(docs, torch.device("cpu"), drop_adapters=False)
        cf_out = model.forward_chunks(cf_docs, torch.device("cpu"), drop_adapters=False)
        loss, stats = compute_stage1_loss(
            out,
            y,
            d,
            num_domains=2,
            label_smoothing=0.02,
            logit_l2=1e-4,
            bal_weight=0.01,
            orth_weight=0.01,
            tr_weight=0.05,
            vrex_weight=0.50,
            cf_out=cf_out,
            cf_subset_idx=cf_idx,
            cf_pred_weight=0.30,
            cf_route_weight=0.10,
        )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"Frozen param got gradient: {name}"
    moe0 = model.moe_adapters[0]
    assert moe0.lora_b.grad is not None and moe0.lora_a.grad is not None and moe0.router_weight.grad is not None
    assert stats["vrex"] >= 0.0 and stats["cf_pred"] >= 0.0 and stats["cf_route"] >= 0.0

    # Verify routing health summary and exact save/reload roundtrip
    model.eval()
    with torch.no_grad():
        ref = model.forward_chunks(docs, torch.device("cpu"), drop_adapters=False)
    rhealth = routing_health_summary(ref.layer_gates, 1)
    assert 1.0 <= rhealth["mean_effective_experts"] <= 4.0

    saved = model.trainable_state_dict()
    bb2 = _TinyBackbone(vocab=100, h=32, n_layers=4)
    base_state = {
        k.replace(".base.", "."): v
        for k, v in model.encoder.state_dict().items()
        if "lora_" not in k and "router_" not in k
    }
    bb2.load_state_dict(base_state, strict=True)
    model2 = CIRMv2Stage1Model(
        bb2,
        pad_token_id=0,
        lora_start_layer=2,
        r_attn=4,
        alpha_attn=8.0,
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
        got = model2.forward_chunks(docs, torch.device("cpu"), drop_adapters=False)
    assert torch.allclose(ref.logits, got.logits, atol=1e-6)
    assert torch.allclose(ref.doc_gates, got.doc_gates, atol=1e-6)


def test_source_domain_lexicon_strict_source_only_and_masking():
    tok = _FakeTokenizer()
    # Construct synthetic source_train: token 10 strongly tied to domain 0 (both y=0 and y=1),
    # token 20 strongly tied to domain 1 (both y=0 and y=1), token 30 shared across both domains
    records, chunks, y, d, lens = [], [], [], [], []
    for i in range(40):
        dom = 0 if i < 20 else 1
        lbl = i % 2
        dom_tok = 10 if dom == 0 else 20
        records.append({"sample_id": f"s{i}", "domain": f"d{dom}", "class_id": lbl})
        chunks.append([[1, dom_tok, 30, 40 + (i % 5), 2]])
        y.append(lbl)
        d.append(dom)
        lens.append(3)

    bad_split = TokenizedSplit(
        records=records,
        doc_chunks=chunks,
        body_lengths=lens,
        y=y,
        d=d,
        domain_mapping={"d0": 0, "d1": 1},
        split_info={"split": "source_val", "manifest_sha256": "x"},
    )
    with pytest.raises(ValueError, match="strictly from source_train"):
        build_source_domain_lexicon(bad_split, tok, top_k=10, min_df=5)

    tr_split = TokenizedSplit(
        records=records,
        doc_chunks=chunks,
        body_lengths=lens,
        y=y,
        d=d,
        domain_mapping={"d0": 0, "d1": 1},
        split_info={"split": "source_train", "manifest_sha256": "abc"},
    )
    lex = build_source_domain_lexicon(tr_split, tok, top_k=5, min_df=5, max_global_df_frac=0.80)
    assert 10 in lex["token_ids"][:2] and 20 in lex["token_ids"][:2]
    assert 30 not in lex["token_ids"]  # Appears in 100% of docs -> filtered out

    masked, hits, stats = mask_domain_tokens(
        [[[1, 10, 30, 40, 41, 2]], [[1, 30, 40, 41, 2]]],
        set(lex["token_ids"]),
        mask_token_id=3,
        special_ids={0, 1, 2, 3},
        p_mask=0.5,
        max_frac=0.35,
        rng=random.Random(0),
    )
    assert hits == [True, False]
    assert masked[0][0][0] == 1 and masked[0][0][-1] == 2  # Special tokens untouched
    assert masked[0][0][1] == 3  # Domain token masked
    assert stats["masked_doc_frac"] == 0.5


def test_stage1_continuation_budget_lock(tmp_path):
    from issue10.resources import GPULedger, Roots
    from issue10.stage1_runner import resolve_stage1_authorized_budget
    from issue10.status_io import write_json

    fake_roots = Roots(code=tmp_path, asset=tmp_path, out=tmp_path / "out", report=tmp_path / "rep")
    fake_roots.out.mkdir(parents=True)
    fake_roots.report.mkdir(parents=True)
    plan = {"gpu_budget_seconds": 34200}
    plan_sha = "45a472eba93b"
    assert resolve_stage1_authorized_budget(fake_roots, plan, plan_sha) == (34200.0, None)

    write_json(
        fake_roots.report / "stage1_continuation_lock.json",
        {
            "status": "locked",
            "continuation_revision": 2,
            "base_plan_sha256": plan_sha,
            "authorized_total_gpu_seconds": 55800,
        },
    )
    tot, cont = resolve_stage1_authorized_budget(fake_roots, plan, plan_sha)
    assert tot == 55800.0 and cont["continuation_revision"] == 2
    write_json(
        fake_roots.out / "gpu_ledger.json",
        {"budget_seconds": 34200.0, "preflight_seconds": 57.6, "phases": [{"stage": "train", "seconds": 33849.4}], "active": None},
    )
    ledger = GPULedger(fake_roots, budget_seconds=tot)
    assert ledger.remaining() > 21800.0
