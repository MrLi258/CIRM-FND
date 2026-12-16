"""CPU unit, math, gradient, leakage, and sampler tests for Issue #10 Stage 0."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from issue10.data import (
    DampedDomainSampler,
    allocate_domain_counts,
    compute_metrics,
    compute_source_priors,
    load_split_records,
)
from issue10.model import (
    CIRMv2Model,
    LoRALinear,
    LogitNormClassifierHead,
    QueryAttentionPool,
    TrainableEMA,
    average_state_dicts,
    compute_stage0_loss,
)
from issue10.resources import Roots
from issue10.status_io import read_json, write_json


class _TinyEmbeddings(nn.Module):
    def __init__(self, vocab: int, h: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, h)

    def forward(self, input_ids):
        return self.emb(input_ids)


class _TinyEncoderLayer(nn.Module):
    def __init__(self, h: int = 32):
        super().__init__()
        self.attention = nn.Module()
        self.attention.self = nn.Module()
        self.attention.self.query = nn.Linear(h, h)
        self.attention.self.key = nn.Linear(h, h)
        self.attention.self.value = nn.Linear(h, h)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(h, h)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(h, h * 2)
        self.output = nn.Module()
        self.output.dense = nn.Linear(h * 2, h)

    def forward(self, x: torch.Tensor, attention_mask=None):
        q = self.attention.self.query(x)
        k = self.attention.self.key(x)
        v = self.attention.self.value(x)
        a = self.attention.output.dense(q + k + v)
        h = torch.relu(self.intermediate.dense(a))
        return (x + self.output.dense(h),)


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int = 100, h: int = 32, n_layers: int = 4):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=h, model_type="roberta")
        self.embeddings = _TinyEmbeddings(vocab, h)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([_TinyEncoderLayer(h) for _ in range(n_layers)])

    def get_extended_attention_mask(self, mask, shape):
        return mask[:, None, None, :].float()


def test_lora_zero_init_identity_and_frozen_base():
    torch.manual_seed(0)
    base = nn.Linear(16, 16)
    x = torch.randn(4, 16)
    y_before = base(x).detach().clone()
    lora = LoRALinear(base, r=4, alpha=8.0, dropout=0.0)
    y_after = lora(x)
    assert torch.allclose(y_before, y_after, atol=1e-7)
    assert all(not p.requires_grad for p in lora.base.parameters())
    assert all(p.requires_grad for p in (lora.lora_a.weight, lora.lora_b.weight))


@pytest.mark.parametrize("grad_ckpt", [False, True])
@pytest.mark.parametrize("head_type", ["linear", "logit_norm"])
def test_cirmv2_forward_backward_frozen_lower_and_trainable_roundtrip(grad_ckpt, head_type):
    torch.manual_seed(42)
    bb = _TinyBackbone(vocab=100, h=32, n_layers=4)
    model = CIRMv2Model(
        bb,
        pad_token_id=0,
        lora_start_layer=2,
        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        mix_layers=2,
        head_type=head_type,
        dropout=0.0,
        encoder_token_budget=64,
        use_bf16=False,
        grad_checkpointing=grad_ckpt,
    )
    docs = [
        [[1, 5, 6, 2]],
        [[1, 7, 8, 9, 10, 2], [1, 11, 12, 2], [1, 13, 14, 15, 2]],
        [[1, 20, 21, 2], [1, 22, 23, 24, 25, 2]],
        [[1, 30, 2]],
    ]
    y = torch.tensor([0, 1, 0, 1])
    d = torch.tensor([0, 0, 1, 1])
    offsets = torch.tensor([-1.2, 0.4])

    model.train()
    assert not model.encoder.embeddings.training
    assert not model.encoder.encoder.layer[0].training
    assert model.encoder.encoder.layer[2].training

    out = model.forward_chunks(docs, torch.device("cpu"))
    assert out.logits.shape == (4,)
    assert out.z_inv.shape == (4, 32)
    loss, _ = compute_stage0_loss(
        out.logits, y, d, num_domains=2,
        prior_adjust=(head_type == "logit_norm"),
        tau_prior=1.0,
        domain_logit_offsets=offsets,
        label_smoothing=0.05 if head_type == "logit_norm" else 0.0,
        equal_domain_loss=(head_type == "logit_norm"),
    )
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"Frozen param got gradient: {name}"
    assert model.encoder.encoder.layer[2].attention.self.query.lora_b.weight.grad is not None
    assert model.layer_mix.logits.grad is not None
    assert model.chunk_pool.scorer[0].weight.grad is not None

    model.eval()
    with torch.no_grad():
        ref_logits = model.forward_chunks(docs, torch.device("cpu")).logits.clone()
    saved = model.trainable_state_dict()
    bb2 = _TinyBackbone(vocab=100, h=32, n_layers=4)
    bb2.load_state_dict(
        {k.replace(".base.", "."): v for k, v in model.encoder.state_dict().items() if "lora_" not in k},
        strict=True,
    )
    model2 = CIRMv2Model(
        bb2, pad_token_id=0, lora_start_layer=2, lora_r=4, lora_alpha=8.0, lora_dropout=0.0,
        mix_layers=2, head_type=head_type, dropout=0.0, use_bf16=False, grad_checkpointing=False,
    )
    model2.load_trainable_state_dict(saved)
    model2.eval()
    with torch.no_grad():
        got_logits = model2.forward_chunks(docs, torch.device("cpu")).logits
    assert torch.allclose(ref_logits, got_logits, atol=1e-6)


def test_prior_logit_adjustment_bayes_optimality_with_label_smoothing():
    records = (
        [{"domain": "d0", "class_id": 1}] * 200
        + [{"domain": "d0", "class_id": 0}] * 800
        + [{"domain": "d1", "class_id": 1}] * 800
        + [{"domain": "d1", "class_id": 0}] * 200
    )
    mapping = {"d0": 0, "d1": 1}
    eps = 0.05
    priors = compute_source_priors(records, mapping, label_smoothing=eps)
    offsets = torch.tensor(priors["logit_offsets"], dtype=torch.float32)
    y = torch.tensor([r["class_id"] for r in records])
    d = torch.tensor([mapping[r["domain"]] for r in records])

    ell = nn.Parameter(torch.tensor(1.7))
    opt = torch.optim.Adam([ell], lr=0.2)
    for _ in range(300):
        opt.zero_grad()
        loss, _ = compute_stage0_loss(
            ell.expand(len(y)), y, d, num_domains=2,
            prior_adjust=True, tau_prior=1.0, domain_logit_offsets=offsets,
            label_smoothing=eps, equal_domain_loss=True,
        )
        loss.backward()
        opt.step()
    assert abs(ell.item()) < 1e-3


def test_length_invariance_of_chunk_attention_pooling():
    torch.manual_seed(1)
    pool = QueryAttentionPool(hidden_size=32, dropout=0.0).eval()
    v = torch.randn(1, 1, 32)
    with torch.no_grad():
        o_short = pool(v.expand(1, 5, 32).contiguous(), torch.ones(1, 5, dtype=torch.bool))
        o_long = pool(v.expand(1, 50, 32).contiguous(), torch.ones(1, 50, dtype=torch.bool))
    assert torch.allclose(o_short, o_long, atol=1e-6)


def test_logit_norm_bounded_scale():
    head = LogitNormClassifierHead(hidden_size=32, init_scale=8.0, min_scale=1.0, max_scale=20.0, dropout=0.0).eval()
    with torch.no_grad():
        head.scale_logit.fill_(100.0)
        assert head.effective_scale().item() <= 20.0 + 1e-6
        head.scale_logit.fill_(-100.0)
        assert head.effective_scale().item() >= 1.0 - 1e-6


def test_damped_sampler_allocation_and_exact_resume():
    assert allocate_domain_counts({0: 15805, 1: 493}, batch_size=64, gamma=0.0) == {0: 32, 1: 32}
    alloc_damped = allocate_domain_counts({0: 15805, 1: 493}, batch_size=64, gamma=0.5, min_per_domain=2)
    assert sum(alloc_damped.values()) == 64
    assert 8 <= alloc_damped[1] < 20

    recs = [{"domain": "a", "class_id": i % 2} for i in range(40)] + [{"domain": "b", "class_id": i % 2} for i in range(10)]
    s1 = DampedDomainSampler(recs, {"a": 0, "b": 1}, batch_size=16, seed=2021, gamma=0.5)
    for _ in range(5):
        s1.next()
    st = s1.state_dict()
    tail1 = [s1.next() for _ in range(5)]
    s2 = DampedDomainSampler(recs, {"a": 0, "b": 1}, batch_size=16, seed=999, gamma=0.5)
    s2.load_state_dict(st)
    assert tail1 == [s2.next() for _ in range(5)]


def test_ema_and_model_soup():
    bb = _TinyBackbone(vocab=50, h=16, n_layers=4)
    m = CIRMv2Model(bb, pad_token_id=0, lora_start_layer=2, lora_r=2, mix_layers=2, head_type="logit_norm", use_bf16=False)
    ema = TrainableEMA(m, decay=0.99)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.add_(1.0)
    ema.update(m)
    assert ema.updates == 1
    avg = average_state_dicts([{"w": torch.tensor([1.0, 3.0])}, {"w": torch.tensor([3.0, 5.0])}])
    assert torch.allclose(avg["w"], torch.tensor([2.0, 4.0]))


def test_target_leakage_guard_and_status_io(tmp_path):
    roots = Roots.create()
    with pytest.raises(ValueError, match="target_test access forbidden"):
        load_split_records(roots.asset, "en3", "en3_m3fend_lodo_v1", "covid", "target_test", allow_target=False)
    p = tmp_path / "status.json"
    write_json(p, {"ok": True, "val": 1.25})
    assert read_json(p) == {"ok": True, "val": 1.25}


def test_compute_metrics_consistency():
    recs = [
        {"domain": "a", "class_id": 0},
        {"domain": "a", "class_id": 1},
        {"domain": "b", "class_id": 0},
        {"domain": "b", "class_id": 1},
    ]
    m = compute_metrics(recs, [-2.0, 2.0, -2.0, 2.0])
    assert m["domain_macro_f1"] == 1.0 and m["auroc"] == 1.0


def test_continuation_budget_lock_and_ledger_extension(tmp_path):
    from issue10.resources import GPULedger
    from issue10.runner import resolve_authorized_budget

    fake_roots = Roots(code=tmp_path, asset=tmp_path, out=tmp_path / "out", report=tmp_path / "rep")
    fake_roots.out.mkdir(parents=True)
    fake_roots.report.mkdir(parents=True)
    plan = {"gpu_budget_seconds": 14400}
    plan_sha = "abc123"
    assert resolve_authorized_budget(fake_roots, plan, plan_sha) == (14400.0, None)

    write_json(
        fake_roots.out / "gpu_ledger.json",
        {"budget_seconds": 14400.0, "preflight_seconds": 260.0, "phases": [{"stage": "train", "seconds": 14000.0}], "active": None},
    )
    write_json(
        fake_roots.report / "stage0_continuation_lock.json",
        {
            "status": "locked",
            "continuation_revision": 2,
            "base_plan_sha256": plan_sha,
            "authorized_total_gpu_seconds": 19440,
        },
    )
    tot, cont = resolve_authorized_budget(fake_roots, plan, plan_sha)
    assert tot == 19440.0 and cont["continuation_revision"] == 2
    ledger = GPULedger(fake_roots, budget_seconds=tot)
    assert abs(ledger.spent() - 14260.0) < 1e-6
    assert abs(ledger.remaining() - 5180.0) < 1e-6
    assert read_json(fake_roots.out / "gpu_ledger.json")["budget_seconds"] == 19440.0
