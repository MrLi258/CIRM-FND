import copy
import random
from types import SimpleNamespace
import pytest
import torch
from tests.test_issue10_stage0 import _TinyBackbone
from issue10.stage2b_model import CIRMv2Stage2BModel, compute_stage2b_loss, is_adapter
from issue10.stage2b_runner import (
    stratified_indices,
    frozen_snapshot,
    verify_freeze,
    sampler_for,
    FOLDS,
    VARIANTS,
)
from issue10.stage2b_preflight import config
from issue10.stage2b_schedule import cosine_to_floor_multiplier, audit_convergence, rank
from issue10.arg_cn_data import check_arg_cn
from issue10.eval_stage2b import lock_winner
from issue10.status_io import write_json, read_json

torch.set_num_threads(1)


@pytest.mark.parametrize("top", [0, 3])
@pytest.mark.parametrize("cp", [False, True])
def test_mask_llrd_views_and_reload(top, cp, tmp_path):
    torch.manual_seed(2021)
    enc = _TinyBackbone(n_layers=12)
    clean = copy.deepcopy(enc)
    model = CIRMv2Stage2BModel(enc, 0, unfreeze_top_layers=top, use_bf16=False, grad_checkpointing=cp)
    model.train()
    assert not enc.embeddings.training and all(not p.requires_grad for p in enc.embeddings.parameters())
    assert len(model.moe_adapters) == 16 and len(model.attn_adapters) == 32
    groups = model.build_llrd_param_groups()
    lr = {id(p): g["lr"] for g in groups for p in g["params"]}
    for i, layer in enumerate(enc.encoder.layer):
        for n, p in layer.named_parameters():
            adapter = is_adapter(n)
            assert p.requires_grad == (adapter or i >= 12 - top)
            assert (f"encoder.layer.{i}.{n}" in model._l2sp_refs) == (not adapter and i >= 12 - top)
            if p.requires_grad:
                assert lr[id(p)] == pytest.approx(2.5e-4 if adapter else 1.5e-5 * 0.85 ** (11 - i))
    witness = frozen_snapshot(model)
    assert model.l2sp_loss() == 0
    docs = [[[1, 2, 3]], [[1, 3, 2], [1, 4, 2]]]
    device = torch.device("cpu")
    modes = []
    for mod in model.attn_adapters + model.moe_adapters:
        mod.register_forward_pre_hook(lambda m, x: modes.append(m._drop_adapters))
    model.set_drop_adapters(False)
    out = model.forward_chunks(docs, device)
    other = model.forward_chunks(docs[:1], device)
    y, d = torch.tensor([0, 1]), torch.tensor([0, 1])
    loss, _ = compute_stage2b_loss(model, out, y, d, 2, view2_out=other, view2_idx=torch.tensor([0]))
    loss.backward()
    assert modes and not any(modes)
    assert all(m.lora_b.grad is not None for m in model.moe_adapters)
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    torch.optim.AdamW(groups).step()
    assert bool(model.l2sp_loss() > 0) == bool(top)
    assert verify_freeze(model, witness)["lower9_max_delta"] == 0
    model.eval()
    logits = model.forward_chunks(docs, device).logits
    path = tmp_path / "test.pt"
    torch.save(model.trainable_state_dict(), path)
    fresh = CIRMv2Stage2BModel(clean, 0, unfreeze_top_layers=top, use_bf16=False).eval()
    fresh.load_trainable_state_dict(torch.load(path, weights_only=True))
    assert torch.equal(logits, fresh.forward_chunks(docs, device).logits)
    model.set_drop_adapters(True)
    dropped = model.forward_chunks(docs[:1], device)
    with pytest.raises(ValueError):
        compute_stage2b_loss(model, out, y, d, 2, view2_out=dropped, view2_idx=torch.tensor([0]))


def test_unbalanced_sample_grad():
    x = torch.zeros(32, requires_grad=True)
    z = x.new_zeros(())
    out = SimpleNamespace(logits=x, drift=z, bal_loss=z, orth_loss=z)
    loss, _ = compute_stage2b_loss(
        SimpleNamespace(tr_weight=0.005), out, torch.ones(32), torch.tensor([0] * 31 + [1]), 2
    )
    loss.backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.495 / 32))


def test_sampling_resume():
    cfg = config("G1", "disasters")
    tr = SimpleNamespace(records=list(range(64)))
    s = sampler_for(tr, cfg)
    a = s.next()
    saved = copy.deepcopy(s.state_dict())
    b = s.next()
    assert sorted(a + b) == list(range(64))
    s.load_state_dict(saved)
    assert s.next() == b
    for n in range(1, 9):
        idx = stratified_indices([i % n for i in range(32)], 0.25, random.Random(2021))
        assert len(idx) == len(set(idx)) == 8 and len({i % n for i in idx}) == n


def test_schedule_and_audit():
    m = [cosine_to_floor_multiplier(i, 180, 15) for i in range(1, 241)]
    assert min(m) > 0 and m[14] == 1 and set(m[179:]) == {0.05}
    cfg = dict(config("G2", "disasters"), stop_reason="early_stopped")
    curve = [
        dict(epoch=i, step=i * 200, domain_macro_f1=0.9 if i == 6 else 0.8, bce=0.4, lr_adapter=0.0001)
        for i in range(1, 13)
    ]
    a = audit_convergence(curve, cfg)
    assert all(a[f"C{i}"] for i in range(1, 5))
    curve[-1].update(bce=0.1, lr_adapter=0)
    curve[5].update(step=999)
    a = audit_convergence(curve, dict(cfg, stop_reason="max_epochs"))
    assert not any(a[f"C{i}"] for i in range(1, 5))
    assert rank(curve[-1]) > rank(curve[0])


def test_waiting(tmp_path):
    assert check_arg_cn(tmp_path)["status"] == "waiting_for_external_asset"


def test_lock(tmp_path):
    jobs = []
    for cell in VARIANTS:
        for fold in FOLDS:
            run = cell + fold
            jobs.append(dict(id=run, cfg=config(cell, fold)))
            write_json(
                tmp_path / run / "metrics_source_val.json",
                dict(
                    run_id=run,
                    plan_sha256="p",
                    best_sha256="b",
                    domain_macro_f1=0.85,
                    bce=0.5 if cell == "G1" else 0.4,
                ),
            )
    with pytest.raises(ValueError):
        lock_winner(tmp_path, dict(jobs=jobs[:-1]), "p")
    lock_winner(tmp_path, dict(jobs=jobs), "p")
    assert read_json(tmp_path / "source_only_winner_lock.json")["G_star"] == "G2"
