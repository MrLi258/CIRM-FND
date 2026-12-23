from types import SimpleNamespace
import random
import torch
import pytest
from tests.test_issue10_stage0 import _TinyBackbone
from issue10.stage2b_model import ClassDomainCentroidTracker
from issue10.stage2b_runner import frozen_snapshot, verify_freeze
from issue10.status_io import sha, write_json
from cirm_v3.model import boundary, build_model, segments, shifts
from cirm_v3.plan import config, ZH, EN, TOPICS, FOLDS
from cirm_v3.runner import train_step, evaluate_split, evict_last
from cirm_v3.calibration import calibrate
from cirm_v3.eval_bilingual import claim, subgroups, paired

torch.set_num_threads(1)
tok = SimpleNamespace(pad_token_id=0, mask_token_id=99, all_special_ids=[0, 1, 2])


def make(c, en=False):
    cfg = config(c, "business" if en else "disasters", "finefake" if en else "weibo21")
    return build_model(_TinyBackbone(n_layers=12), tok, cfg, "cpu", grad_checkpointing=True), cfg


@pytest.mark.parametrize("cell,en", [(c, False) for c in ZH] + [(c, True) for c in EN])
def test_step_and_diagnostics(cell, en):
    torch.manual_seed(2021)
    model, cfg = make(cell, en)
    ft = cell == "FT_ERM"
    witness = frozen_snapshot(model)
    opt = torch.optim.AdamW(
        model.build_llrd_param_groups(
            base_top_lr=cfg["base_top_lr"], adapter_lr=cfg["adapter_lr"], weight_decay=0.01
        )
    )
    tr = SimpleNamespace(
        doc_chunks=[[[1, 4, 5, 4, 5, 2]] for _ in range(32)],
        d=[i % cfg["num_domains"] for i in range(32)],
        y=[(i // 8) % 2 for i in range(32)],
        body_lengths=[4] * 32,
    )
    tracker = ClassDomainCentroidTracker(cfg["num_domains"], model.hidden_size)
    lex = dict(mode=cfg["cf_mode"], items=[4] if en else [[4, 5]])
    stats, masked = train_step(
        model, opt, tr, range(32), tok, lex, tracker, random.Random(4048), cfg, torch.device("cpu"), 2, 1.0
    )
    assert stats["grad_norm"] > 0 and len(masked) == (8 if cfg["enable_view2"] else 0)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad
    )
    if ft:
        assert all(p.requires_grad for p in model.encoder.parameters())
        for layer in [model.encoder.embeddings, *model.encoder.encoder.layer]:
            assert any(p.grad.abs().sum() > 0 for p in layer.parameters())
        assert all(p.dtype == torch.bfloat16 for p in model.trainable_state_dict().values())
        assert {g["lr"] for g in opt.param_groups} == {2e-5, 2.5e-4}
    else:
        freeze = verify_freeze(model, witness)
        assert (
            freeze["emb_delta"] == freeze["base_encoder_max_delta"] == 0
            and not model.encoder.embeddings.training
        )
        assert len(model.attn_adapters) == 32
        if cell != "G1":
            assert len(model.ffn_adapters) == 16 and all(m.r == 32 for m in model.ffn_adapters)
    tr.records = [
        dict(sample_id=str(i), domain="x", class_id=y, fine_grained_label=y, platform="p")
        for i, y in enumerate(tr.y)
    ]
    state = model.trainable_state_dict()
    model.load_trainable_state_dict(state)
    fresh, _ = make(cell, en)
    fresh.load_state_dict(model.state_dict())
    fresh.load_trainable_state_dict(state)
    for split in ("source_val", "target_test"):
        _, preds, routing = evaluate_split(model, tr, "cpu", split=split)
        assert preds == evaluate_split(fresh, tr, "cpu", split=split)[1]
        assert all(r["split"] == split and (r["doc_gates"] is not None) == cfg["hetero"] for r in preds)
        assert (routing["effE"] is not None) == (cell == "G1")
        assert len(subgroups(preds)["fine_grained_label"]) == 6


def test_short_and_long():
    model, _ = make("V3_full")
    out = model.eval().forward_chunks([[[1, 2]], [[1, 3, 2]], [[1, 4, 2]] * 59], "cpu")
    assert out.h_norm.shape == (3, 32) and torch.isfinite(out.logits).all()
    assert torch.allclose(out.doc_gates, torch.tensor([[0.5, 0.25, 0.25]]).expand(3, 3), atol=2e-5)
    assert out.floor == 0
    x = torch.tensor([[[1.0], [3.0], [9.0]]])
    u = segments(x, torch.tensor([[True, True, False]]))
    assert u.flatten().tolist() == [1, 2, 3, 2]
    assert torch.allclose(shifts(u), torch.tensor([-4 / 3, 1.0, (0.5 + 1e-6) ** 0.5]))


def test_detached_axes_and_midpoint():
    h = torch.tensor([[1.0, 2.0], [-1.0, 2.0], [1.0, 4.0], [-1.0, 4.0]], requires_grad=True)
    head = torch.nn.Linear(2, 1)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[3.0, 4.0]]))
        head.bias.fill_(1)
    tracker = ClassDomainCentroidTracker(2, 2)
    ps, mid = boundary(head, h, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1]), tracker)
    assert ps.item() == pytest.approx(0.36) and mid.item() == pytest.approx(6.76)
    (ps + mid).backward()
    assert h.grad is None and all(not v.requires_grad for v in tracker.centroids.values())
    assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in head.parameters())


def test_calibration():
    rows = [dict(split="source_val", domain=d, label=y, logit=z) for d in "abc" for y, z in [(0, -1), (1, 1)]]
    assert calibrate(rows, "x", True)["tau_src"] == 0
    for kwargs in (dict(split="target_test"), dict(allow_target=True)):
        with pytest.raises(ValueError):
            calibrate(rows, "x", True, **kwargs)
    with pytest.raises(ValueError):
        calibrate(rows, "a", True)
    shifted = [dict(r, logit=0.05 if r["label"] == 0 else 1.0) for r in rows]
    assert calibrate(shifted, "x", True)["tau_src"] > 0


def test_order_and_locks(tmp_path):
    jobs = [config(c, f) for f in FOLDS for c in ZH] + [config(c, f, "finefake") for f in TOPICS for c in EN]
    assert len(jobs) == 51 and all(
        j["batch_size"] == 32 and j["seed"] == j["split_seed"] == 2021 for j in jobs
    )
    assert jobs[27]["cell"] == "FT_ERM" and jobs[-1]["target_domain"] == "society"
    with pytest.raises(ValueError):
        claim(tmp_path, "bad", {})
    assert not (tmp_path / "target_once.lock").exists()
    best, last = tmp_path / "best.pt", tmp_path / "last.pt"
    best.write_bytes(b"best")
    last.write_bytes(b"resume")
    p = tmp_path / "run_manifest.json"
    for status, diff in (("running", 0), ("completed", 0.1), ("completed", 0)):
        write_json(
            p,
            dict(status=status, reload_max_abs_logit_diff=diff, best_sha256=sha(best), last_sha256=sha(last)),
        )
        if status == "completed" and diff == 0:
            evict_last(tmp_path, p)
        else:
            with pytest.raises(RuntimeError):
                evict_last(tmp_path, p)
            assert last.exists()
    assert best.exists() and not last.exists()


def test_paired():
    rows = {
        f: {
            c: [
                dict(domain=f, sample_id=str(i), label=i, prediction=i if c == "a" else 1 - i) for i in (0, 1)
            ]
            for c in "ab"
        }
        for f in TOPICS
    }
    assert paired(rows, "a", "b")["macro_f1"]["exact_p_two_sided"] == 2 / 64
