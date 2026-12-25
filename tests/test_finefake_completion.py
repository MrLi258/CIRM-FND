from collections import Counter
from types import SimpleNamespace
import random

import pytest
import torch

from tests.test_issue10_stage0 import _TinyBackbone
from issue10.status_io import write_json, iso, sha
from issue10.stage2b_model import ClassDomainCentroidTracker
from finetune_fulltext.encoding import Documents
from finefake_completion import baselines as b, runner as r, plan
from finefake_completion.eval_completion import claim, summarize, ensemble

torch.set_num_threads(1)


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(20, 16)
        self.register_buffer("ids", torch.arange(4), persistent=False)

    def forward(self, docs):
        return Documents([self.embedding(torch.tensor([1, *x, 2])) for x in docs])


def data():
    return SimpleNamespace(
        d=[j % 5 for j in range(32)],
        y=[j % 2 for j in range(32)],
        records=[dict(domain=str(j % 5), class_id=j % 2, sample_id=str(j)) for j in range(32)],
        body_lengths=[8] * 32,
        doc_chunks=[[[1, 4, 5, 4, 5, 2], [1, 6, 7, 8, j % 16, 2]] for j in range(32)],
    )


@pytest.mark.parametrize("cell", plan.BASELINES)
def test_baselines(cell, tmp_path):
    torch.manual_seed(12)
    cfg = dict(plan.config(cell, "business"), h=16)
    tr = data()
    m = b.Baseline(cfg, TinyEncoder())
    opt = b.optimizer(m, cfg)
    assert {g["lr"] for g in opt.param_groups} == {2e-5, 3e-4}
    stats = b.step(m, opt, tr, list(range(32)), "cpu", 3.0)
    assert stats["grad_norm"] > 0 and all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )
    master = b.snapshot_state_dict(m, masters=True)
    snap, (_, before, _) = r.source_snapshot(m, tr, "cpu", True)
    assert all(torch.equal(x, master[n]) for n, x in b.tensors(m).items())
    assert snap["encoder.embedding.weight"].dtype == torch.bfloat16
    assert snap["encoder.ids"].dtype == torch.long
    assert all(snap[n].dtype == torch.float32 for n, _ in m.head.named_parameters(prefix="head"))
    if cell == "MDFEND":
        assert snap["head.classifier.1.num_batches_tracked"].item() == 1
        assert torch.equal(
            m.head.domain_embedding(torch.tensor([-1]))[0], m.head.domain_embedder.weight.mean(0)
        )
    for name, state in (("best.pt", snap), ("last.pt", master)):
        torch.save(state, tmp_path / name)
        fresh = b.Baseline(cfg, TinyEncoder())
        b.restore(fresh, torch.load(tmp_path / name, weights_only=True))
        assert all(torch.equal(x, state[n]) for n, x in fresh.named_buffers())
        if name == "best.pt":
            assert b.evaluate(fresh, tr, "cpu")[1] == before


def test_groupdro_relative_weight():
    m = b.Baseline(dict(plan.config("GroupDRO", "business"), h=16), TinyEncoder())
    x = torch.randn(5, 8, 16)
    docs = Documents(list(x))
    d = torch.arange(5)
    y = torch.zeros(5)
    with torch.no_grad():
        risks = torch.nn.functional.softplus(m.output(docs, d).logits)
        hi, lo = risks.argmax(), risks.argmin()
        for _ in range(3):
            prev = m.head.log_q.clone()
            m.loss(docs, y, d, 1.0)
            q = m.head.log_q
            assert torch.allclose(q, (prev + 0.01 * risks).log_softmax(0))
            assert q[hi] - q[lo] > prev[hi] - prev[lo]


def test_rotation():
    tr = data()
    sampler = b.BalancedSampler(tr.records, 32, 2021)
    total = Counter()
    for _ in range(5):
        counts = Counter(tr.d[i] for i in sampler.next())
        assert sorted(counts.values()) == [6, 6, 6, 7, 7]
        total.update(counts)
    assert set(total.values()) == {32}


def test_frozen_step():
    cfg = plan.config("V3_debiased", "business")
    tok = SimpleNamespace(pad_token_id=0, mask_token_id=99, all_special_ids=[0, 1, 2])
    m = r.build_model(_TinyBackbone(n_layers=12), tok, cfg, "cpu")
    frozen = r.frozen_snapshot(m)
    stats, _ = r.train_step(
        m,
        r.optimizer_for(m, cfg),
        data(),
        range(32),
        tok,
        dict(mode="en_subword", items=[4]),
        ClassDomainCentroidTracker(5, m.hidden_size),
        random.Random(4048),
        cfg,
        torch.device("cpu"),
        2.0,
        1.0,
    )
    check = r.verify_freeze(m, frozen)
    assert stats["grad_norm"] > 0 and check["emb_delta"] == check["base_encoder_max_delta"] == 0.0


@pytest.mark.parametrize("live,expected", [(1040, 70), (800, 0), (5000, 300)])
def test_ledger(tmp_path, monkeypatch, live, expected):
    roots = SimpleNamespace(out=tmp_path / "out", report=tmp_path / "reports")
    monkeypatch.setattr(r.time, "time", lambda: 2000.0)
    write_json(
        roots.out / "gpu_ledger.json",
        dict(
            budget_seconds=194400,
            preflight_seconds=8,
            phases=[],
            active=dict(start=1000, deadline=1300, run_id="test"),
        ),
    )
    write_json(roots.report / "test/live.json", dict(at=iso(live), run_id="test"))
    ledger = r.GPULedger(roots)
    assert ledger.spent() == 8 + expected and ledger.data["phases"][0]["raw_wall_seconds"] == 1000
    assert r.GPULedger(roots).spent() == ledger.spent()


def test_matrix():
    jobs = list(plan.order())
    assert len(jobs) == len(set(jobs)) == 72
    assert [jobs[i] for i in (0, 6, 36, 54, 71)] == [
        ("V3_debiased", "business", 2021),
        ("EANN_Text", "business", 2021),
        ("FT_ERM", "business", 2022),
        ("FT_ERM", "business", 2023),
        ("G1", "society", 2023),
    ]
    for cell, fold, seed in jobs[36:]:
        assert plan.config(cell, fold, seed) == dict(plan.prior.config(cell, fold, "finefake"), seed=seed)
    c = plan.config("V3_debiased", "business")
    assert c["use_loso_tau"] and c["cf_mode"] == "en_subword" and c["encoder_token_budget"] == 4096
    assert c["max_epochs"] == 16 and c["ps_ortho_weight"] == 0.25 and c["midpoint_weight"] == 0.05


def test_eviction(tmp_path):
    last = tmp_path / "last.pt"
    best = tmp_path / "best.pt"
    last.write_bytes(b"last")
    best.write_bytes(b"best")
    path = tmp_path / "manifest.json"
    m = dict(best_sha256=sha(best), last_sha256=sha(last), status="completed", reload_max_abs_logit_diff=0.0)
    for bad in (dict(status="running"), dict(reload_max_abs_logit_diff=0.01), dict(best_sha256="bad")):
        write_json(path, dict(m, **bad))
        with pytest.raises(RuntimeError):
            r.evict_last(tmp_path, path)
        assert last.exists()
    write_json(path, m)
    r.evict_last(tmp_path, path)
    assert best.exists() and not last.exists()


def test_source_gate(tmp_path):
    entries = {str(i): dict(T_src=1.0) for i in range(71)}
    with pytest.raises(ValueError):
        claim(tmp_path, "digest", entries)
    entries["71"] = dict(T_src=1.0)
    claim(tmp_path, "digest", entries)
    with pytest.raises(FileExistsError):
        claim(tmp_path, "digest", entries)


def test_statistics():
    def rows(f):
        return [
            dict(
                sample_id=str(i),
                domain=f,
                label=i % 2,
                platform="p",
                fine_grained_label=i % 2,
                prediction=i % 2,
                calibrated_logit=2 * i - 1,
                calibrated_p_fake=0.25 + 0.5 * i,
                doc_gates=None,
            )
            for i in range(2)
        ]

    data = {
        s: {
            f: {m: rows(f) for m in (plan.REPEATS if s != 2021 else (*plan.REPEATS, *plan.PROBES, "V3_full"))}
            for f in plan.TOPICS
        }
        for s in (2021, 2022, 2023)
    }
    out = summarize(data)
    assert len(out["main_2021"]) == 10 and out["three_seed"]["G1"]["accuracy"]["sample_sd"] == 0
    assert out["patterns"] == 64 and out["draws"] == 20000
    assert out["contrasts"][2021]["G1-A0"]["macro_f1"]["exact_p_two_sided"] == 1
    with pytest.raises(ValueError):
        ensemble([rows("a"), rows("b"), rows("a")])
