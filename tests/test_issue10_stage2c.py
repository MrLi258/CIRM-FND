"""Revision 6 software gates. Synthetic fixtures are not study results."""

import copy
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from tests.test_issue10_stage0 import _TinyBackbone
from issue10.stage2b_model import CIRMv2Stage2BModel, compute_stage2b_loss, is_adapter
from issue10.stage2c_runner import (
    sampler_for,
    stage2c_roots,
    seed_all,
    build_stage2b_model,
    frozen_snapshot,
    verify_freeze,
    FOLDS,
    EN_FOLDS,
)
from issue10.stage2c_preflight import config
from issue10.stage2c_calibration import fit_source_temperature, audit_temperature
from issue10.status_io import read_json
from issue10.data import load_split_records

torch.set_num_threads(1)


def test_calibration():
    z = np.array([-8.0] * 10 + [8.0] * 10)
    y = np.array([0] * 8 + [1] * 2 + [0] * 2 + [1] * 8)
    t = fit_source_temperature(z, y)
    assert t == pytest.approx(8 / np.log(4), rel=1e-6)
    audit = audit_temperature(z, y, t)
    for k in ("bce", "ece"):
        assert audit["raw"][k] > audit["calibrated"][k]
    for k in ("accuracy", "macro_f1", "auroc", "f1_real", "f1_fake"):
        assert audit["raw"][k] == audit["calibrated"][k]
    assert (
        audit_temperature([-1000, -900, -0.0, 0.0, 900, 1000], [0, 1, 0, 1, 0, 1], 0.25)["prediction_changes"]
        == 0
    )


@pytest.mark.parametrize("z,y", [([], []), ([1], [2]), ([float("nan")], [0]), ([1, 2], [0])])
def test_reject_bad_source(z, y):
    with pytest.raises(ValueError):
        fit_source_temperature(z, y)


def test_two_pools_and_resume():
    tr = SimpleNamespace(
        records=[dict(domain="large")] * 1024 + [dict(domain="small")] * 32,
        domain_mapping={"large": 0, "small": 1},
    )
    cfg = config("en3", "covid", 2021)
    sampler = sampler_for(tr, cfg)
    for _ in range(120):
        ix = sampler.next()
        assert len(ix) == 32 and sum(i >= 1024 for i in ix) == 16
    other = sampler_for(tr, cfg)
    other.load_state_dict(sampler.state_dict())
    assert sampler.next() == other.next()


def test_train_seed_isolated():
    roots = stage2c_roots()
    base = _TinyBackbone(n_layers=12)

    def realization(seed):
        cfg = config("weibo21", "disasters", seed)
        seed_all(seed)
        m = build_stage2b_model(
            copy.deepcopy(base),
            SimpleNamespace(pad_token_id=0),
            dict(cfg, use_bf16=False),
            torch.device("cpu"),
            grad_checkpointing=False,
        )
        src = [
            load_split_records(roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"], s)
            for s in ("source_train", "source_val")
        ]
        a = m.moe_adapters[0]
        return (
            a.lora_a,
            a.router_weight,
            sampler_for(SimpleNamespace(records=src[0][0]), cfg).next(),
            [x[2] for x in src],
        )

    a, b = realization(2022), realization(2023)
    assert not torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])
    assert a[2] != b[2] and a[3] == b[3]


def test_matrix():
    plan = read_json(stage2c_roots().report.parent / "stage2b/run_plan.json")
    for fold in FOLDS:
        old = next(
            j["cfg"] for j in plan["jobs"] if j["cfg"]["target_domain"] == fold and j["cfg"]["cell"] == "G1"
        )
        for seed in (2022, 2023):
            assert config("weibo21", fold, seed) == dict(old, seed=seed)
    for fold in EN_FOLDS:
        cfg = config("en3", fold, 2021)
        assert [
            cfg[k]
            for k in (
                "num_domains",
                "batch_size",
                "max_steps_per_epoch",
                "max_epochs",
                "patience",
                "cosine_epochs",
                "eval_batch",
                "cf_lexicon_top_k",
                "adapter_lr",
                "ortho_w_weight",
            )
        ] == [2, 32, 120, 15, 4, 12, 64, 200, 2e-4, 0.5]
    with pytest.raises(ValueError):
        config("weibo21", "finance", 2021)


@pytest.mark.parametrize(
    "dataset,fold,seed,pad", [("weibo21", "finance", 2022, 0), ("en3", "covid", 2021, 1)]
)
def test_frozen_reload(dataset, fold, seed, pad, tmp_path):
    cfg = dict(config(dataset, fold, seed), use_bf16=False)
    seed_all(seed)
    base = _TinyBackbone(n_layers=12)

    def build():
        return build_stage2b_model(
            copy.deepcopy(base),
            SimpleNamespace(pad_token_id=pad),
            cfg,
            torch.device("cpu"),
            grad_checkpointing=False,
        )

    model = build()
    assert isinstance(model, CIRMv2Stage2BModel)
    assert all(not p.requires_grad for n, p in model.encoder.named_parameters() if not is_adapter(n))
    witness = frozen_snapshot(model)
    docs = [[[4, 2, 3]], [[4, 3, 2], [4, 4, 2]]]
    device = torch.device("cpu")
    out = model.forward_chunks(docs, device)
    other = model.forward_chunks(docs[:1], device)
    loss, _ = compute_stage2b_loss(
        model,
        out,
        torch.tensor([0, 1]),
        torch.tensor([0, 1]),
        cfg["num_domains"],
        view2_out=other,
        view2_idx=torch.tensor([0]),
        domain_loss_mode="sample_mean",
    )
    loss.backward()
    torch.optim.AdamW(model.build_llrd_param_groups()).step()
    assert torch.count_nonzero(model.moe_adapters[0].lora_b)
    frozen = verify_freeze(model, witness)
    assert frozen["emb_delta"] == frozen["base_encoder_max_delta"] == 0.0
    logits = model.eval().forward_chunks(docs, device).logits
    path = tmp_path / "best.pt"
    torch.save(model.trainable_state_dict(), path)
    fresh = build().eval()
    fresh.load_trainable_state_dict(torch.load(path, weights_only=True))
    reload_max_abs_logit_diff = (fresh.forward_chunks(docs, device).logits - logits).abs().max().item()
    assert reload_max_abs_logit_diff == 0.0


def test_exclusive_target(tmp_path):
    from issue10.eval_stage2c import claim_target, check_pair
    from issue10.status_io import sha, write_json

    roots = SimpleNamespace(report=tmp_path, out=tmp_path)
    (tmp_path / "fixture").mkdir()
    best = tmp_path / "fixture/best.pt"
    best.write_bytes(b"fixture")
    write_json(tmp_path / "run_plan.json", {})
    lock = tmp_path / "source_lock.json"
    write_json(
        lock,
        dict(plan_sha256=sha(tmp_path / "run_plan.json"), inputs={"fixture": {"best_sha256": sha(best)}}),
    )
    claim_target(roots, dict(id="fixture"), sha(lock))
    with pytest.raises(FileExistsError):
        claim_target(roots, dict(id="fixture"), sha(lock))
    with pytest.raises(ValueError):
        check_pair([dict(sample_id="a", label=0)], [dict(sample_id="b", label=0)])


def test_budget_stop(tmp_path):
    from issue10.resources import GPULedger, BudgetStop

    ledger = GPULedger(SimpleNamespace(out=tmp_path), preflight_seconds=61199, budget_seconds=61200)
    with pytest.raises(BudgetStop):
        ledger.claim("train", "test", "test")


def test_paired_estimands():
    from issue10.eval_stage2c import paired

    pairs = {f: [[0, 0, 0, 1, 0, 0], [1, 1, 1, 0, 1, 1]] * 4 for f in FOLDS}
    result = paired(pairs)
    assert result["single_model_seed_mean"]["delta"] == pytest.approx(-1 / 3)
    assert result["probability_ensemble"]["delta"] == 0.0


def test_continuation_lock(tmp_path):
    from issue10.stage2c_runner import (
        CONTINUATION_FILE, MEMORY_OVERRIDE, continuation_metadata, load_continuation, verify_code,
    )
    from issue10.status_io import sha, write_json

    roots = SimpleNamespace(report=tmp_path, code=tmp_path)
    assert load_continuation(roots, "plan") is None
    path = tmp_path / CONTINUATION_FILE
    lock = dict(
        task_revision=6, continuation_revision=1, status="locked", base_plan_sha256="plan",
        continuation_code_ref="a" * 40, en3_execution_memory_override=MEMORY_OVERRIDE,
        authorized_train_budget_seconds=73800, authorized_total_gpu_budget_seconds=77400,
        probe_seconds=25, source_hashes={"unchanged": "old"},
    )
    write_json(path, lock)
    assert load_continuation(roots, "plan") == lock
    metadata = continuation_metadata(roots, lock, dict(dataset="en3"))
    assert metadata["continuation_lock_sha256"] == sha(path)
    assert metadata["execution_memory_override"] == dict(grad_checkpointing=True, encoder_token_budget=2048)
    assert continuation_metadata(roots, lock, dict(dataset="weibo21"))["execution_memory_override"] is None
    for change in [
        dict(status="draft"), dict(base_plan_sha256="other"), dict(authorized_train_budget_seconds=73801),
        dict(authorized_total_gpu_budget_seconds=77401), dict(en3_execution_memory_override={}),
    ]:
        write_json(path, dict(lock, **change))
        with pytest.raises(RuntimeError):
            load_continuation(roots, "plan")
    for hashes in [{}, {"other": "old"}, {"unchanged": "new"}]:
        with pytest.raises(RuntimeError):
            verify_code(roots, lock, dict(lock, source_hashes=hashes))


def test_continuation_accounting(tmp_path):
    from issue10.resources import GPULedger
    from issue10.stage2c_runner import apply_continuation, retry_ids
    from issue10.status_io import write_json

    roots = SimpleNamespace(out=tmp_path)
    phases = [dict(run_id="g", status="budget_stopped", seconds=61000)]
    write_json(tmp_path / "gpu_ledger.json", dict(
        budget_seconds=61200, active=None, phases=phases, preflight_seconds=200,
    ))
    for _ in range(2):
        ledger = GPULedger(roots, budget_seconds=73800)
        apply_continuation(ledger, dict(probe_seconds=25), "sealed")
        assert ledger.data["budget_seconds"] == 73800
        assert ledger.remaining() == 12575
    with pytest.raises(RuntimeError):
        apply_continuation(ledger, {}, "different")
    assert list(retry_ids(phases, "g", 1)) == [1, 2]
    assert list(retry_ids(phases, "other", 1)) == [0, 1]
    phases.append(dict(run_id="g", status="failed"))
    assert list(retry_ids(phases, "g", 1)) == [2]
    phases.append(dict(run_id="g", status="interrupted"))
    assert not retry_ids(phases, "g", 1)


def test_balance_preserved_across_encoder_buckets():
    from issue10.stage2c_runner import primary_forward

    seed_all(2021)
    cfg = dict(config("en3", "gossipcop", 2021), use_bf16=False, encoder_token_budget=20,
               router_noise_std=0., drop_expert_prob=0., dropout=0., lora_dropout=0.)
    device = torch.device("cpu")
    model = build_stage2b_model(
        _TinyBackbone(n_layers=12), SimpleNamespace(pad_token_id=1), cfg, device, grad_checkpointing=True,
    )
    docs = [[[4, 5, 6, 3], [7, 6]], [[3, 4, 5, 6, 7]], [[2, 4, 3], [3, 4, 5, 6, 7]]]
    results = []
    for budget in (20, 10):
        model.zero_grad(set_to_none=True)
        model.encoder_token_budget = budget
        out = primary_forward(model, docs, device, cfg)
        out.bal_loss.backward()
        results.append((out.bal_loss.detach(), model.moe_adapters[0].router_weight.grad.clone()))
    assert results[0][1].abs().max() > 0
    torch.testing.assert_close(results[0], results[1], atol=1e-6, rtol=1e-5)

def test_r2_charge_and_attempt_identity(tmp_path):
    from issue10.resources import GPULedger
    from issue10.stage2c_runner import R1, MEMORY_OVERRIDE, CONTINUATION_FILE, apply_continuation
    from issue10.eval_stage2c import verify_attempts
    from issue10.status_io import write_json, sha

    roots = SimpleNamespace(out=tmp_path, report=tmp_path)
    ledger = GPULedger(roots, budget_seconds=76500, preflight_seconds=50)
    lock = dict(continuation_revision=2, prior_continuation_locks=[R1],
                en3_execution_memory_override=MEMORY_OVERRIDE, continuation_code_ref="a" * 40,
                resume_sha256="b" * 64, resume_epoch=10, resume_step=1200, resume_stale=3)
    path = tmp_path / CONTINUATION_FILE
    write_json(path, lock)
    with pytest.raises(RuntimeError):
        apply_continuation(ledger, lock, sha(path))
    ledger.data["continuation_lock_sha256"] = R1["sha256"]
    apply_continuation(ledger, lock, sha(path))
    assert ledger.remaining() == 76450
    first = dict(retry_id=0, status="budget_stopped", continuation_lock_sha256=R1["sha256"],
                 continuation_code_ref=R1["continuation_code_ref"], execution_memory_override=MEMORY_OVERRIDE)
    last = dict(first, retry_id=1, status="completed", continuation_lock_sha256=sha(path),
                continuation_code_ref=lock["continuation_code_ref"], resumed_from_epoch=10,
                resumed_from_step=1200, resumed_stale=3, resume_sha256=lock["resume_sha256"])
    cfg = dict(dataset="en3", target_domain="politifact")
    verify_attempts(roots, lock, cfg, [first, last])
    for bad in ([last], [first, dict(last, resumed_stale=2)],
                [dict(first, continuation_lock_sha256=sha(path)), last],
                [first, dict(last, continuation_code_ref=R1["continuation_code_ref"])]):
        with pytest.raises(ValueError):
            verify_attempts(roots, lock, cfg, bad)
