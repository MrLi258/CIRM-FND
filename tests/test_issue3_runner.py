"""CPU failure-path checks for costly or scientifically irreversible runner actions."""

import json

import pytest
import torch

from cirm_attempts import runner
from cirm_attempts.assets import Roots, read_json, sha, write_json
from cirm_attempts.resources import BudgetExceeded


@pytest.fixture
def case(tmp_path):
    roots = Roots(tmp_path / "code", tmp_path / "protected", tmp_path / "run", tmp_path / "archive")
    roots.reports.mkdir(parents=True)
    roots.run.mkdir()
    job = {"id": "test_run", "cfg": {}}
    manifest = roots.reports / job["id"] / "run_manifest.json"
    write_json(manifest, {"status": "not_run", "attempts": []})
    return roots, job, manifest


def forbid_cuda(monkeypatch):
    monkeypatch.setattr(runner, "cuda_device", lambda: pytest.fail("Gate failed: CUDA was reached"))
    monkeypatch.setattr(runner, "job_identity", lambda *_: {"test": "identity"})
    monkeypatch.setattr(runner, "source_identity", lambda *_: {"test": "source"})


def test_formal_retry_limit_is_checked_before_cuda(case, monkeypatch):
    roots, job, path = case
    write_json(path, {"status": "failed", "attempts": [{"retry_id": 0}, {"retry_id": 1}]})
    forbid_cuda(monkeypatch)
    with pytest.raises(BudgetExceeded, match="one formal"):
        runner.train_job(roots, {}, job, None)


def test_changed_recovery_identity_is_rejected_before_cuda(case, monkeypatch):
    roots, job, path = case
    write_json(path, {"status": "failed", "attempts": [{"retry_id": 0}], "identity": {"test": "different"}})
    forbid_cuda(monkeypatch)
    with pytest.raises(RuntimeError, match="modified execution identity"):
        runner.train_job(roots, {}, job, None)


def test_cumulative_smoke_step_limit_is_checked_before_cuda(case, monkeypatch):
    roots, job, _ = case
    write_json(roots.reports / job["id"] / "smoke.json", {
        "passed": False, "optimizer_steps_reserved": 20, "attempts": []})
    forbid_cuda(monkeypatch)
    with pytest.raises(BudgetExceeded, match="smoke optimizer-step cap"):
        runner.smoke_job(roots, {}, job, None)


def test_target_lock_prevents_later_training(case, monkeypatch):
    roots, job, _ = case
    write_json(roots.reports / "target_evaluation_lock.json", {"completed": [], "missing": [{"run_id": job["id"]}]})
    forbid_cuda(monkeypatch)
    with pytest.raises(RuntimeError, match="[Tt]arget|locked"):
        runner.train_job(roots, {}, job, None)


def test_target_lock_prevents_later_smoke(case, monkeypatch):
    roots, job, _ = case
    write_json(roots.reports / "target_evaluation_lock.json", {"completed": [], "missing": [{"run_id": job["id"]}]})
    forbid_cuda(monkeypatch)
    with pytest.raises(RuntimeError, match="[Tt]arget|locked"):
        runner.smoke_job(roots, {}, job, None)


def test_setup_error_is_persisted_as_failed_attempt(case, monkeypatch):
    roots, job, path = case
    monkeypatch.setattr(runner, "job_identity", lambda *_: {"test": "identity"})
    monkeypatch.setattr(runner, "cuda_device", lambda: (_ for _ in ()).throw(RuntimeError("synthetic unavailable device")))
    with pytest.raises(RuntimeError, match="synthetic unavailable"):
        runner.train_job(roots, {}, job, None)
    state = read_json(path)
    assert state["status"] == "failed"
    assert state["attempts"][-1]["status"] == "failed"
    assert "synthetic unavailable" in state["error"]


def test_best_payload_identity_rejected_before_model_construction(case, monkeypatch):
    roots, job, path = case
    checkpoint_path = roots.run / job["id"] / "best.pt"
    checkpoint_path.parent.mkdir()
    torch.save({"identity": {"test": "wrong"}, "checkpoint_role": "best"}, checkpoint_path)
    write_json(path, {"status": "completed", "best": {"path": str(checkpoint_path), "sha256": sha(checkpoint_path)}})
    monkeypatch.setattr(runner, "job_identity", lambda *_: {"test": "expected"})
    monkeypatch.setattr(runner, "Model", lambda *_: pytest.fail("Identity checked too late"))
    with pytest.raises(RuntimeError, match="identity mismatch"):
        runner.load_best(roots, {}, job, torch.device("cpu"))


def test_target_lock_requires_completed_best_diagnostics(case):
    roots, job, path = case
    write_json(path, {"status": "completed"})
    with pytest.raises(RuntimeError, match="diagnostics missing"):
        runner.lock_target_set(roots, {"jobs": [job]}, partial_reason=None)
