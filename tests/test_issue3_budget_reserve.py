"""The hard budget and finalization reserve have separate, testable boundaries."""
import pytest

from cirm_attempts.assets import Roots, read_json, write_json
from cirm_attempts.resources import BudgetExceeded, GPULedger
from cirm_attempts.runner import lock_target_set, train_job


def roots_at(tmp_path):
    roots = Roots(tmp_path / "code", tmp_path / "assets", tmp_path / "runs", tmp_path / "archive")
    roots.run.mkdir()
    return roots


def test_optimizer_reserve_creates_stop_but_diagnostics_is_allowed(tmp_path):
    roots = roots_at(tmp_path)
    ledger = GPULedger(roots)
    with pytest.raises(BudgetExceeded, match="finalization reserve"):
        ledger._training_reserve("train", 46 * 3600)
    assert read_json(roots.reports / "attempt_stop.json")["reason_code"] == "finalization_time_reserve"
    ledger._training_reserve("diagnose", 46 * 3600)


def test_reserved_partial_set_can_be_locked_before_hard_cap(tmp_path):
    roots = roots_at(tmp_path)
    write_json(roots.reports / "attempt_stop.json", {"reason_code": "finalization_time_reserve", "conservative_seconds_used": 46 * 3600})
    write_json(roots.reports / "run_plan.json", {})
    write_json(roots.reports / "probe_protocol.json", {})
    job = {"id": "missing", "cfg": {}}
    write_json(roots.reports / "missing/run_manifest.json", {"status": "not_run"})
    result = lock_target_set(roots, {"jobs": [job], "execution_code_ref": "a" * 40}, "finalization_time_reserve")
    assert result["completed"] == [] and len(result["missing"]) == 1


def test_reserve_stop_does_not_consume_an_extra_retry(tmp_path):
    roots = roots_at(tmp_path)
    write_json(roots.reports / "attempt_stop.json", {"reason_code": "finalization_time_reserve"})
    path = roots.reports / "test/run_manifest.json"
    write_json(path, {"status": "budget_stopped", "attempts": [{"status": "budget_stopped", "retry_id": 0}]})
    with pytest.raises(BudgetExceeded, match="no additional formal retry"):
        train_job(roots, {}, {"id": "test", "cfg": {}}, None)
    assert len(read_json(path)["attempts"]) == 1


def test_watchdog_exits_own_process_even_if_ledger_write_fails(tmp_path, monkeypatch):
    from cirm_attempts import resources
    roots = roots_at(tmp_path)
    ledger = GPULedger(roots)
    callbacks = []

    class FakeThread:
        def __init__(self, target, **kwargs):
            callbacks.append(target)
        def start(self):
            pass
        def join(self, **kwargs):
            pass

    class ExitCalled(BaseException):
        pass

    monkeypatch.setattr(resources, "external_jobs", lambda: [])
    monkeypatch.setattr(resources.threading, "Thread", FakeThread)
    with ledger.session("diagnose", "test"):
        pass
    monkeypatch.setattr(ledger.stop, "wait", lambda _: False)
    monkeypatch.setattr(resources, "write_json", lambda *_: (_ for _ in ()).throw(OSError("simulated full disk")))
    exits = []

    def fake_exit(code):
        exits.append(code)
        raise ExitCalled()

    monkeypatch.setattr(resources.os, "_exit", fake_exit)
    with pytest.raises(ExitCalled):
        callbacks[0]()
    assert exits == [124]
