"""Failure-path CPU checks for isolation and finite resource limits."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from cirm_attempts.assets import Roots, Split, read_json
from cirm_attempts import resources as r


@pytest.fixture
def roots(tmp_path):
    value = Roots(tmp_path / 'code', tmp_path / 'protected', tmp_path / 'run', tmp_path / 'archive')
    value.run.mkdir(parents=True)
    value.reports.mkdir(parents=True)
    return value


def test_asset_root_cannot_be_output_root(tmp_path):
    with pytest.raises(ValueError, match='isolated'):
        Roots.create(tmp_path, tmp_path / 'outputs')


def test_target_access_rejected_before_data_or_encoder(roots):
    with pytest.raises(RuntimeError, match='locked evaluation'):
        Split(roots, {}, 'target_test', None)


def test_busy_gpu_records_wait_and_never_enters(roots, monkeypatch):
    protected = [{'pid': 123, 'command': 'python old_training.py'}]
    monkeypatch.setattr(r, 'external_jobs', lambda: protected)
    ledger = r.GPULedger(roots)
    entered = False
    with pytest.raises(RuntimeError, match='waiting_for_resource'):
        with ledger.session('smoke'):
            entered = True
    assert not entered
    assert ledger.state['gpu_seconds_used'] == 0
    assert ledger.state['active'] is None
    assert read_json(roots.reports / 'resource_wait.json')['processes'] == protected


def test_disk_floor_reserves_new_atomic_copy(roots, monkeypatch):
    monkeypatch.setattr(r.shutil, 'disk_usage', lambda _: SimpleNamespace(free=r.FREE_FLOOR+r.ATOMIC_MARGIN+1024))
    r.check_storage(roots, extra=1024)
    with pytest.raises(r.BudgetExceeded, match='floor'):
        r.check_storage(roots, extra=1025)


def test_asset_cap_counts_report_and_run_files(roots, monkeypatch):
    (roots.run / 'best').write_bytes(b'x'*9)
    (roots.reports / 'cache').write_bytes(b'x'*5)
    monkeypatch.setattr(r, 'ASSET_BYTES', 20)
    monkeypatch.setattr(r.shutil, 'disk_usage', lambda _: SimpleNamespace(free=2**40))
    assert r.check_storage(roots, extra=6)['asset_bytes'] == 14
    with pytest.raises(r.BudgetExceeded, match='20 GiB'):
        r.check_storage(roots, extra=7)


def test_checkpoint_rejects_protected_destination_before_write(roots):
    with pytest.raises(RuntimeError, match='outside isolated'):
        r.save_checkpoint(roots, roots.asset / 'best.pt', {})
    assert not roots.asset.exists()


def test_hard_cap_blocks_session_before_enter(roots, monkeypatch):
    monkeypatch.setattr(r, 'external_jobs', lambda: [])
    monkeypatch.setattr(r, 'check_storage', lambda *_: {})
    ledger = r.GPULedger(roots)
    ledger.state['gpu_seconds_used'] = r.GPU_SECONDS
    with pytest.raises(r.BudgetExceeded, match='48 GPU'):
        with ledger.session('train'):
            pytest.fail('Budget gate entered')


def test_dead_session_charges_until_reserved_deadline(roots, monkeypatch):
    import psutil
    monkeypatch.setattr(psutil, 'pid_exists', lambda _: False)
    monkeypatch.setattr(r.time, 'time', lambda: 5000)
    path = roots.reports / 'resource_ledger.json'
    path.write_text(json.dumps({'gpu_seconds_used': 3, 'sessions': [], 'active':
        {'pid': 123, 'process_created': 1, 'started_unix': 10, 'deadline_unix': 110}}), encoding='utf-8')
    ledger = r.GPULedger(roots)
    assert ledger.state['gpu_seconds_used'] == 103
    assert ledger.state['active'] is None
    assert ledger.state['sessions'][0]['status'] == 'crash_charged_conservatively'


def test_live_session_cannot_be_reconciled_as_dead(roots):
    import psutil
    path = roots.reports / 'resource_ledger.json'
    path.write_text(json.dumps({'gpu_seconds_used': 0, 'sessions': [], 'active':
        {'pid': os.getpid(), 'process_created': psutil.Process().create_time(),
         'started_unix': 1, 'deadline_unix': 100}}), encoding='utf-8')
    with pytest.raises(RuntimeError, match='still active'):
        r.GPULedger(roots)


def test_own_worker_lock_releases(roots):
    with r.exclusive(roots):
        assert (roots.run / 'issue-3.lock').exists()
    with r.exclusive(roots):
        pass
