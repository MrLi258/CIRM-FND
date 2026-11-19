"""Regression tests for publishing a live status snapshot while it is being read."""
import json
import os

import pytest

from issue6 import status_io


def windows_error(code):
    error = PermissionError("Windows file access error")
    error.winerror = code
    return error


@pytest.mark.parametrize("code", [5, 32, 33])
def test_transient_replace_preserves_old_snapshot_until_publication(tmp_path, monkeypatch, code):
    path = tmp_path / "live.json"
    path.write_text("1")
    original_replace = os.replace
    calls = []

    def replace(source, destination):
        calls.append(source.stat().st_mtime_ns)
        assert destination.read_text() == "1"
        assert json.loads(source.read_text(encoding="utf-8")) == {"step": 2}
        if len(calls) <= 2:
            raise windows_error(code)
        return original_replace(source, destination)

    monkeypatch.setattr(status_io.os, "replace", replace)
    delays = []
    monkeypatch.setattr(status_io.time, "sleep", delays.append)
    status_io.write_json(path, {"step": 2})
    assert len(calls) == 3
    assert len(set(calls)) == 1
    assert delays == list(status_io._REPLACE_DELAYS[:2])
    assert not (tmp_path / "live.json.tmp").exists()
    assert json.loads(path.read_text(encoding="utf-8")) == {"step": 2}


@pytest.mark.parametrize("code, retryable", [(5, True), (112, False), (None, False)])
def test_replace_failure_keeps_both_files_and_raises_original_error(tmp_path, monkeypatch, code, retryable):
    path = tmp_path / "live.json"
    path.write_text("1")
    error = windows_error(code)
    calls = []

    def fail(source, destination):
        calls.append((source, destination))
        raise error

    monkeypatch.setattr(status_io.os, "replace", fail)
    delays = []
    monkeypatch.setattr(status_io.time, "sleep", delays.append)
    with pytest.raises(OSError) as caught:
        status_io.write_json(path, {"step": 2})
    assert caught.value is error
    assert len(calls) == len(delays) + 1
    assert delays == (list(status_io._REPLACE_DELAYS) if retryable else [])
    assert path.read_text() == "1"
    assert json.loads((tmp_path / "live.json.tmp").read_text(encoding="utf-8")) == {"step": 2}


@pytest.mark.skipif(os.name != "nt", reason="Windows destination sharing semantics")
def test_real_windows_reader_releases_destination_after_first_collision(tmp_path, monkeypatch):
    path = tmp_path / "live.json"
    path.write_text("1")
    with path.open("r") as reader:
        delays = []
        def release_reader(delay):
            delays.append(delay)
            assert reader.read() == "1"
            reader.close()
        monkeypatch.setattr(status_io.time, "sleep", release_reader)
        status_io.write_json(path, {"step": 2})
    assert delays == [status_io._REPLACE_DELAYS[0]]
    assert json.loads(path.read_text(encoding="utf-8")) == {"step": 2}
