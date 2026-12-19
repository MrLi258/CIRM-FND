"""Windows-safe atomic JSON I/O, hashing and +08:00 timestamps for Issue #10."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path

TZ = dt.timezone(dt.timedelta(hours=8))
_REPLACE_DELAYS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28)
_WINDOWS_REPLACE_ERRORS = {5, 32, 33}  # access denied, sharing violation, lock violation


def now() -> str:
    return dt.datetime.now(TZ).isoformat()


def iso(stamp: float) -> str:
    return dt.datetime.fromtimestamp(stamp, TZ).isoformat()


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value) -> None:
    """Write complete candidate then retry atomic replacement on transient Windows locks."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp.write_text(payload, encoding="utf-8")
    for attempt in range(len(_REPLACE_DELAYS) + 1):
        try:
            os.replace(tmp, p)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in _WINDOWS_REPLACE_ERRORS or attempt == len(_REPLACE_DELAYS):
                raise
            time.sleep(_REPLACE_DELAYS[attempt])


def append_jsonl(path: str | Path, row: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    for attempt in range(len(_REPLACE_DELAYS) + 1):
        try:
            os.replace(tmp, p)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in _WINDOWS_REPLACE_ERRORS or attempt == len(_REPLACE_DELAYS):
                raise
            time.sleep(_REPLACE_DELAYS[attempt])


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
