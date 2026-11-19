"""Publish single-writer Issue 6 status files atomically on a live Windows desktop."""
import json
import os
import time
from pathlib import Path


# A reader of the old snapshot can temporarily block replacement on Windows.
# Eight retries total 2.55 s of sleep. A persistent filesystem fault still stops the run.
_REPLACE_DELAYS = (.01, .02, .04, .08, .16, .32, .64, 1.28)
_WINDOWS_REPLACE_ERRORS = {5, 32, 33}  # access denied, sharing violation, lock violation


def write_json(path, value):
    """Write one complete candidate, then retry only its atomic publication."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary.write_text(payload, encoding="utf-8")

    for attempt in range(len(_REPLACE_DELAYS) + 1):
        try:
            os.replace(temporary, path)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in _WINDOWS_REPLACE_ERRORS or attempt == len(_REPLACE_DELAYS):
                raise
            time.sleep(_REPLACE_DELAYS[attempt])
