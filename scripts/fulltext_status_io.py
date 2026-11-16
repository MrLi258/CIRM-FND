"""Retry atomic report updates when Windows readers temporarily block replacement."""

import os
import time


def replace_with_retry(source, target):
    delays = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0)
    for delay in (*delays, None):
        try:
            os.replace(source, target)
            return True
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            if delay is None:
                # Telemetry is optional. Preserve all checkpoint, metric and
                # result writes as mandatory; report persistent failures.
                if target.name == "live.json":
                    return False
                raise
            time.sleep(delay)
    raise AssertionError("Unreachable retry state")


def install_writer(train):
    from common.io import write_json

    def write_status(path, value):
        temp = path.with_suffix(".tmp")
        write_json(temp, value)
        replace_with_retry(temp, path)

    train.write_status = write_status
