"""Cross-process locks for shared metadata; no model or numerical changes."""
from contextlib import contextmanager
from functools import wraps
import os
import time
from common.io import ROOT


@contextmanager
def shared_lock(name):
    folder = ROOT / "cache/runtime_locks"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (name + ".lock")).open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def serialized(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with shared_lock(name):
                return fn(*args, **kwargs)
        return wrapped
    return decorate
