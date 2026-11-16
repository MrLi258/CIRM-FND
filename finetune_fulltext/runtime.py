"""Use the archived downstream code without altering the frozen runners."""

import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/dual_domain_20261112/runtime_source"
PROFILE = "finetune_fulltext_v1"
CAMPAIGN = ROOT / "reports/finetune_fulltext_20261113"
RUNS = ROOT / "outputs" / PROFILE


def load_archive():
    if "common.io" in sys.modules and Path(sys.modules["common.io"].__file__).parent != ARCHIVE / "common":
        raise RuntimeError("Fine-tuning must run in a fresh process with the archived downstream code")
    sys.path.insert(0, str(ARCHIVE))
    from common import io, registry

    io.ROOT = ROOT
    registry.ROOT = ARCHIVE


@contextmanager
def single_worker(path):
    """Windows releases this byte lock if its owning process exits."""
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            raise RuntimeError(f"Another process already owns {path.name}") from e
        yield
