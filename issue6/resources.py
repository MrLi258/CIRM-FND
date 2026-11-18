"""Local Issue 6 accounting, storage admission and exclusive queue ownership."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from cirm_attempts.assets import now, read_json
from .status_io import write_json

GIB = 2**30
TRAIN_SECONDS = 44 * 3600
CLOSE_SECONDS = 15 * 60
DEFAULT_BEST = 560 * 2**20
DEFAULT_LAST = 1630 * 2**20
METADATA_MARGIN = 2 * 2**20


class BudgetStop(RuntimeError):
    pass


@dataclass(frozen=True)
class Roots:
    code: Path
    asset: Path
    run: Path
    archive: Path

    @classmethod
    def create(cls):
        code = Path(__file__).resolve().parents[1]
        return cls(code, code.parent / "experiments", code / "outputs/issue-6",
                   code / "reports/dual_domain_20261112/runtime_source")

    @property
    def reports(self):
        return self.code / "reports/issue-6"

    def as_dict(self):
        return {k: str(v) for k, v in vars(self).items()}


@contextlib.contextmanager
def ownership(roots):
    roots.run.mkdir(parents=True, exist_ok=True)
    with (roots.run / "issue-6.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if not handle.tell():
            handle.write(b"1")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def process_identity(pid=None):
    import psutil
    process = psutil.Process(pid)
    return {"pid": process.pid, "created_unix": process.create_time(),
            "cmdline": process.cmdline(), "parent_pid": process.ppid()}


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


class Storage:
    def __init__(self, roots, plan):
        self.roots = roots
        self.formal_outputs = [roots.run / job["id"] for job in plan.get("jobs", [])
                               if job["action"] == "train" and plan.get("status") == "locked"]
        registered = [roots.run, roots.reports, *(Path(p) for p in plan.get("additional_asset_roots", []))]
        distinct = sorted({p.resolve() for p in registered}, key=lambda p: len(p.parts))
        self.paths = [p for i, p in enumerate(distinct) if not any(p.is_relative_to(a) for a in distinct[:i])]
        # The independent checkout itself also occupies new disk space. Scan its
        # fixed files once per owner/worker and account for dynamic run/report
        # roots on every admission. External read-only inputs are never copied.
        self.checkout_bytes = sum(p.stat().st_size for p in roots.code.rglob("*") if p.is_file()
                                  and not any(p.is_relative_to(base) for base in self.paths))
        self.checkout_bytes += int(plan.get("additional_initial_bytes", 0))
        if any(p.drive != roots.run.drive for p in self.paths):
            raise ValueError("Separate output volumes require separate free-space accounting")
        sizes = read_json(self.sizes_file) if self.sizes_file.exists() else {}
        self.best = max(DEFAULT_BEST, int(sizes.get("best", 0)))
        self.last = max(DEFAULT_LAST, int(sizes.get("last", 0)))
        self.peak = sizes.get("peak", 0)

    @property
    def sizes_file(self):
        return self.roots.run / "storage.json"

    def check(self, extra=METADATA_MARGIN, future=0):
        used = self.checkout_bytes
        for root in self.paths:
            if root.is_file():
                used += root.stat().st_size
            else:
                used += sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        free = shutil.disk_usage(self.roots.run).free
        reserve = max(GIB, self.best + self.last)
        projected = max(extra, future)
        if self.formal_outputs:
            # Once the queue is locked, preserve room for every still-missing
            # best plus the peak atomic save of a best or last in any later run.
            missing_best = sum(not (folder / "best.pt").exists() for folder in self.formal_outputs)
            held_last = sum(p.stat().st_size for folder in self.formal_outputs
                            for p in (folder / "last.pt",) if p.is_file())
            # A full tmp is already included in 'used' during post-write checks.
            held_tmp = sum(p.stat().st_size for folder in self.formal_outputs
                           for p in (folder / "last.pt.tmp",folder / "best.pt.tmp") if p.is_file())
            peak = missing_best*self.best + self.last + max(self.best,self.last)
            projected = max(projected, peak - held_last - held_tmp)
        if used + projected > 20 * GIB or free - projected < 25 * GIB + reserve:
            raise BudgetStop(f"storage limit: used={used}, incremental={projected}, free={free}, reserve={reserve}")
        self.peak = max(self.peak, used)
        return dict(used=used, minimum_free=25*GIB, free=free, measured_peak=self.peak, margin=reserve)

    def checkpoint(self, path, payload, role):
        import torch
        from cirm_attempts.resources import tensor_bytes
        if role not in {"best", "last"} or not path.resolve().is_relative_to(self.roots.run):
            raise ValueError("Invalid checkpoint destination")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        estimate = int(tensor_bytes(payload) * 1.03) + 8 * 2**20
        setattr(self, role, max(getattr(self, role), estimate))
        self.check(extra=estimate + METADATA_MARGIN)
        if temporary.exists():
            raise RuntimeError(f"Unreconciled temporary checkpoint {temporary}")
        torch.save(payload, temporary)
        size = temporary.stat().st_size
        setattr(self, role, max(getattr(self, role), size))
        measured = self.check()
        os.replace(temporary, path)
        write_json(self.sizes_file, {**measured, "registered_roots": list(map(str,self.paths)),
                                    "best": self.best, "last": self.last, "peak": self.peak})
        return size


class Ledger:
    """Serial owner charges startup through exit. A stale active stage is charged conservatively."""
    def __init__(self, roots, initial):
        self.path = roots.run / "gpu_ledger.json"
        self.initial = float(initial)
        if not 0 <= self.initial <= 2 * 1200:
            raise ValueError("Invalid two-fold preflight charge")
        self.data = read_json(self.path) if self.path.exists() else {"phases": [], "active": None}
        if self.data.get("active"):
            old = self.data["active"]
            # If an owner died, do not assume the child vanished. Hard deadline is absolute.
            if time.time() < old["deadline"]:
                import psutil
                for process in psutil.process_iter(["pid","cmdline"]):
                    try:
                        if old["claim"] in (process.info["cmdline"] or []):
                            raise RuntimeError("Previous worker still owns this attempt")
                    except (psutil.AccessDenied, psutil.NoSuchProcess):
                        continue
            self.finish("interrupted", until=min(time.time(), old["deadline"]))

    def spent(self):
        return self.initial + sum(row["seconds"] for row in self.data["phases"])

    def claim(self, stage, run_id, claim):
        if self.data["active"] is not None:
            raise RuntimeError("Concurrent GPU stage forbidden")
        remaining = TRAIN_SECONDS - self.spent()
        if remaining <= CLOSE_SECONDS:
            raise BudgetStop("44h training allowance has entered its final save reserve")
        start = time.time()
        self.data["active"] = {"stage":stage, "run_id":run_id, "claim":claim, "started_at":now(),
                               "start":start, "deadline":start + remaining}
        self.data["preflight_seconds"] = self.initial
        write_json(self.path, self.data)
        return self.data["active"]

    def finish(self, status, until=None):
        stage = self.data["active"]
        stage.update(ended_at=now(), status=status, seconds=max(0., (time.time() if until is None else until) - stage["start"]))
        self.data["phases"].append(stage)
        self.data["active"] = None
        self.data["charged_seconds"] = self.spent()
        write_json(self.path,self.data)


class Guard:
    def __init__(self, deadline, storage, save_seconds=120.):
        self.deadline = deadline
        self.storage = storage
        self.save_seconds = save_seconds
        self.longest_step = 0.
        # This is in the actual interpreter doing GPU work, including when a venv
        # redirector is its direct parent. Only this worker exits at the hard cap.
        self.watchdog = threading.Timer(max(0., deadline-time.time()), os._exit, (75,))
        self.watchdog.daemon = True
        self.watchdog.start()

    def check(self, seconds=0., *, future=0):
        if time.time() + max(seconds,self.longest_step) + max(CLOSE_SECONDS,self.save_seconds) >= self.deadline:
            raise BudgetStop("44h cap: next work unit plus measured save/normal-exit reserve will not fit")
        self.storage.check(future=future)
