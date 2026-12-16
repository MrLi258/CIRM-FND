"""Resource accounting, exclusive queue ownership, storage guards, and 4h Stage 0 GPU budget."""
from __future__ import annotations

import contextlib
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .status_io import now, read_json, write_json

GIB = 2**30
STAGE0_GPU_SECONDS = 4 * 3600       # Authorized Stage 0 GPU cap: 4 hours
CLOSE_RESERVE_SECONDS = 5 * 60      # Reserve 5 min for clean checkpoint save & exit
NEW_ASSET_CAP_BYTES = 15 * GIB      # Authorized new asset cap: 15 GiB
DISK_FREE_FLOOR_BYTES = 25 * GIB    # Minimum free disk floor: 25 GiB

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "PYTHONDONTWRITEBYTECODE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


class BudgetStop(RuntimeError):
    pass


@dataclass(frozen=True)
class Roots:
    code: Path
    asset: Path
    out: Path
    report: Path

    @classmethod
    def create(cls) -> "Roots":
        code = Path(__file__).resolve().parents[1]
        return cls(
            code=code,
            asset=code.parent / "experiments",
            out=code / "outputs/issue-10",
            report=code / "reports/issue-10",
        )

    def as_dict(self) -> dict[str, str]:
        return {k: str(v) for k, v in vars(self).items()}


@contextlib.contextmanager
def queue_ownership(roots: Roots):
    roots.out.mkdir(parents=True, exist_ok=True)
    lock_path = roots.out / "issue-10.lock"
    with lock_path.open("a+b") as handle:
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
            yield lock_path
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def process_identity(pid: int | None = None) -> dict:
    import psutil

    p = psutil.Process(pid)
    return {
        "pid": p.pid,
        "created_unix": p.create_time(),
        "cmdline": p.cmdline(),
        "parent_pid": p.ppid(),
    }


def check_storage(roots: Roots, extra_bytes: int = 128 * 2**20) -> dict:
    roots.out.mkdir(parents=True, exist_ok=True)
    used_out = sum(p.stat().st_size for p in roots.out.rglob("*") if p.is_file())
    used_rep = sum(p.stat().st_size for p in roots.report.rglob("*") if p.is_file()) if roots.report.exists() else 0
    used = used_out + used_rep
    free = shutil.disk_usage(roots.out).free
    if used + extra_bytes > NEW_ASSET_CAP_BYTES or free - extra_bytes < DISK_FREE_FLOOR_BYTES:
        raise BudgetStop(
            f"Storage budget exceeded: used={used/GIB:.2f}GiB, extra={extra_bytes/GIB:.2f}GiB, free={free/GIB:.2f}GiB"
        )
    return {
        "used_bytes": used,
        "free_bytes": free,
        "cap_bytes": NEW_ASSET_CAP_BYTES,
        "floor_bytes": DISK_FREE_FLOOR_BYTES,
    }


def atomic_torch_save(path: Path, payload: dict, roots: Roots) -> int:
    import torch

    check_storage(roots, extra_bytes=128 * 2**20)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    size = tmp.stat().st_size
    check_storage(roots, extra_bytes=16 * 2**20)
    os.replace(tmp, path)
    return size


class GPULedger:
    """Serial GPU phase accounting bounded by STAGE0_GPU_SECONDS (4h)."""

    def __init__(self, roots: Roots, preflight_seconds: float = 0.0, budget_seconds: float = STAGE0_GPU_SECONDS):
        self.path = roots.out / "gpu_ledger.json"
        self.budget_seconds = float(budget_seconds)
        self.data = (
            read_json(self.path)
            if self.path.exists()
            else {"budget_seconds": self.budget_seconds, "preflight_seconds": float(preflight_seconds), "phases": [], "active": None}
        )
        if preflight_seconds > 0 and self.data.get("preflight_seconds", 0.0) == 0.0:
            self.data["preflight_seconds"] = float(preflight_seconds)
        if float(self.data.get("budget_seconds", 0.0)) != self.budget_seconds:
            self.data["budget_seconds"] = self.budget_seconds
            write_json(self.path, self.data)
        if self.data.get("active"):
            old = self.data["active"]
            self.finish("interrupted", until=min(time.time(), old["deadline"]))

    def spent(self) -> float:
        return float(self.data.get("preflight_seconds", 0.0)) + sum(float(p["seconds"]) for p in self.data["phases"])

    def remaining(self) -> float:
        return max(0.0, self.budget_seconds - self.spent())

    def claim(self, stage: str, run_id: str, claim_id: str) -> dict:
        if self.data["active"] is not None:
            raise RuntimeError("Concurrent GPU stage forbidden")
        rem = self.remaining()
        if rem <= CLOSE_RESERVE_SECONDS:
            raise BudgetStop(f"Stage 0 GPU budget ({self.budget_seconds/3600:.2f}h) reached reserve window")
        start = time.time()
        self.data["active"] = {
            "stage": stage,
            "run_id": run_id,
            "claim": claim_id,
            "started_at": now(),
            "start": start,
            "deadline": start + rem,
        }
        write_json(self.path, self.data)
        return self.data["active"]

    def finish(self, status: str, until: float | None = None) -> None:
        stage = self.data["active"]
        if stage is None:
            return
        end_t = time.time() if until is None else until
        stage.update(ended_at=now(), status=status, seconds=max(0.0, end_t - float(stage["start"])))
        self.data["phases"].append(stage)
        self.data["active"] = None
        self.data["charged_seconds"] = self.spent()
        write_json(self.path, self.data)


class WorkerGuard:
    def __init__(self, deadline: float, roots: Roots):
        self.deadline = float(deadline)
        self.roots = roots
        self.watchdog = threading.Timer(max(0.0, self.deadline - time.time()), os._exit, (75,))
        self.watchdog.daemon = True
        self.watchdog.start()

    def check(self, next_seconds: float = 0.0) -> None:
        if time.time() + next_seconds + CLOSE_RESERVE_SECONDS >= self.deadline:
            raise BudgetStop("Stage 0 GPU hard deadline reserve reached")
        check_storage(self.roots)
