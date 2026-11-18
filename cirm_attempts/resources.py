"""A single-owner resource ledger; never terminates an existing foreign job."""
from __future__ import annotations

import contextlib
import os
import shutil
import threading
import time
from pathlib import Path

from .assets import now, read_json, write_json

GPU_SECONDS = 48 * 3600
FINALIZE_RESERVE_SECONDS = 2 * 3600
ASSET_BYTES = 20 * 2**30
FREE_FLOOR = 25 * 2**30
ATOMIC_MARGIN = 256 * 2**20


class BudgetExceeded(RuntimeError):
    pass


def external_jobs():
    """Read process command lines, without GPU probes or interacting with terminals."""
    import psutil
    own = os.getpid()
    ancestors = {p.pid for p in psutil.Process().parents()}
    jobs = []
    needles = ("run_finetune_fulltext", "run_fulltext_retry_worker", "finetune_fulltext", "train.py", "cirm_attempts.runner")
    for process in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            if process.pid == own or process.pid in ancestors:
                continue
            name = (process.info["name"] or "").lower()
            command = " ".join(process.info["cmdline"] or [])
            if "python" in name and any(needle in command for needle in needles):
                jobs.append({"pid": process.pid, "command": command, "created": process.info["create_time"]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return jobs


@contextlib.contextmanager
def exclusive(roots):
    """OS lock belongs only to this attempt and is released if the process dies."""
    roots.run.mkdir(parents=True, exist_ok=True)
    path = roots.run / "issue-3.lock"
    with path.open("a+b") as handle:
        if not handle.tell():
            handle.write(b"0")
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
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def asset_usage(roots):
    return sum(p.stat().st_size for root in (roots.run, roots.reports) if root.exists()
               for p in root.rglob("*") if p.is_file())


def check_storage(roots, extra=0):
    roots.run.mkdir(parents=True, exist_ok=True)
    used = asset_usage(roots)
    free = shutil.disk_usage(roots.run).free
    if used + extra > ASSET_BYTES:
        raise BudgetExceeded("Issue 3 new asset cap of 20 GiB would be exceeded")
    if free - extra < FREE_FLOOR + ATOMIC_MARGIN:
        raise BudgetExceeded("25 GiB free disk floor plus atomic margin would be crossed")
    return {"asset_bytes": used, "free_bytes": free, "cap_bytes": ASSET_BYTES}


def tensor_bytes(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(v) for v in value)
    return 0


def save_checkpoint(roots, path, value):
    """Space for old and new atomic checkpoint is reserved before serialization."""
    import torch
    path = Path(path).resolve()
    if not path.is_relative_to(roots.run):
        raise RuntimeError("Checkpoint write outside isolated run_root")
    path.parent.mkdir(parents=True, exist_ok=True)
    estimate = int(tensor_bytes(value) * 1.05) + 32 * 2**20
    check_storage(roots, estimate)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    check_storage(roots)
    os.replace(temporary, path)


class GPULedger:
    """Conservative GPU accounting includes CPU work inside each GPU session.

    A hard wall-clock watchdog exits *this process only* at the remaining budget.
    A crashed session is charged until its last observed end (or next reconciliation),
    capped at its reserved deadline, never silently omitted from the total.
    """
    def __init__(self, roots):
        self.roots = roots
        self.path = roots.reports / "resource_ledger.json"
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.state = read_json(self.path) if self.path.exists() else {
            "attempt_id": "issue-3", "gpu_seconds_cap": GPU_SECONDS,
            "gpu_seconds_used": 0., "sessions": [], "active": None,
            "accounting": "conservative_session_wall_time_including_cpu_and_checkpoint_IO"}
        active = self.state.get("active")
        if active:
            import psutil
            if psutil.pid_exists(active["pid"]) and abs(psutil.Process(active["pid"]).create_time() - active["process_created"]) < 1:
                raise RuntimeError("Another Issue 3 GPU session is still active")
            end = min(time.time(), active["deadline_unix"])
            active.update(ended_at=now(), seconds=max(0., end - active["started_unix"]), status="crash_charged_conservatively")
            self.state["gpu_seconds_used"] += active["seconds"]
            self.state["sessions"].append(active)
            self.state["active"] = None
            write_json(self.path, self.state)

    @contextlib.contextmanager
    def session(self, stage, run_id=None):
        import psutil
        busy = external_jobs()
        if busy:
            write_json(self.roots.reports / "resource_wait.json", {"status": "waiting_for_resource", "observed_at": now(), "processes": busy})
            raise RuntimeError("waiting_for_resource: protected existing Python training/evaluation process")
        check_storage(self.roots)
        remaining = GPU_SECONDS - self.state["gpu_seconds_used"]
        if remaining <= 0:
            raise BudgetExceeded("48 GPU hour cap reached")
        self._training_reserve(stage, self.state["gpu_seconds_used"])
        start = time.time()
        active = {"stage": stage, "run_id": run_id, "pid": os.getpid(),
                  "process_created": psutil.Process().create_time(), "started_at": now(),
                  "started_unix": start, "deadline_unix": start + remaining}
        self.state["active"] = active
        write_json(self.path, self.state)
        self.stop.clear()

        def watchdog():
            if not self.stop.wait(remaining):
                try:
                    with self.lock:
                        active.update(status="hard_budget_stop", ended_at=now(), seconds=remaining)
                        self.state["gpu_seconds_used"] = GPU_SECONDS
                        self.state["sessions"].append(active)
                        self.state["active"] = None
                        write_json(self.path, self.state)
                finally:
                    # Even a disk/ledger failure must not defeat the hard cap.
                    os._exit(124)

        worker = threading.Thread(target=watchdog, daemon=True)
        worker.start()
        status = "completed"
        try:
            yield self
        except BaseException:
            status = "failed"
            raise
        finally:
            self.stop.set()
            worker.join(timeout=1)
            with self.lock:
                seconds = min(remaining, time.time() - start)
                active.update(status=status, ended_at=now(), seconds=seconds)
                self.state["gpu_seconds_used"] += seconds
                self.state["sessions"].append(active)
                self.state["active"] = None
                try:
                    self.state["storage"] = check_storage(self.roots)
                except BudgetExceeded as error:
                    self.state["storage_error"] = str(error)
                write_json(self.path, self.state)

    def _training_reserve(self, stage, used):
        if stage in {"train", "smoke"} and used >= GPU_SECONDS - FINALIZE_RESERVE_SECONDS:
            write_json(self.roots.reports / "attempt_stop.json", {
                "status": "partial", "reason_code": "finalization_time_reserve", "recorded_at": now(),
                "conservative_seconds_used": used, "hard_cap_seconds": GPU_SECONDS,
                "reserved_seconds": FINALIZE_RESERVE_SECONDS,
                "policy": "Implementation resource policy: stop new optimizer work at46h; reserve2h within48h for best diagnostics/evaluation."})
            raise BudgetExceeded("Training stopped at the predeclared finalization reserve; no retry is requested")

    def check(self, extra=0):
        active = self.state.get("active")
        if active and time.time() >= active["deadline_unix"]:
            raise BudgetExceeded("48 GPU hour deadline reached")
        if active:
            self._training_reserve(active["stage"], self.state["gpu_seconds_used"] + max(0., time.time() - active["started_unix"]))
        return check_storage(self.roots, extra)
