"""Resources and admission checks shared by the isolated post-training queue."""
import contextlib
import math
import os
import threading
import time

from cirm_attempts.assets import read_json
from issue6.resources import BudgetStop, Roots, Storage
from issue6.status_io import write_json
from cirm_attempts.assets import now

ROOTS = Roots.create()
OUT = ROOTS.run / "postprocess"
REPORT = ROOTS.reports / "postprocess"
LOCK = REPORT / "launch_lock.json"
TRAIN_PLAN = ROOTS.reports / "run_plan.json"
GIB = 2**30


class PhaseGuard:
    def __init__(self):
        self.hard_deadline = float(os.environ["ISSUE6_POST_DEADLINE"])
        self.deadline = self.hard_deadline
        self.soft_deadline = float(os.environ["ISSUE6_POST_SOFT_DEADLINE"])
        self.claim = os.environ["ISSUE6_POST_WORKER"]
        active = read_json(OUT / "ledger.json")["active"]
        if active is None or active["claim"] != self.claim or active["hard_deadline"] != self.hard_deadline:
            raise RuntimeError("No matching postprocessing worker claim")
        self.storage = Storage(ROOTS, {})
        self.last_disk_check = 0.
        self.audit_path = OUT / ("cpu-" + self.claim + ".json")
        self.cpu_seconds = 0.
        self.overhead_available = active["cpu_overhead_available"]
        self.kind = active["kind"]

    @contextlib.contextmanager
    def cpu_audit(self):
        """Also charge independent CPU checks performed inside a GPU worker."""
        if self.kind == "cpu":
            yield
            return
        available = self.overhead_available - self.cpu_seconds - 300
        if available <= 1:
            raise BudgetStop("CPU audit reached its closing reserve")
        start = time.time()
        write_json(self.audit_path, dict(seconds=self.cpu_seconds, active_since=start, at=now()))
        timer = threading.Timer(available, os._exit, (75,))
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
            self.cpu_seconds += time.time() - start
            write_json(self.audit_path, dict(seconds=self.cpu_seconds, active_since=None, at=now()))

    def check(self, seconds=0., *, extra=0, future=0):
        if not math.isfinite(seconds) or time.time() + max(0., seconds) >= self.soft_deadline:
            raise BudgetStop("Postprocessing phase entered its normal exit reserve")
        if extra or future or time.monotonic() - self.last_disk_check > 30:
            self.storage.check(extra=max(2**21, extra), future=future)
            self.last_disk_check = time.monotonic()
