"""Pin the reviewed Windows status-I/O repair to the original Issue 6 training plan."""
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

from cirm_attempts.assets import read_json, sha

PLAN_SHA256 = "466c0bad0d0341d74afc084973a769f820a2ae952ee0d95c225abe79663a43ef"
ORIGINAL_REF = "5149c196545cdde4729bc75669444a07c4fad653"
RUN_ID = "issue-6_weibo21_disasters_R1_s2021_r01"
LAST_SHA256 = "16903b1952c60f2d83266a9b0b97d85bdfdb8cde95827a6b82778a8f79c0992c"
BEST_SHA256 = "92eefc7beaf8f93b229eccbad28aa213dc34ba81f5796c0f1436c178ffd7efb1"
REVIEW_DIR = Path("reports/issue-6/recovery_r1")
OPERATIONAL_PATHS = {
    "issue6/runner.py", "issue6/resources.py", "issue6/status_io.py",
    "issue6/recovery_identity.py", "issue6/console.py",
}
BEFORE_FILES = (
    "FAILED.json", "run_manifest.json", "live.json", "live.json.tmp", "inflight.json",
    "worker.log", "steps.jsonl", "gpu_ledger.json",
)
REVIEW_FILES = {(REVIEW_DIR / "before" / name).as_posix() for name in BEFORE_FILES}
REVIEW_FILES.add((REVIEW_DIR / "io_checkpoint_audit.json").as_posix())


def recovery_runtime(roots, plan):
    """Resolve supplementary identity locally; startup never fetches Git objects."""
    path = roots.code / REVIEW_DIR / "runtime_lock.json"
    if not path.exists():
        return None
    lock = read_json(path)
    plan_path = roots.reports / "run_plan.json"
    if not (sha(plan_path) == PLAN_SHA256 and read_json(plan_path) == plan
            and plan["execution_code_ref"] == ORIGINAL_REF and plan["status"] == "locked"
            and lock["original_plan_sha256"] == PLAN_SHA256
            and lock["original_execution_code_ref"] == ORIGINAL_REF
            and lock["attempt_id"] == "issue-6" and lock["task_revision"] == 1):
        raise RuntimeError("Recovery record does not identify the original sealed Issue 6 plan")
    operational_ref = lock["operational_code_ref"]
    if not re.fullmatch(r"[0-9a-f]{40}", operational_ref) or operational_ref == ORIGINAL_REF:
        raise ValueError("Missing distinct full recovery source commit")
    subprocess.run(["git", "merge-base", "--is-ancestor", ORIGINAL_REF, operational_ref],
                   cwd=roots.code, check=True)
    overrides = lock["sources"]
    if set(overrides) != OPERATIONAL_PATHS or set(lock["review_files"]) != REVIEW_FILES:
        raise RuntimeError("Recovery identity must cover exactly the reviewed code and first-interruption evidence")
    # The recovery commit may also carry evidence, docs, and tests. Its frozen
    # execution paths must stay byte-identical except for the reviewed I/O code.
    diff = subprocess.check_output(["git", "diff", "--name-only", "-z", ORIGINAL_REF,
                                    operational_ref, "--", *plan["source"]], cwd=roots.code)
    changed = {name.decode("utf-8") for name in diff.split(b"\0") if name}
    if changed - OPERATIONAL_PATHS:
        raise RuntimeError("Recovery commit altered a frozen scientific execution path")
    for rel, expected in overrides.items():
        content = subprocess.check_output(["git", "cat-file", "blob", f"{operational_ref}:{rel}"], cwd=roots.code)
        if hashlib.sha256(content).hexdigest() != expected or sha(roots.code / rel) != expected:
            raise RuntimeError(f"Recovery source differs from the operational commit: {rel}")
    for rel, expected in lock["review_files"].items():
        if sha(roots.code / rel) != expected:
            raise RuntimeError(f"Immutable first-interruption evidence drift: {rel}")
    return {"execution_code_ref": operational_ref, "source": {**plan["source"], **overrides},
            "operational_sources": dict(overrides), "lock_sha256": sha(path),
            "original_execution_code_ref": ORIGINAL_REF, "original_plan_sha256": PLAN_SHA256}


def verified_sources(roots, plan, runtime=None):
    """Compare the full actual inventory, including added or missing Python files."""
    from .intake import execution_sources
    expected = plan["source"] if runtime is None else runtime["source"]
    if not expected or execution_sources() != expected:
        raise RuntimeError("Complete execution source inventory differs from the sealed identities")
    return expected


def reviewed_io_eligible(roots, job, state, plan):
    """Admit only this documented retry=0 WinError 5 interruption at optimizer step 74."""
    if job["id"] != RUN_ID or state.get("status") != "failed":
        return False
    if recovery_runtime(roots, plan) is None:
        return False
    review = roots.code / REVIEW_DIR
    before = review / "before"
    saved = read_json(before / "run_manifest.json")
    if state != saved or len(saved["attempts"]) != 1:
        return False
    attempt = saved["attempts"][0]
    marker = read_json(before / "FAILED.json")
    if not (marker["status"] == "FAILED" and marker["stage"] == "train"
            and marker["active_run"] == RUN_ID and marker["retry_id"] == 0
            and marker["plan_sha256"] == PLAN_SHA256 and saved["run_id"] == RUN_ID
            and attempt["status"] == "failed" and attempt["retry_id"] == 0
            and saved["identity"]["execution_code_ref"] == ORIGINAL_REF
            and saved["identity"]["plan_sha256"] == PLAN_SHA256
            and saved["identity"]["configuration"] == job["cfg"]
            and saved["formal_success_steps"] == attempt["last_completed_step"] == 74
            and saved["last_complete_step"] == 50 and saved["selected_step"] == 50):
        return False
    # The terminal worker traceback, append-only step, and staged rename all
    # agree that the finite update completed before the live-status write failed.
    trace = (before / "worker.log").read_bytes().splitlines()[-1]
    if not (b"PermissionError: [WinError 5]" in trace and b"live.json.tmp" in trace and b" -> " in trace
            and trace.endswith(b"live.json'") and "PermissionError(13," in saved["error"]):
        return False
    audit = read_json(review / "io_checkpoint_audit.json")
    inflight = read_json(before / "inflight.json")
    step = read_json(before / "live.json.tmp")
    lines = (before / "steps.jsonl").read_bytes().splitlines()
    if not (audit["passed"] and audit["run_id"] == RUN_ID and audit["plan_sha256"] == PLAN_SHA256
            and audit["checkpoint_last"]["sha256"] == LAST_SHA256
            and audit["checkpoint_best"]["sha256"] == BEST_SHA256
            and audit["checkpoint_last"]["step"] == audit["checkpoint_last"]["sampler_cursor"] == 50
            and len(lines) == 74 and json.loads(lines[-1]) == step and step["step"] == 74
            and inflight["status"] == "reserved" and inflight["step"] == 74
            and step["retry_id"] == 0 and step["source_split"] == "source_train"
            and math.isfinite(step["loss"]) and math.isfinite(step["gradient_norm"])):
        return False
    output = roots.run / RUN_ID
    return (sha(output / "last.pt") == LAST_SHA256 and sha(output / "best.pt") == BEST_SHA256)
