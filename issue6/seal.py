"""Seal the verified plan before the local queue is admitted."""
import hashlib
import subprocess

from .intake import CODE, CONTRACT, REPORT, execution_sources, git_bytes
from cirm_attempts.assets import digest, now, read_json, sha, write_json


def main():
    plan_path = REPORT / "run_plan.json"
    plan = read_json(plan_path)
    if plan["status"] != "locked" or plan["attempt_id"] != "issue-6" or plan["task_revision"] != 1:
        raise ValueError("No final, locked Issue 6 plan")
    ref = plan["execution_code_ref"]
    if subprocess.check_output(["git", "rev-parse", ref + "^{commit}"], cwd=CODE, text=True).strip() != ref:
        raise ValueError("Unresolved execution commit")
    sources = execution_sources()
    if plan["source"] != sources:
        raise ValueError("Plan omits execution sources or includes different bytes")
    for rel, expected in sources.items():
        if hashlib.sha256(git_bytes(ref, rel)).hexdigest() != expected:
            raise ValueError("Worktree execution bytes differ from the committed bytes: " + rel)
    for job in plan["jobs"]:
        if job["action"] == "train":
            smoke = read_json(REPORT / job["id"] / "smoke.json")
            cfg = job["cfg"]
            expected = digest({"config": cfg, "source": plan["source"], "q": plan["calibration"][cfg["dataset"]]["q"],
                               "init": plan["initialization"][cfg["dataset"]], "fallback": job.get("oom_budgets")})
            if smoke["identity"] != expected or smoke.get("verified_oom_budgets") != job.get("oom_budgets"):
                raise ValueError("Smoke identity differs from the recipe and source lock: " + job["id"])
            if not smoke["passed"] or not 1 <= smoke["optimizer_steps_reserved"] <= 20:
                raise ValueError("Real-data smoke incomplete: " + job["id"])
    write_json(REPORT / "launch_lock.json", dict(task_revision=1, contract_commit=CONTRACT,
               execution_code_ref=ref, plan_sha256=sha(plan_path), locked_at=now(),
               executed_sources=len(sources), train=[j["id"] for j in plan["jobs"] if j["action"]=="train"],
               reuse=[j["id"] for j in plan["jobs"] if j["action"]=="reuse"]))


if __name__ == "__main__":
    main()
