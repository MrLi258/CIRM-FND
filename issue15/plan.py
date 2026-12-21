"""Immutable fold-major subtraction matrix, derived from the executed G1 jobs."""

import subprocess
import sys

from issue10.data import verify_encoder_lock
from issue10.stage2b_preflight import inventory, config as g1_config
from issue10.stage2b_runner import FOLDS
from issue10.status_io import now, read_json, sha, write_json
from . import stage_roots

BASE = "00790d479a57c30cb7bc9d3e390e6ea0979e349b"
G1_SHA = "cbd921c757ac9f5d8e4be4c704f7f0001701778e95eeeec9dd0a83508f7d2252"
G1_DIR = "reports/issue-10/stage2b"
VARIANTS = {
    "A0": "cirm_v2_ablation_a0_plain_lora_r32",
    "A1": "cirm_v2_ablation_a1_moe_only_r16",
    "A2": "cirm_v2_ablation_a2_rdrop_no_cf",
    "A3": "cirm_v2_ablation_a3_no_ortho_w",
}


def config(cell, fold):
    g1 = dict(g1_config("G1", fold), encoder_token_budget=4096, long_checkpoint_tokens=6000)
    cfg = dict(
        g1,
        cell=cell,
        parent_variant=g1["variant_id"],
        variant_id=VARIANTS[cell],
        ffn_mode="moe",
        enable_view2=cell in ("A2", "A3"),
    )
    if cell == "A0":
        cfg.update(
            ffn_mode="single_lora_r32",
            r_ffn=32,
            alpha_ffn=64.0,
            num_experts=0,
            top_k=0,
            router_noise_std=0.0,
            drop_expert_prob=0.0,
            bal_weight=0.0,
            orth_weight=0.0,
            tr_weight=0.0,
        )
    if not cfg["enable_view2"]:
        cfg.update(view2_sub_frac=0.0, rdrop_pred_weight=0.0, rdrop_route_weight=0.0)
    if cell != "A3":
        cfg.update(cf_p_mask=0.0, cf_max_frac=0.0)
    if cell != "A2":
        cfg.update(ortho_w_weight=0.0)
    return cfg


def matrix(roots):
    prior = roots.code / G1_DIR
    if sha(prior / "run_plan.json") != G1_SHA:
        raise ValueError("Historical G1 plan drift")
    original = read_json(prior / "run_plan.json")
    for name, digest in original["source_hashes"].items():
        if name.startswith("issue10/") and "/eval_" not in name and sha(roots.code / name) != digest:
            raise RuntimeError(f"G1 training dependency changed: {name}")
    lock = verify_encoder_lock(roots.asset, "weibo21")
    sources = {j["id"]: j["source_splits"] for j in inventory(roots, lock)}
    jobs = []
    refs = {}
    for fold in FOLDS:
        rid = f"issue-10_s2b_weibo21_{fold}_G1_s2021_r01"
        job = next(j for j in original["jobs"] if j["id"] == rid)
        manifest = prior / rid / "run_manifest.json"
        m = read_json(manifest)
        expected = dict(g1_config("G1", fold), encoder_token_budget=4096, long_checkpoint_tokens=6000)
        if not (
            m["status"] == "completed"
            and m["run_id"] == rid
            and m["cfg"] == job["cfg"] == expected
            and m["identity"]["plan_sha256"] == G1_SHA
            and m["identity"]["execution_code_ref"] == original["execution_code_ref"]
            and lock == job["encoder_lock"] == m["identity"]["encoder_lock"]
            and job["source_splits"] == sources[rid]
            and m["source_domain_lexicon_mode"] == "cjk_bigram"
            and m["emb_delta"] == m["base_encoder_max_delta"] == m["reload_max_abs_logit_diff"] == 0
        ):
            raise RuntimeError(f"G1 reuse mismatch {rid}")
        refs[fold] = dict(
            id=rid,
            manifest_sha256=sha(manifest),
            best_sha256=m["best_sha256"],
            lexicon_sha256=m["source_domain_lexicon_sha256"],
        )
        for cell in VARIANTS:
            jobs.append(
                dict(
                    id=f"issue-15_stage_a_weibo21_{fold}_{cell}_s2021_r01",
                    cfg=config(cell, fold),
                    source_splits=sources[rid],
                    encoder_lock=lock,
                    status="pending",
                )
            )
    return jobs, refs


def hashes(code):
    paths = [
        p
        for pattern in (
            "issue10/*.py",
            "issue15/*.py",
            "scripts/*issue15*.ps1",
            "tests/test_issue15*.py",
            "requirements-lock.txt",
            "reports/issue-15/task_contract.md",
        )
        for p in code.glob(pattern)
    ]
    return {p.relative_to(code).as_posix(): sha(p) for p in sorted(paths)}


def seal():
    roots = stage_roots()
    path = roots.report / "run_plan.json"
    if path.exists() or (roots.report / "launch_lock.json").exists():
        raise FileExistsError("Already sealed")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(roots.code), *args], text=True).strip()

    ref = git("rev-parse", "HEAD")
    src = hashes(roots.code)
    if git("status", "--porcelain", "--", *src) or git("merge-base", ref, BASE) != BASE:
        raise RuntimeError("Commit all dependencies on the approved base")
    jobs, refs = matrix(roots)
    pf = roots.report / "preflight.json"
    smoke = read_json(pf)
    if (
        smoke["status"] != "passed"
        or smoke["source_hashes"] != src
        or smoke["g1"] != refs
        or [c["cell"] for c in smoke["results"]] != list(VARIANTS)
        or not 0 < smoke["seconds"] <= 600
    ):
        raise ValueError("Preflight gate failed")
    common = dict(
        attempt_id="issue-15", stage="stage_a", task_revision=1, execution_code_ref=ref, source_hashes=src
    )
    write_json(
        path,
        dict(
            **common,
            status="locked",
            created_at=now(),
            base_commit=BASE,
            authorization="Issue #15 r1, user selection 2026-12-21 Scheme 1, reports/issue-15/task_contract.md",
            execution_mode="launch_and_handoff",
            max_retries_per_run=0,
            training_budget_seconds=75600,
            postprocessing_seconds=3600,
            gpu_budget_seconds=79200,
            preflight_charged_seconds=smoke["seconds"],
            preflight_sha256=sha(pf),
            python=sys.executable,
            offline=True,
            g1=refs,
            g1_plan_sha256=G1_SHA,
            jobs=jobs,
        ),
    )
    write_json(roots.report / "launch_lock.json", dict(**common, plan_sha256=sha(path)))
    print(ref, sha(path), len(jobs))


if __name__ == "__main__":
    seal()
