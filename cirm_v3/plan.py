"""Resolve source-only jobs and bind each Weibo21 fold to its five completed controls."""

import subprocess
import sys
from issue10.data import load_split_records, verify_encoder_lock
from issue10.stage2b_runner import FOLDS
from issue10.stage2b_preflight import config as g1_config
from issue10.status_io import now, read_json, sha, write_json
from issue15.plan import matrix as controls, config as ablation, G1_DIR
from . import stage_roots

BASE = "f7fc769baf9485a6635b1821e8bf2b8b1bfc2500"
ZH = ("V3_hetero", "V3_debiased", "V3_full")
EN = ("FT_ERM", "A0", "G1", "V3_full")
TOPICS = "business conflict entertainment health politics society".split()
VARIANTS = dict(
    zip(
        ZH,
        ("cirm_v3_hetero_forensic_only_v1", "cirm_v3_ps_ortho_loso_only_v1", "cirm_v3_full_forensic_cal_v1"),
    ),
    FT_ERM="baseline_ft_erm_fulltext_v1",
)
AUDIT = "reports/data_audits/finefake_lodo_v1_audit.json"


def config(cell, fold, dataset="weibo21"):
    en = dataset == "finefake"
    if (
        dataset not in ("finefake", "weibo21")
        or fold not in (TOPICS if en else FOLDS)
        or cell not in (EN if en else ZH)
    ):
        raise ValueError("Outside matrix")
    g = g1_config("G1", fold)
    a = ablation("A0", fold)
    ft = cell == "FT_ERM"
    moe = cell == "G1"
    hetero = cell in ("V3_hetero", "V3_full")
    debias = cell in ("V3_debiased", "V3_full")
    c = g.copy() if moe else a.copy()
    if cell in VARIANTS:
        c.update(
            variant_id=VARIANTS[cell],
            parent_variant=None if ft else (g if cell == "V3_full" else a)["variant_id"],
        )
    c.update(
        cell=cell,
        dataset=dataset,
        protocol=dataset + "_lodo_v1",
        num_domains=5 if en else 8,
        ffn_mode="moe" if moe else "full" if ft else "single_lora_r32",
        grad_checkpointing=ft or moe,
        encoder_token_budget=2048 if ft or moe else 4096,
        long_checkpoint_tokens=4096 if en else 6000,
        enable_view2=moe or debias,
        hetero=hetero,
        gate_floor_weight=0.02 if hetero else 0.0,
        forensic_orth_weight=0.02 if hetero else 0.0,
        ps_ortho_weight=0.25 if debias else 0.0,
        midpoint_weight=0.05 if debias else 0.0,
        use_loso_tau=debias,
        cf_lexicon_top_k=200 if en else 150,
        cf_mode="en_subword" if en else "cjk_bigram",
    )
    if debias:
        for key in ("view2_sub_frac", "cf_p_mask", "cf_max_frac", "rdrop_pred_weight"):
            c[key] = g[key]
        c.update(rdrop_route_weight=0.05 if hetero else 0.0)
    if en:
        c.update(max_epochs=16, patience=5, cosine_epochs=14)
    if ft:
        c.update(
            unfreeze_top_layers=12,
            encoder_lr=2e-5,
            base_top_lr=2e-5,
            head_lr=0.00025,
            llrd_decay=1.0,
            label_smoothing=0.0,
            logit_l2=0.0,
            checkpoint_dtype="bfloat16",
        )
    return c


def matrix(roots):
    old, g1 = controls(roots)
    directory = roots.code / "reports/issue-15/stage_a"
    old_plan = directory / "run_plan.json"
    if (
        sha(old_plan) != read_json(directory / "stage_a_summary.json")["training_receipt"]["plan_sha256"]
        or read_json(old_plan)["jobs"] != old
    ):
        raise ValueError("Stage A plan mismatch")
    refs = {}
    jobs = []

    def add(ds, fold, cells, splits, lock):
        for cell in cells:
            jobs.append(
                dict(
                    id=f"issue-19_{ds}_{fold}_{cell}_s2021_r01",
                    cfg=config(cell, fold, ds),
                    source_splits=splits,
                    encoder_lock=lock,
                    status="pending",
                )
            )

    for fold in FOLDS:
        refs[fold] = {"G1": dict(g1[fold], directory=G1_DIR)}
        group = [j for j in old if j["cfg"]["target_domain"] == fold]
        for job in group:
            path = directory / job["id"] / "run_manifest.json"
            m = read_json(path)
            if not (
                m["status"] == "completed"
                and m["run_id"] == job["id"]
                and m["cfg"] == job["cfg"]
                and m["identity"]["plan_sha256"] == sha(old_plan)
                and m["identity"]["encoder_lock"] == job["encoder_lock"]
                and m["reload_max_abs_logit_diff"] == m["emb_delta"] == m["base_encoder_max_delta"] == 0
            ):
                raise ValueError(job["id"])
            refs[fold][job["cfg"]["cell"]] = dict(
                id=job["id"],
                directory=directory.relative_to(roots.code).as_posix(),
                manifest_sha256=sha(path),
                best_sha256=m["best_sha256"],
            )
        add("weibo21", fold, ZH, group[0]["source_splits"], group[0]["encoder_lock"])
    audit = read_json(roots.code / AUDIT)
    lock = verify_encoder_lock(roots.asset, "finefake")
    if lock != audit["encoder"] or audit["split_seed"] != 2021:
        raise ValueError("English identity")
    for fold in TOPICS:
        hashes = audit["folds"][fold]["sha256"]
        splits = []
        for split in ("source_train", "source_val"):
            records, mapping, info = load_split_records(
                roots.asset, "finefake", "finefake_lodo_v1", fold, split, allow_target=False
            )
            if len(mapping) != 5 or any(
                info[k + "_sha256"] != hashes[file]
                for k, file in dict(
                    mapping="source_domain_mapping.json",
                    manifest="manifest.json",
                    ids=split + ".ids",
                    jsonl=split + ".jsonl",
                ).items()
            ):
                raise ValueError("FineFake split drift")
            splits.append(info)
        add("finefake", fold, EN, splits, lock)
    return jobs, refs


def hashes(code):
    patterns = (
        "issue10/*.py",
        "issue15/*.py",
        "cirm_v3/*.py",
        "tests/test_cirm_v3.py",
        "scripts/launch_cirm_v3_console.ps1",
        "requirements-lock.txt",
        "reports/issue-19/task_contract.md",
        AUDIT,
    )
    return {
        p.relative_to(code).as_posix(): sha(p) for pattern in patterns for p in sorted(code.glob(pattern))
    }


def seal():
    roots = stage_roots()
    path = roots.report / "run_plan.json"
    if path.exists() or (roots.report / "launch_lock.json").exists():
        raise FileExistsError(path)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=roots.code, text=True).strip()

    ref = git("rev-parse", "HEAD")
    src = hashes(roots.code)
    if git("status", "--porcelain", "--", *src) or git("merge-base", ref, BASE) != BASE:
        raise RuntimeError("Uncommitted or wrong base")
    jobs, refs = matrix(roots)
    pf = roots.report / "preflight.json"
    smoke = read_json(pf)
    if not (
        smoke["status"] == "passed"
        and smoke["source_hashes"] == src
        and smoke["controls"] == refs
        and [c["cell"] for c in smoke["results"]] == [*ZH, *EN]
        and all(
            len(c["rows"]) == 2
            and c["reload_max_abs_logit_diff"] == 0
            and all(r["allocated_gib"] < 14.5 for r in c["rows"])
            for c in smoke["results"]
        )
        and 0 < smoke["seconds"] <= 900
        and all(
            c["batch1_first_body_tokens"] == 29919 and c["batch1_first_windows"] == 59
            for c in smoke["results"][3:]
        )
        and len(jobs) == 51
    ):
        raise ValueError("Preflight gate")
    common = dict(
        attempt_id="issue-19", stage="bilingual", task_revision=1, execution_code_ref=ref, source_hashes=src
    )
    write_json(
        path,
        dict(
            **common,
            status="locked",
            created_at=now(),
            base_commit=BASE,
            authorization="Issue #19 r1 user 2026-12-22, reports/issue-19/task_contract.md",
            execution_mode="launch_and_handoff",
            max_retries_per_run=1,
            training_budget_seconds=129600,
            postprocessing_seconds=7200,
            gpu_budget_seconds=136800,
            storage_cap_gib=22,
            free_floor_gib=25,
            preflight_charged_seconds=smoke["seconds"],
            preflight_sha256=sha(pf),
            python=sys.executable,
            offline=True,
            controls=refs,
            jobs=jobs,
        ),
    )
    write_json(roots.report / "launch_lock.json", dict(**common, plan_sha256=sha(path)))
    print(ref, sha(path), len(jobs))


if __name__ == "__main__":
    seal()
