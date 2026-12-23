"""Pin the new matrix to the reviewed source splits and the 24 sealed prior runs."""

import subprocess
import sys

from cirm_v3 import plan as prior
from issue10.data import load_split_records, verify_encoder_lock
from issue10.status_io import now, read_json, sha, write_json
from . import stage_roots

BASE = "b2c2c20d719a4be676e59e386599cb20a6f8f52e"
TOPICS = prior.TOPICS
AUDIT = prior.AUDIT
ARCHIVE = "reports/issue-19/bilingual"
OLD_PLAN = "90230f65ed0396eb8e6fd074ccb5b52fddcc805c61111bc54c76cd4eed5fd213"
OLD_LOCK = "f609a58ee5c9425c2c8cb68d91ec59ec311b5eba86be782e7fe70d0723c18b61"
BASELINES = dict(
    EANN_Text="eann_text", MDFEND="mdfend", PlainMoE="plain_moe", VREx="vrex", GroupDRO="groupdro"
)
REPEATS = ("FT_ERM", "A0", "G1")
PROBES = ("V3_debiased", *BASELINES)


def config(cell, fold, seed=2021):
    if fold not in TOPICS:
        raise ValueError(fold)
    if cell in BASELINES:
        return dict(
            cell=cell,
            model_id=BASELINES[cell],
            variant_id="baseline_ft_" + BASELINES[cell] + "_v1",
            parent_variant="finetune_fulltext_v1",
            dataset="finefake",
            protocol="finefake_lodo_v1",
            seed=seed,
            split_seed=2021,
            target_domain=fold,
            num_domains=5,
            batch_size=32,
            sampler="BalancedSampler",
            unseen_mean_domain=cell == "MDFEND",
            backbone="erm" if cell in ("VREx", "GroupDRO") else None,
            encoder_token_budget=2048,
            dtype="bfloat16",
            grad_checkpointing=True,
            encoder_lr=2e-5,
            lr=3e-4,
            weight_decay=0.01,
            grad_clip=1.0,
            optimizer="fused AdamW",
            max_epochs=16,
            patience=5,
            warmup_epochs=1,
            ramp_epochs=2,
            selection="single_epoch",
            use_loso_tau=False,
        )
    if cell == "V3_debiased":
        # Apply only the language-specific overrides to the frozen router-free path.
        c = prior.config(cell, prior.FOLDS[0])
        en = prior.config("A0", fold, "finefake")
        for key in (
            "dataset",
            "protocol",
            "target_domain",
            "num_domains",
            "long_checkpoint_tokens",
            "cf_lexicon_top_k",
            "cf_mode",
            "max_epochs",
            "patience",
            "cosine_epochs",
        ):
            c[key] = en[key]
        return c
    return dict(prior.config(cell, fold, "finefake"), seed=seed)


def order():
    for fold in TOPICS:
        yield "V3_debiased", fold, 2021
    for seed in (2021, 2022, 2023):
        for fold in TOPICS:
            for cell in BASELINES if seed == 2021 else REPEATS:
                yield cell, fold, seed


def matrix(roots):
    directory = roots.code / ARCHIVE
    lock = read_json(directory / "source_lock.json")
    old = read_json(directory / "run_plan.json")
    once = read_json(directory / "target_once.lock")
    if not (
        sha(directory / "run_plan.json") == lock["plan_sha256"] == OLD_PLAN
        and sha(directory / "source_lock.json") == once["source_lock_sha256"] == OLD_LOCK
        and list(lock["runs"]) == once["run_ids"] == [j["id"] for j in old["jobs"]]
    ):
        raise ValueError("Issue 19 seals")
    audit = read_json(roots.code / AUDIT)
    encoder = verify_encoder_lock(roots.asset, "finefake")
    if encoder != audit["encoder"] or audit["split_seed"] != 2021:
        raise ValueError("English encoder or split seed drift")
    splits = {}
    refs = {}
    for fold in TOPICS:
        refs[fold] = {}
        splits[fold] = []
        hashes = audit["folds"][fold]["sha256"]
        for split in ("source_train", "source_val"):
            records, mapping, info = load_split_records(
                roots.asset, "finefake", "finefake_lodo_v1", fold, split
            )
            if (
                sorted(mapping.values()) != list(range(5))
                or set(mapping) != {r["domain"] for r in records}
                or any(
                    info[k + "_sha256"] != hashes[file]
                    for k, file in dict(
                        mapping="source_domain_mapping.json",
                        manifest="manifest.json",
                        ids=split + ".ids",
                        jsonl=split + ".jsonl",
                    ).items()
                )
            ):
                raise ValueError("Source drift")
            splits[fold].append(info)
        for cell in prior.EN:
            run = f"issue-19_finefake_{fold}_{cell}_s2021_r01"
            job = next(j for j in old["jobs"] if j["id"] == run)
            rd = directory / run
            m = read_json(rd / "run_manifest.json")
            e = lock["runs"][run]
            t = read_json(rd / "metrics_target_test.json")
            if not (
                m["status"] == "completed"
                and m["reload_max_abs_logit_diff"] == 0
                and job["cfg"] == config(cell, fold) == m["cfg"]
                and job["source_splits"] == splits[fold]
                and job["encoder_lock"] == encoder
                and m["identity"]["plan_sha256"] == OLD_PLAN
                and m["identity"]["execution_code_ref"] == old["execution_code_ref"]
                and t["run_id"] == m["run_id"] == run
                and t["source_lock_sha256"] == OLD_LOCK
                and t["target_split"]["jsonl_sha256"] == hashes["target_test.jsonl"]
                and t["best_sha256"] == m["best_sha256"] == e["best_sha256"]
                and sha(rd / "run_manifest.json") == e["manifest_sha256"]
                and sha(rd / "predictions_source_val.jsonl")
                == e["source_predictions_sha256"]
                == m["source_predictions_sha256"]
                and sha(rd / "predictions_target_test.jsonl") == t["predictions_sha256"]
            ):
                raise ValueError(run)
            refs[fold][cell] = dict(
                id=run,
                directory=ARCHIVE,
                source_lock_sha256=OLD_LOCK,
                metrics_sha256=sha(rd / "metrics_target_test.json"),
                predictions_sha256=t["predictions_sha256"],
                **e,
            )
    jobs = [
        dict(
            id=f"issue-22_finefake_{fold}_{cell}_s{seed}_r01",
            cfg=config(cell, fold, seed),
            source_splits=splits[fold],
            encoder_lock=encoder,
            status="pending",
        )
        for cell, fold, seed in order()
    ]
    return jobs, refs


def hashes(code):
    patterns = (
        "finefake_completion/*.py",
        "finetune_fulltext/*.py",
        "reports/dual_domain_20261112/runtime_source/**/*.py",
        "tests/test_finefake_completion.py",
        "scripts/launch_finefake_completion_console.ps1",
        "reports/issue-22/task_contract.md",
        "CIRM-FND/champion.yaml",
    )
    return {
        **prior.hashes(code),
        **{
            p.relative_to(code).as_posix(): sha(p) for pattern in patterns for p in sorted(code.glob(pattern))
        },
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
        and [c["cell"] for c in smoke["results"]] == list(PROBES)
        and all(
            len(c["rows"]) == 2
            and c["reload_max_abs_logit_diff"] == 0
            and c["reload_peak_gib"] < 14.5
            and c["validation_rows"] == 32
            and all(r["allocated_gib"] < 14.5 for r in c["rows"])
            for c in smoke["results"]
        )
        and 0 < smoke["seconds"] <= 1200
        and all(
            c["batch1_first_body_tokens"] == 29919 and c["batch1_first_windows"] == 59
            for c in smoke["results"]
        )
        and smoke["results"][0]["emb_delta"] == smoke["results"][0]["base_encoder_max_delta"] == 0
        and len(jobs) == 72
    ):
        raise ValueError("Preflight gate")
    common = dict(
        attempt_id="issue-22", stage="completion", task_revision=1, execution_code_ref=ref, source_hashes=src
    )
    write_json(
        path,
        dict(
            **common,
            status="locked",
            created_at=now(),
            base_commit=BASE,
            authorization="Issue #22 r1 user 2026-12-23, reports/issue-22/task_contract.md",
            execution_mode="launch_and_handoff",
            max_retries_per_run=1,
            training_budget_seconds=194400,
            postprocessing_seconds=7200,
            gpu_budget_seconds=201600,
            storage_cap_gib=20.0,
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
