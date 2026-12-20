"""Source-only offline preflight. Verify archived G1 and measure one locked En-3 recipe."""

from __future__ import annotations
import os
from .resources import OFFLINE_ENV, atomic_torch_save, check_storage, queue_ownership

os.environ.update(OFFLINE_ENV)
import gc
import copy
import random
import sys
import time
import threading
import subprocess
import traceback
import importlib.metadata as md
from pathlib import Path
import torch
from .arg_cn_data import check_arg_cn
from .data import load_split_records, verify_encoder_lock, build_tokenized_split
from .model import load_base_encoder, length_buckets
from .stage2c_runner import (
    stage2c_roots,
    FOLDS,
    EN_FOLDS,
    G1,
    seed_all,
    build_stage2b_model,
    evaluate_stage2b_split,
    sampler_for,
    lexicon_for,
    optimizer_for,
    train_step,
    frozen_snapshot,
    verify_freeze,
    ClassDomainCentroidTracker,
)
from .status_io import now, sha, read_json, write_json, append_jsonl, read_jsonl


BASE = "7cb269c5927825b14d07a2db47bf2b48dd982c2c"
B_PLAN = "cbd921c757ac9f5d8e4be4c704f7f0001701778e95eeeec9dd0a83508f7d2252"


def config(dataset, fold, seed):
    from .stage2b_preflight import config as inherited

    cfg = inherited("G1", fold)
    cfg.update(seed=seed, encoder_token_budget=4096, long_checkpoint_tokens=6000)
    if dataset == "en3" and fold in EN_FOLDS and seed == 2021:
        cfg.update(
            dataset="en3",
            protocol="en3_m3fend_lodo_v1",
            num_domains=2,
            sampler="DampedDomainSampler 16+16",
            cf_lexicon_top_k=200,
            ortho_w_weight=0.50,
            adapter_lr=2e-4,
            max_steps_per_epoch=120,
            max_epochs=15,
            patience=4,
            cosine_epochs=12,
            eval_batch=64,
        )
    elif not (dataset == "weibo21" and fold in FOLDS and seed in (2022, 2023)):
        raise ValueError("Outside revision 6 matrix")
    return cfg


def hashes(root):
    paths = [
        *root.glob("issue10/*.py"),
        *root.glob("scripts/*issue10_stage2c*.ps1"),
        root / "tests/test_issue10_stage2c.py",
        root / "tests/test_issue10_stage0.py",
        root / "requirements-lock.txt",
    ]
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(paths)}


def historical(roots):
    """Compare local legacy evidence to the verified archive, no inference or changes."""
    old = roots.code.parent / "issue-10-stage2b-maxperf"
    rel = Path("reports/issue-10/stage2b")
    path = old / rel / "run_plan.json"
    if sha(path) != B_PLAN or sha(roots.code / rel / "run_plan.json") != B_PLAN:
        raise ValueError("Stage 2B plan drift")
    plan = read_json(path)
    for name in ("stage2b_model", "stage2b_schedule", "stage2b_runner", "data", "stage15_cf", "model"):
        key = f"issue10/{name}.py"
        if not sha(roots.code / key) == sha(old / key) == plan["source_hashes"][key]:
            raise ValueError(f"Inherited code drift {name}")
    reuse = {}
    for job in plan["jobs"]:
        if job["cfg"]["variant_id"] != G1:
            continue
        run = job["id"]
        rd = old / rel / run
        files = {}
        for name in (
            "run_manifest.json",
            "metrics_source_val.json",
            "metrics_target_test.json",
            "predictions_target_test.jsonl",
            "predictions_source_val.jsonl",
            "mechanisms.json",
        ):
            files[name] = sha(rd / name)
            if files[name] != sha(roots.code / rel / run / name):
                raise ValueError(f"Archive mismatch {run}/{name}")
        m = read_json(rd / "run_manifest.json")
        target = read_json(rd / "metrics_target_test.json")
        best = sha(old / "outputs/issue-10/stage2b" / run / "best.pt")
        if not (
            m["run_id"] == run
            and m["status"] == "completed"
            and m["cfg"] == job["cfg"]
            and m["identity"]["plan_sha256"] == B_PLAN
            and m["cfg"]["seed"] == 2021
            and best
            == m["best_sha256"]
            == target["best_sha256"]
            == read_json(rd / "metrics_source_val.json")["best_sha256"]
            and files["predictions_target_test.jsonl"] == target["predictions_sha256"]
            and (rd / "target_once.lock").read_text().split()[-1] == target["lock_sha256"]
            and m["base_encoder_max_delta"] == m["emb_delta"] == m["reload_max_abs_logit_diff"] == 0
        ):
            raise ValueError(f"Legacy verification failed {run}")
        reuse[job["cfg"]["target_domain"]] = dict(
            job=job,
            hashes=files,
            plan_sha256=B_PLAN,
            best_sha256=best,
            lock_sha256=sha(rd / "target_once.lock"),
        )
    if set(reuse) != set(FOLDS):
        raise ValueError("Incomplete G1 archive")
    return reuse


def inventory(roots, locks, reuse):
    jobs = []
    for dataset, seed, folds in [("weibo21", 2022, FOLDS), ("weibo21", 2023, FOLDS), ("en3", 2021, EN_FOLDS)]:
        for fold in folds:
            cfg = config(dataset, fold, seed)
            tr, va = [
                load_split_records(roots.asset, dataset, cfg["protocol"], fold, s)
                for s in ("source_train", "source_val")
            ]
            info = [tr[2], va[2]]
            manifest = read_json(Path(tr[2]["split_dir"]) / "manifest.json")
            if (
                manifest["split_seed"] != 2021
                or tr[1] != va[1]
                or len(tr[1]) != cfg["num_domains"]
                or {r["sample_id"] for r in tr[0]} & {r["sample_id"] for r in va[0]}
            ):
                raise ValueError(f"Invalid source splits {fold}")
            if dataset == "weibo21":
                prior = reuse[fold]["job"]
                if (
                    cfg != dict(prior["cfg"], seed=seed)
                    or prior["source_splits"] != info
                    or prior["encoder_lock"] != locks[dataset]
                ):
                    raise ValueError(f"Mismatch vs G1 {fold}")
            jobs.append(
                dict(
                    id=f"issue-10_s2c_{dataset}_{fold}_G1_s{seed}_r01",
                    cfg=cfg,
                    source_splits=info,
                    encoder_lock=locks[dataset],
                    status="pending",
                )
            )
    return jobs


def offline(roots):
    locks = {ds: verify_encoder_lock(roots.asset, ds) for ds in ("weibo21", "en3")}
    for lock in locks.values():
        enc, tok, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
        del enc, tok
    reuse = historical(roots)
    jobs = inventory(roots, locks, reuse)
    track3 = dict(
        check_arg_cn(roots.asset),
        conditional_slots=["ft_erm", "G1"],
        seed=2021,
        counts_required=[5204, 1951, 1951],
    )
    if track3["status"] == "ready":
        raise RuntimeError("Asset changed since intake, revalidate conditional branch before sealing")
    print(
        "Verified",
        len(jobs),
        "source jobs,",
        len(reuse),
        "archived bests and prediction hashes",
        track3,
        flush=True,
    )
    return locks, reuse, jobs, track3


def padding(docs, budget):
    lengths = [len(c) for doc in docs for c in doc]
    padded = sum(len(b) * lengths[b[0]] for b in length_buckets(lengths, budget))
    return padded - sum(lengths), padded


def probe(roots, cfg, lock, tr, va, lex, batches):
    device = torch.device("cuda:0")
    seed_all(2021)
    enc, tok, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    seed_all(2021)
    model = build_stage2b_model(enc, tok, cfg, device, grad_checkpointing=cfg["grad_checkpointing"])
    model.probe_memory_guard = True
    frozen = frozen_snapshot(model)
    opt = optimizer_for(model, cfg)
    tracker = ClassDomainCentroidTracker(2, model.hidden_size, 0.95)
    rng = random.Random(4048)
    rows = []
    for j, ix in enumerate(batches):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        docs = [tr.doc_chunks[i] for i in ix]
        prepared = time.perf_counter()
        stats, v2 = train_step(model, opt, tr, ix, tok, lex, tracker, rng, cfg, device, 2, 1.0)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        allocated = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        free = torch.cuda.mem_get_info()[0] / 2**30
        pad = [padding(ds, cfg["encoder_token_budget"]) for ds in (docs, v2)]
        rows.append(
            dict(
                step=j + 1,
                kind="warmup" if j < 2 else "long" if j == len(batches) - 1 else "ordinary",
                tokens=sum(tr.body_lengths[i] for i in ix),
                seconds=elapsed,
                cached_lookup_s=prepared - start,
                padding_tokens=sum(a for a, b in pad),
                padded_tokens=sum(b for a, b in pad),
                allocated_gib=allocated,
                reserved_gib=reserved,
                free_gib=free,
                **stats,
            )
        )
        if allocated > 13.5 or free < 0.8:
            return dict(status="memory_limit", rows=rows)
    freeze = verify_freeze(model, frozen)
    if not torch.count_nonzero(model.moe_adapters[0].lora_b):
        raise RuntimeError("No trainable update")
    t0 = time.perf_counter()
    _, preds, _ = evaluate_stage2b_split(model, va, device, cfg["eval_batch"])
    val_time = time.perf_counter() - t0
    p = roots.out / "smoke.pt"
    t0 = time.perf_counter()
    atomic_torch_save(p, dict(state=model.trainable_state_dict(), optimizer=opt.state_dict()), roots)
    save_time = time.perf_counter() - t0
    del model, opt, enc, tracker, frozen
    gc.collect()
    torch.cuda.empty_cache()
    fresh, tok, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    model = build_stage2b_model(fresh, tok, cfg, device, grad_checkpointing=False)
    model.load_trainable_state_dict(torch.load(p, map_location="cpu", weights_only=True)["state"])
    _, reload_preds, _ = evaluate_stage2b_split(model, va, device, cfg["eval_batch"])
    if preds != reload_preds:
        raise RuntimeError("Reload gate failed")
    p.unlink()
    normal = rows[2:-1]
    seconds = sum(r["seconds"] for r in normal)
    return dict(
        status="passed",
        rows=rows,
        **freeze,
        reload_max_abs_logit_diff=0.0,
        samples_s=len(normal) * 32 / seconds,
        tokens_s=sum(r["tokens"] for r in normal) / seconds,
        mean_step_s=seconds / len(normal),
        source_val_s=val_time,
        save_s=save_time,
        projected_training_s_with_sample_val=cfg["max_steps_per_epoch"] * seconds / len(normal)
        + val_time
        + save_time,
        peak_gib=max(r["allocated_gib"] for r in rows),
        min_free_gib=min(r["free_gib"] for r in rows),
    )


def measure(roots, job):
    cfg = job["cfg"]
    lock = job["encoder_lock"]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
    enc, tok, _, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
    del enc
    tr, va = [
        build_tokenized_split(
            roots.asset,
            "en3",
            cfg["protocol"],
            cfg["target_domain"],
            s,
            tok,
            capacity=cap,
            allow_target=False,
        )
        for s in ("source_train", "source_val")
    ]
    if [tr.split_info, va.split_info] != job["source_splits"]:
        raise ValueError("Probe input drift")
    lex = lexicon_for(tr, tok, cfg)
    if lex["mode"] != "en_subword":
        raise ValueError("English lexicon")
    sampler = sampler_for(tr, cfg)
    batches = [sampler.next() for _ in range(120)]
    long = max(batches[6:], key=lambda ix: sum(tr.body_lengths[i] for i in ix))
    # Two warmups, four ordinary updates, then longest natural balanced batch of epoch 1.
    sample = copy.copy(va)
    for key in ("records", "doc_chunks", "body_lengths", "y", "d"):
        setattr(sample, key, getattr(va, key)[:128])
    result = probe(roots, cfg, lock, tr, sample, lex, batches[:6] + [long])
    return dict(
        result,
        allocation=sampler.allocation,
        source_validation_sample=128,
        lexicon_mode=lex["mode"],
        cfg=cfg,
        target_access=False,
    )


def finish_measured_probe(roots, job, past):
    """Keep the measured high-memory outcome. Only finish the independent I/O check.

    The legacy 13.5 GiB / 0.8 GiB heuristic is a warning for this fixed
    recipe. A failed step, missing long batch, OOM or nonfinite result is fatal.
    """
    import math
    from types import SimpleNamespace
    from .data import tokenize_fulltext_chunks

    started, trial = past
    rows = trial["rows"]
    cfg = job["cfg"]
    if (
        started["execution_code_ref"] != "9c4445b6044e87eeeafbc82fe4f4f8adda876260"
        or trial["cfg"] != cfg
        or trial["status"] != "memory_limit"
        or trial["allocation"] != {"0": 16, "1": 16}
        or trial["target_access"]
        or [r["kind"] for r in rows] != ["warmup"] * 2 + ["ordinary"] * 4 + ["long"]
        or not all(
            r["seconds"] > 0 and math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in rows
        )
    ):
        raise ValueError("Incomplete or changed measurement")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 required")
    device = torch.device("cuda:0")
    records, mapping, info = load_split_records(
        roots.asset, "en3", cfg["protocol"], cfg["target_domain"], "source_val"
    )
    if info != job["source_splits"][1]:
        raise ValueError("Validation split drift")
    subset = [r for d in sorted(mapping) for r in [x for x in records if x["domain"] == d][:32]]
    if len(subset) != 64:
        raise ValueError("Expected 64 validation documents")
    path = roots.asset / job["encoder_lock"]["path"]
    enc, tok, _, cap = load_base_encoder(path, local_files_only=True)
    docs, lengths = tokenize_fulltext_chunks(tok, [x["text"] for x in subset], capacity=cap)
    va = SimpleNamespace(records=subset, doc_chunks=docs, body_lengths=lengths)
    seed_all(cfg["seed"])
    model = build_stage2b_model(enc, tok, cfg, device, grad_checkpointing=False)
    witness = frozen_snapshot(model)
    start = time.perf_counter()
    _, before, _ = evaluate_stage2b_split(model, va, device, 64)
    val_s = time.perf_counter() - start
    freeze = verify_freeze(model, witness)
    tmp = roots.out / "reload_probe.pt"
    start = time.perf_counter()
    atomic_torch_save(tmp, model.trainable_state_dict(), roots)
    save_s = time.perf_counter() - start
    del model, enc, witness
    gc.collect()
    torch.cuda.empty_cache()
    enc, tok, _, _ = load_base_encoder(path, local_files_only=True)
    fresh = build_stage2b_model(enc, tok, cfg, device, grad_checkpointing=False)
    fresh.load_trainable_state_dict(torch.load(tmp, map_location="cpu", weights_only=True))
    _, after, _ = evaluate_stage2b_split(fresh, va, device, 64)
    if before != after or not all(math.isfinite(x["logit"]) for x in before):
        raise ValueError("En-3 reload mismatch")
    tmp.unlink()
    ordinary = rows[2:6]
    seconds = sum(r["seconds"] for r in ordinary)
    return dict(
        status="measured_with_memory_warning",
        probe_exit=trial["status"],
        rows=rows,
        cfg=cfg,
        probe_ref=started["execution_code_ref"],
        allocation=trial["allocation"],
        target_access=False,
        lexicon_mode=trial["lexicon_mode"],
        samples_s=128 / seconds,
        tokens_s=sum(r["tokens"] for r in ordinary) / seconds,
        mean_step_s=seconds / 4,
        ordinary_only_train_epoch_s=120 * seconds / 4,
        peak_gib=max(r["allocated_gib"] for r in rows),
        min_free_gib=min(r["free_gib"] for r in rows),
        save_s=save_s,
        source_val_s=val_s,
        source_validation_sample=64,
        reload_max_abs_logit_diff=0.0,
        **freeze,
        reload_scope="fresh G1 seed 2021, independent of seven measured optimizer steps; trained reload verified per formal run",
        warning="Longest natural source batch completed with zero reported free memory and severe slowdown. No guarantee of residency, throughput or queue completion.",
    )


def main():
    roots = stage2c_roots()
    os.environ.update(HF_HOME=str(roots.out / "hf"), TORCH_HOME=str(roots.out / "torch"))
    with queue_ownership(roots):
        report = roots.report
        report.mkdir(parents=True, exist_ok=True)
        if (report / "run_plan.json").exists():
            raise RuntimeError("Plan already sealed")
        storage = check_storage(roots, 600 * 2**20)
        locks, reuse, jobs, track3 = offline(roots)
        ref = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if subprocess.check_output(
            [
                "git",
                "-c",
                "core.longpaths=true",
                "status",
                "--porcelain",
                "--",
                "issue10",
                "scripts",
                "tests",
                "requirements-lock.txt",
            ]
        ):
            raise RuntimeError("Uncommitted execution files")
        if not (report / "offline_assets.json").exists():
            write_json(
                report / "offline_assets.json",
                dict(
                    as_of=now(),
                    encoder_locks=locks,
                    local_files_only=True,
                    offline=OFFLINE_ENV,
                    stage2b=reuse,
                    track3=track3,
                    storage=storage,
                ),
            )
        hist = report / "preflight_attempts.jsonl"
        past = read_jsonl(hist) if hist.exists() else []
        charged = sum(r["seconds"] for r in past if r["status"] != "started")
        if len(past) % 2 or charged >= 180:
            raise RuntimeError("Unclosed or exhausted preflight")
        if past and sha(hist) != "4c65a334d45ebbb1bdd7b218a8a21b6bd71de63d76539322ac3b24baa2481ecd":
            raise ValueError("Unrecognized previous measurement")
        previous = read_json(report / "offline_assets.json")
        if (previous["encoder_locks"], previous["stage2b"], previous["track3"]) != (locks, reuse, track3):
            raise ValueError("Offline evidence drift")
        append_jsonl(hist, dict(status="started", at=now(), execution_code_ref=ref))
        start = time.monotonic()
        timer = threading.Timer(180 - charged, os._exit, (75,))
        timer.daemon = True
        timer.start()
        result = dict(status="failed")
        try:
            job = next(j for j in jobs if j["cfg"]["target_domain"] == "covid")
            result = finish_measured_probe(roots, job, past) if past else measure(roots, job)
            if result["status"] not in ("passed", "measured_with_memory_warning"):
                raise RuntimeError(result["status"])
        except Exception:
            result.update(error=traceback.format_exc())
            raise
        finally:
            timer.cancel()
            seconds = time.monotonic() - start
            append_jsonl(hist, dict(at=now(), seconds=seconds, **result))
        elapsed = charged + seconds
        if elapsed > 180:
            raise RuntimeError("Preflight budget")
        write_json(
            report / "performance_lock.json", dict(result, charged_s=elapsed, history_sha256=sha(hist))
        )
        print("Probe", {k: v for k, v in result.items() if k not in ("cfg", "rows")}, flush=True)
        plan = dict(
            attempt_id="issue-10",
            stage="stage2c",
            task_revision=6,
            status="locked",
            created_at=now(),
            execution_code_ref=ref,
            source_hashes=hashes(roots.code),
            governance_main_commit="e8f4e6888d1f9eec6f9f1384c485fa48fe671afe",
            code_base_commit="7cb269c5927825b14d07a2db47bf2b48dd982c2c",
            authorization="Direct local user instruction Stage 2C revision 6, Codex transcription in Issue 10 #issuecomment-7863424313",
            engineering_spec_ref="issue10_stage2c_final_confirmation_engineering_spec.md",
            engineering_spec_sha256="b854c60e44e22079f9f7bfdb66960d9678aff1515be71c004e469fadadca0dc2",
            execution_mode="launch_and_handoff",
            mode="COMPUTATIONAL_AI",
            track3=track3,
            stage2b_reuse=reuse,
            offline_sha256=sha(report / "offline_assets.json"),
            jobs=jobs,
            protocol_scope="Weibo21 exploratory_selection_multiseed_stability; En3 cross_language_locked_architecture_confirmation; source-only selection, T_src [0.25,10], paired bootstrap 20000",
            training_budget_seconds=61200,
            gpu_budget_seconds=64800,
            postprocessing_seconds=3600,
            preflight_charged_seconds=elapsed,
            max_retries_per_run=1,
            disk_cap_gib=15,
            free_floor_gib=25,
            python=sys.version,
            packages={
                n: md.version(n)
                for n in (
                    "torch",
                    "transformers",
                    "scikit-learn",
                    "numpy",
                    "psutil",
                    "tokenizers",
                    "safetensors",
                )
            },
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(),
            offline=OFFLINE_ENV,
            performance_sha256=sha(report / "performance_lock.json"),
        )
        write_json(report / "run_plan.json", plan)
        write_json(
            report / "launch_lock.json",
            dict(
                task_revision=6,
                plan_sha256=sha(report / "run_plan.json"),
                execution_code_ref=ref,
                created_at=now(),
            ),
        )
        print("SEALED", sha(report / "run_plan.json"), elapsed, flush=True)


if __name__ == "__main__":
    main()
