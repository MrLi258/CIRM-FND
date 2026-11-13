"""Distinct phase trainers; shared lifecycle only, no reduction to a joint train_step."""

import copy
import datetime
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
import psutil
import torch
import yaml
from common.io import ROOT, sha, read_json, write_json, rows, jsonl
from common.data import encoder_identity, split_path
from common.registry import build, DIRECTORIES, load_component
from common.checkpoint import save, restore_rng
from common.training import seed_all, code_hash, make_sampler, optimizer, evaluate, sync

# 兼容旧导入名；实现归属于各自模型目录。
DEARTrainer = load_component("dear", "trainer").DEARTrainer
MERMAIDTrainer = load_component("mermaid", "trainer").MERMAIDTrainer


def phase_label(stage, pair):
    if stage == "base":
        return f"base_{pair[0]}"
    return stage + ("_" + "_".join(map(str, pair)) if pair else "")


def run_multistage(cfg, train, val, device, resume=None, stop_after_phases=None):
    """多阶段生命周期；研究目标在 DEAR/trainer.py 与 MERMAID/trainer.py。每阶段先临时校准，再用独立 optimizer 训练并保存边界。"""
    Trainer = DEARTrainer if cfg["model_id"] == "dear" else MERMAIDTrainer
    trainer = Trainer(cfg, train, device)
    seed_all(cfg["seed"])
    model = build(cfg).to(device)
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    sampler = make_sampler(cfg, train.records)
    donor = torch.Generator().manual_seed(cfg["seed"] + 1)
    alpha = torch.Generator().manual_seed(cfg["seed"] + 2)
    local = random.Random(cfg["seed"])
    assets = {}
    completed = []
    lineage = []
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    rd = (
        ROOT
        / DIRECTORIES[cfg["model_id"]]
        / "outputs"
        / cfg["dataset"]
        / cfg["protocol"]
        / cfg["target_domain"]
        / cfg["profile"]
        / cfg["run_stage"]
        / str(cfg["seed"])
        / stamp
    )
    rd.mkdir(parents=True)
    artifact_dir = rd / "stages"
    artifact_dir.mkdir()
    identity = {
        "code_hash": code_hash(),
        "encoder": encoder_identity(cfg),
        "split_manifest_hash": sha(split_path(cfg) / "manifest.json"),
        "config_hash": hashlib.sha256(
            json.dumps(cfg, sort_keys=True).encode()
        ).hexdigest(),
    }
    logs = []
    calibration = []
    total = 0
    start = time.perf_counter()
    opt = None
    new_phases = 0
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        assert ck["identity"] == identity, "resume identity mismatch"
        extra = ck["extra"]
        assert (
            extra["phase"] in extra["completed"]
        ), "Multistage resume accepts completed phase boundaries from last.pt; best.pt may be mid-phase"
        model.load_state_dict(ck["model"], strict=True)
        assets = extra["assets"]
        completed = extra["completed"]
        lineage = extra["lineage"]
        restore_rng(ck["rng"], sampler, donor, alpha)
        local.setstate(extra["local_rng"])
        total = ck["step"]
        previous = Path(resume).parent
        for name in [
            "best.pt",
            "metrics.json",
            "predictions_source_val.jsonl",
            "last.pt",
        ]:
            if (previous / name).exists():
                shutil.copy2(previous / name, rd / name)
        if (previous / "stages").exists():
            shutil.copytree(previous / "stages", artifact_dir, dirs_exist_ok=True)
        logs = rows(previous / "train_log.jsonl")
        calibration = read_json(previous / "stage_calibration.json")
        initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    start_step = total
    (rd / "resolved_config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    write_json(rd / "requested_config.json", cfg)
    write_json(
        rd / "run_manifest.json",
        dict(
            identity=identity,
            command=" ".join(sys.argv),
            device=str(device),
            train_n=len(train.records),
            val_n=len(val.records),
            selection="source_val within final stage",
            paper_result_reproduced=False,
            resume_from=str(resume) if resume else None,
            resume_step=start_step,
            completed_on_resume=completed.copy(),
        ),
    )
    if isinstance(trainer, MERMAIDTrainer):
        write_json(
            rd / "source_stage_partition.json",
            {
                d: {
                    k: [train.records[i]["sample_id"] for i in ids]
                    for k, ids in v.items()
                }
                for d, v in trainer.partition.items()
            },
        )
    for stage, pair in trainer.stages():
        label = phase_label(stage, pair)
        if label in completed:
            continue
        if stage == "merge":
            lineage = trainer.merge(model, assets, artifact_dir)
            completed.append(label)
            continue
        if pair:
            trainer.setup(model, stage, assets, pair)
        else:
            trainer.setup(model, stage, assets)
        # Calibrate complete stage on a disposable copy; reset RNG and weights afterward.
        temporary = copy.deepcopy(model)
        opt = optimizer(temporary, cfg)
        rng_before = torch.get_rng_state()
        cuda_before = torch.cuda.get_rng_state_all()
        gen_before = donor.get_state()
        local_before = local.getstate()
        sampler_before = copy.deepcopy(sampler.state_dict())
        torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()
        for _ in range(3):
            ids = (
                trainer.select(stage, pair, local)
                if isinstance(trainer, MERMAIDTrainer)
                else sampler.next()
            )
            temporary.train()
            opt.zero_grad()
            loss, stat = (
                trainer.step(temporary, stage, ids, donor, pair)
                if isinstance(trainer, MERMAIDTrainer)
                else trainer.step(temporary, stage, ids, donor)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(temporary.parameters(), 1.0)
            opt.step()
            assert torch.isfinite(loss)
        sync(device)
        record = {
            "stage": label,
            "steps": 3,
            "seconds_per_step": (time.perf_counter() - tick) / 3,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
            "free_vram_gib": torch.cuda.mem_get_info(device)[0] / 2**30,
            "ram_gib": psutil.Process().memory_info().rss / 2**30,
            "batch_size": len(ids),
            "dtype": "float32",
            "cache_mode": cfg["cache_mode"],
        }
        assert record["peak_reserved_gib"] < 12 and record["free_vram_gib"] >= 2
        calibration.append(record)
        del temporary, opt
        torch.cuda.empty_cache()
        torch.set_rng_state(rng_before)
        torch.cuda.set_rng_state_all(cuda_before)
        donor.set_state(gen_before)
        local.setstate(local_before)
        sampler.load_state_dict(sampler_before)
        opt = optimizer(model, cfg)
        phase_initial = {n: p.detach().clone() for n, p in model.named_parameters()}
        phase_n = len(train.records)
        phase_batch = cfg["batch_size"]
        if isinstance(trainer, MERMAIDTrainer):
            if pair:
                phase_n = len(
                    trainer.partition[trainer.domains[pair[1]]][
                        "base" if stage == "base" else "adapt"
                    ]
                )
                phase_batch = 16
            else:
                phase_n = sum(len(v["adapt"]) for v in trainer.partition.values())
        steps_epoch = max(1, math.ceil(phase_n / phase_batch))
        steps = (
            cfg.get("stage_steps", 3)
            if cfg["run_stage"] != "formal"
            else 20 * steps_epoch
        )
        phase_best = (-1.0, float("-inf"))
        final_stage = stage in ["refinement", "gate_joint"]
        stale = 0
        for step in range(steps):
            model.train()
            ids = (
                trainer.select(stage, pair, local)
                if isinstance(trainer, MERMAIDTrainer)
                else sampler.next()
            )
            opt.zero_grad()
            loss, stat = (
                trainer.step(model, stage, ids, donor, pair)
                if isinstance(trainer, MERMAIDTrainer)
                else trainer.step(model, stage, ids, donor)
            )
            assert torch.isfinite(loss)
            loss.backward()
            assert all(
                torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.grad is not None
            )
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += 1
            stat.update(
                phase=label,
                step=total,
                phase_step=step + 1,
                total=loss.item(),
                gradient_norm=norm.item(),
                sample_ids=[train.records[i]["sample_id"] for i in ids],
                phase_domain_subset=sorted({train.records[i]["domain"] for i in ids}),
            )
            logs.append(stat)
            if final_stage and ((step + 1) % steps_epoch == 0 or step + 1 == steps):
                mt, pr = evaluate(model, val, device, cfg)
                score = (mt["domain_macro_f1"], -mt["bce"])
                if score > phase_best:
                    phase_best = score
                    stale = 0
                    selection_extra = {
                        "completed": completed.copy(),
                        "assets": assets,
                        "lineage": lineage,
                        "local_rng": local.getstate(),
                        "phase": label,
                        "phase_step": step + 1,
                    }
                    save(
                        rd / "best.pt",
                        model,
                        opt,
                        total,
                        cfg,
                        identity,
                        sampler,
                        donor,
                        alpha,
                        selection_extra,
                    )
                    write_json(
                        rd / "metrics.json", dict(split="source_val", step=total, **mt)
                    )
                    jsonl(rd / "predictions_source_val.jsonl", pr)
                else:
                    stale += 1
                if cfg["run_stage"] == "formal" and stale >= cfg.get("patience", 5):
                    break
        updates = {
            n: (p - phase_initial[n]).abs().max().item()
            for n, p in model.named_parameters()
        }
        assert any(v > 0 for v in updates.values())
        write_json(artifact_dir / (label + "_updates.json"), updates)
        if pair:
            i, j = pair
            pool = trainer.partition[trainer.domains[j]][
                "base" if stage == "base" else "adapt"
            ]
            meta = {
                "stage": stage,
                "train_domain": trainer.domains[i],
                "adapt_domain": trainer.domains[j] if stage == "adapt" else None,
                "sample_ids": [train.records[k]["sample_id"] for k in pool],
                "parent": f"base_{i}" if stage == "adapt" else None,
                "target_excluded": cfg["target_domain"],
            }
            assets[label] = {
                "state": copy.deepcopy(model.experts[i].cpu().state_dict()),
                "metadata": meta,
            }
            model.to(device)
            torch.save(assets[label], artifact_dir / (label + ".pt"))
        completed.append(label)
        extra = {
            "completed": completed.copy(),
            "assets": assets,
            "lineage": lineage,
            "local_rng": local.getstate(),
            "phase": label,
            "phase_step": step + 1,
        }
        save(
            rd / "last.pt",
            model,
            opt,
            total,
            cfg,
            identity,
            sampler,
            donor,
            alpha,
            extra,
        )
        jsonl(rd / "train_log.jsonl", logs)
        write_json(rd / "stage_calibration.json", calibration)
        print(cfg["model_id"], label, "updated", flush=True)
        new_phases += 1
        if stop_after_phases and new_phases >= stop_after_phases:
            write_json(
                rd / "incomplete.json",
                {
                    "reason": "explicit phase-boundary stop for resume verification",
                    "completed": completed,
                    "step": total,
                },
            )
            print("PAUSED_RUN_DIR", rd, flush=True)
            return rd
    if not (rd / "best.pt").exists():
        model.eval()
        mt, pr = evaluate(model, val, device, cfg)
        save(
            rd / "best.pt",
            model,
            opt,
            total,
            cfg,
            identity,
            sampler,
            donor,
            alpha,
            extra,
        )
        write_json(rd / "metrics.json", dict(split="source_val", step=total, **mt))
        jsonl(rd / "predictions_source_val.jsonl", pr)
    jsonl(rd / "train_log.jsonl", logs)
    write_json(rd / "lineage.json", lineage)
    write_json(
        rd / "parameter_updates.json",
        {n: (p - initial[n]).abs().max().item() for n, p in model.named_parameters()},
    )
    write_json(rd / "stage_calibration.json", calibration)
    write_json(
        rd / "resource_usage.json",
        {
            "elapsed_seconds": time.perf_counter() - start,
            "optimizer_steps": total - start_step,
            "cumulative_optimizer_steps": total,
            "batch_size": cfg["batch_size"],
            "stages": completed,
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )
    del model, opt, initial
    torch.cuda.empty_cache()
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/evaluate_run.py"),
            "--run-dir",
            str(rd),
            "--reload-check",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    (rd / "reload_process.log").write_text(
        proc.stdout + "\n" + proc.stderr, encoding="utf-8"
    )
    assert proc.returncode == 0, proc.stderr
    print("RUN_DIR", rd, flush=True)
    return rd
