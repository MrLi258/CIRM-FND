import sys, argparse, itertools, subprocess, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.training import *


def finalize_formal(rd, queue_path, identity, runner=None):
    runner = runner or subprocess.run
    assert (rd / "best.pt").exists() and (
        rd / "metrics.json"
    ).exists(), "source model selection must finish before target evaluation"
    write_json(
        rd / "protocol_frozen.json",
        {
            "queue_hash": sha(queue_path),
            "code_hash": identity,
            "source_selection_completed": True,
        },
    )
    runner(
        [
            sys.executable,
            str(ROOT / "scripts/evaluate_run.py"),
            "--run-dir",
            str(rd),
            "--split",
            "target_test",
        ],
        check=True,
    )


def queue(suite):
    suites = config("configs/suites.yaml")
    members = suites[suite]
    formal = suite.startswith("full_")
    stage = "formal" if formal else ("pilot" if suite == "pilot_weibo21" else "smoke")
    dataset = "en3" if suite == "full_en3_dg" else "weibo21"
    ablation = "ablations" in suite
    result = []
    for item in members:
        mid = "cirm_fnd" if ablation and item != "plain_moe" else item
        p = (
            Path("CIRM-FND/configs/ablations") / (item + ".yaml")
            if ablation and item != "plain_moe"
            else Path(DIRECTORIES[mid]) / "configs" / (stage + ".yaml")
        )
        cfg = config(p)
        if formal:
            cfg.update(
                run_stage="formal",
                steps=None,
                epochs=20,
                patience=5,
                batch_size=32,
                max_train_samples=None,
                max_val_samples=None,
                warmup_epochs=1,
                ramp_epochs=2,
                dataset=dataset,
                protocol=(
                    "en3_m3fend_lodo_v1" if dataset == "en3" else "weibo21_lodo_v1"
                ),
            )
            targets = sorted(
                p.name
                for p in (ROOT / "data/splits" / dataset / cfg["protocol"]).iterdir()
                if p.is_dir()
            )
            seeds = [2021, 2022, 2023]
        else:
            targets = [cfg["target_domain"]]
            seeds = [cfg["seed"]]
        for target, seed in itertools.product(targets, seeds):
            c = dict(cfg, target_domain=target, seed=seed)
            c["num_domains"] = len(
                read_json(split_path(c) / "source_domain_mapping.json")
            )
            result.append(c)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--hardware-profile")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    a = p.parse_args()
    qs = queue(a.suite)
    assert 0 <= a.shard_index < a.shard_count
    qs = [c for i, c in enumerate(qs) if i % a.shard_count == a.shard_index]
    out = (
        ROOT
        / "reports/queues"
        / (
            a.suite
            + (f"_shard{a.shard_index}of{a.shard_count}" if a.shard_count > 1 else "")
        )
    )
    out.mkdir(parents=True, exist_ok=True)
    formal = a.suite.startswith("full_")
    identity = code_hash()
    jobs = []
    for i, c in enumerate(qs):
        hardware_config(c, a.hardware_profile)
        c["device"] = a.device
        cp = out / f'{i:04d}_{c["model_id"]}_{c["target_domain"]}_{c["seed"]}.yaml'
        cp.write_text(yaml.safe_dump(c), encoding="utf-8")
        cmd = [
            sys.executable,
            str(ROOT / DIRECTORIES[c["model_id"]] / "train.py"),
            "--config",
            str(cp),
            "--device",
            a.device,
        ]
        jobs.append(
            {
                "index": i,
                "model": c["model_id"],
                "target": c["target_domain"],
                "seed": c["seed"],
                "config": str(cp),
                "command": subprocess.list2cmdline(cmd),
                "argv": cmd,
                "protocol": c["protocol"],
                "profile": c["profile"],
                "stage": c["run_stage"],
            }
        )
    estimates = {}
    for c in qs:
        key = c["model_id"]
        if key not in estimates:
            m = build(c)
            params = sum(p.numel() for p in m.parameters())
            estimates[key] = params * 24 / (2**30)
            if key == "mermaid":
                estimates[key] += (
                    (c["num_domains"] ** 2)
                    * sum(p.numel() for p in m.experts[0].parameters())
                    * 4
                    * 3
                    / (2**30)
                )
            del m
    estimated = sum(estimates[c["model_id"]] for c in qs)
    existing_checkpoints = (
        sum(p.stat().st_size for p in ROOT.glob("*/outputs/**/*.pt")) / 2**30
    )
    project_gib = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) / 2**30
    budget_ok = (
        existing_checkpoints + estimated < 25
        and shutil.disk_usage(ROOT).free / 2**30 - estimated >= 25
        and project_gib + estimated < 60
    )
    dependencies = []
    for language in sorted({"en" if c["dataset"] == "en3" else "zh" for c in qs}):
        lock = (
            read_json(ROOT / "pretrained/encoders.lock.json").get(language, {})
            if (ROOT / "pretrained/encoders.lock.json").exists()
            else {}
        )
        dependencies.append(
            {
                "language": language,
                "encoder_locked": bool(lock),
                "revision": lock.get("revision"),
            }
        )
    write_json(
        out / "queue.json",
        {
            "suite": a.suite,
            "runs": len(jobs),
            "code_hash": identity,
            "jobs": jobs,
            "dependencies": dependencies,
            "estimated_retained_checkpoint_gib": estimated,
            "existing_active_checkpoint_gib": existing_checkpoints,
            "existing_project_gib": project_gib,
            "checkpoint_budget_passed": budget_ok,
            "target_scores_read": False,
            "execution_authorized_this_session": not formal,
            "calibration_policy": "exact model/stage/batch config before execution",
            "disk_policy": "60 GiB project, 25 GiB free, 25 GiB active checkpoints; checked before each job",
        },
    )
    if a.dry_run or (formal and not a.execute):
        print("DRY RUN", a.suite, len(jobs), "jobs", out)
        return
    if formal and not budget_ok:
        raise RuntimeError(
            f"Campaign estimated checkpoints {estimated:.2f} GiB exceed active/storage budget; select bounded campaigns or explicit archival policy before execution"
        )
    failures = []
    for job in jobs:
        logfile = out / f'{job["index"]:04d}.log'
        resultfile = out / f'{job["index"]:04d}.result.json'
        if (
            a.resume
            and resultfile.exists()
            and read_json(resultfile).get("returncode") == 0
        ):
            continue
        if shutil.disk_usage(ROOT).free < 26 * 2**30:
            raise RuntimeError("disk floor reached before next job")
        active = sum(p.stat().st_size for p in ROOT.glob("*/outputs/**/*.pt")) / 2**30
        if active + estimates[job["model"]] > 25:
            raise RuntimeError(
                "25 GiB active checkpoint budget reached; archive completed runs under an explicit retention policy before continuing"
            )
        if logfile.exists():
            shutil.copy2(
                logfile,
                logfile.with_name(
                    logfile.stem
                    + ".previous_"
                    + datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
                    + ".log"
                ),
            )
        with open(logfile, "w", encoding="utf-8") as f:
            proc = subprocess.run(
                job["argv"],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONIOENCODING="utf-8"),
            )
        result = {
            "command": job["command"],
            "returncode": proc.returncode,
            "log": str(logfile),
        }
        write_json(resultfile, result)
        if proc.returncode:
            failures.append(job["index"])
            write_json(
                out / f'{job["index"]:04d}.failure.json',
                dict(
                    result,
                    stage=job["stage"],
                    error_tail=logfile.read_text(encoding="utf-8")[-6000:],
                ),
            )
        with open(ROOT / "reports/EXECUTED_COMMANDS.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        with open(ROOT / "STATUS.md", "a", encoding="utf-8") as f:
            f.write(
                f'\n- {datetime.datetime.now().isoformat()} {a.suite}/{job["model"]}: exit {proc.returncode}; {logfile.relative_to(ROOT)}\n'
            )
        print(a.suite, job["model"], proc.returncode, flush=True)
        if formal and proc.returncode == 0:
            text = logfile.read_text(encoding="utf-8")
            rd = Path(
                [line[8:] for line in text.splitlines() if line.startswith("RUN_DIR ")][
                    -1
                ]
            )
            finalize_formal(rd, out / "queue.json", identity)
    if failures:
        raise SystemExit(
            f"Suite failed jobs {failures}; remaining independent jobs were attempted; see result/failure JSON"
        )


if __name__ == "__main__":
    main()
