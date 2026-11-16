"""Run the six known-domain CIRM-FND jobs with the completed baseline protocol."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import ctypes
from pathlib import Path
import shutil
import statistics
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psutil
import yaml
from common.io import ROOT, read_json, sha
from scripts import run_dual_domain_campaign as runner
from scripts.run_reference_campaign import now, save

BASE = ROOT / "reports/dual_domain_20261112"
REPORT = ROOT / "reports/cirm_seen_20261113"
RUNTIME = REPORT / "runtime"
LODO = ROOT / "reports/cirm_full_20261109/aggregate.json"
SEEDS = (2021, 2022, 2023)
DATASETS = ("weibo21", "en3")


def prepare():
    REPORT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "campaign.json"
    if path.exists():
        assert sha(path) == (REPORT / "campaign.sha256").read_text().strip()
        manifest = read_json(path)
        assert manifest["runtime"] == str(RUNTIME)
        return manifest
    assert sha(BASE / "campaign.json") == (BASE / "campaign.sha256").read_text().strip()
    base = read_json(BASE / "campaign.json")
    assert read_json(BASE / "progress.json")["completed"] == 90
    cirm_config = yaml.safe_load((ROOT / "CIRM-FND/configs/formal.yaml").read_text(encoding="utf-8"))
    jobs, data_paths = [], set()
    for dataset in DATASETS:
        for seed in SEEDS:
            ref = next(j for j in base["jobs"] if j["id"] == f"seen_{dataset}_erm_seen_{seed}")
            assert sha(ref["config"]) == ref["config_sha256"]
            cfg = yaml.safe_load(Path(ref["config"]).read_text(encoding="utf-8"))
            for key in ("model_id", "implementation_variant", "loss", "alpha_max"):
                cfg[key] = cirm_config[key]
            jid = f"seen_{dataset}_cirm_fnd_seen_{seed}"
            cfg.update(campaign_id=REPORT.name, campaign_job_id=jid)
            path_cfg = REPORT / "configs" / (jid + ".yaml")
            path_cfg.parent.mkdir(exist_ok=True)
            path_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            jobs.append(dict(ref, id=jid, model="cirm_fnd", directory="CIRM-FND",
                             config=str(path_cfg), config_sha256=sha(path_cfg),
                             matched_config_sha256=ref["config_sha256"]))
        data_paths.add(f"data/splits/{dataset}/upstream_seen_domain/seen/")
    assets = {p: h for p, h in base["assets"].items()
              if not p.startswith("data/") or any(p.startswith(d) for d in data_paths)}
    for key in ("model.py", "loss.py", "train.py"):
        rel = "CIRM-FND/" + key
        snapshot = BASE / "runtime_source" / rel
        assert sha(snapshot) == base["sources"][rel]
        assert (ROOT / rel).read_text(encoding="utf-8") == snapshot.read_text(encoding="utf-8"), (
            f"CIRM-FND changed since the baseline snapshot: {rel}"
        )
    manifest = dict(created_utc=now(), runtime=str(RUNTIME), code_hash=base["code_hash"],
                    jobs=jobs, assets=assets, sources=base["sources"], worker_limit=2,
                    training_recipe="Exact seen-domain baseline recipe; CIRM-FND full objective.",
                    reused={str(p): sha(p) for p in
                            (BASE / "campaign.json", BASE / "combined_results.json", LODO)})
    save(path, manifest)
    (REPORT / "campaign.sha256").write_text(sha(path), encoding="ascii")
    return manifest


def stage(m):
    # Same frozen evaluator, model code and data hashes as the baseline campaign.
    RUNTIME.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(RUNTIME).free >= 40 * runner.GIB
    assert runner.SEEN_CACHE.is_dir()
    for rel, h in m["sources"].items():
        dst = REPORT / "runtime_source" / rel
        src = BASE / "runtime_source" / rel
        assert sha(src) == h, src
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        assert sha(dst) == h, dst
    runner.stage(m)


def publish(m, state):
    with runner.LOCK:
        statuses = []
        counts = Counter()
        for job in m["jobs"]:
            path = runner.result_path(job)
            row = read_json(path) if path.exists() else {"status": "pending"}
            counts[row["status"]] += 1
            statuses.append({**job, **row})
        combined = read_json(BASE / "combined_results.json")
        old = {g["dataset"]: g for g in read_json(LODO)["groups"] if g["variant"] == "full"}
        for ds in DATASETS:
            finished = [r["target_metrics"] for r in statuses
                        if r["dataset"] == ds and r["status"] == "completed"]
            new = {}
            if len(finished) == len(SEEDS):
                new = {k: statistics.mean(r[k] for r in finished) for k in ("accuracy", "macro_f1")}
                new["macro_f1_sd"] = statistics.stdev(r["macro_f1"] for r in finished)
            combined.append(dict(dataset=ds, model="cirm_fnd", role="seen", completed=len(finished),
                                 expected=len(SEEDS), provenance="new", **new))
            g = old[ds]
            assert g["complete"]
            combined.append(dict(dataset=ds, model="cirm_fnd", role="unseen",
                                 completed=g["completed_runs"], expected=g["expected_runs"],
                                 accuracy=g["accuracy"], macro_f1=g["mean_macro_f1"],
                                 macro_f1_sd=g["std_seed_means"], provenance="reused"))
        save(REPORT / "combined_results.json", combined)
        save(REPORT / "progress.json", dict(state=state, updated_utc=now(), total=len(m["jobs"]),
             **{k: counts[k] for k in ("completed", "failed", "running", "pending")}))
        lines = ["# CIRM-FND known-domain experiment", "",
                 f"State: {state}. {counts['completed']}/6 complete; {counts['failed']} failed.", "",
                 "Same fixed known-domain splits and training settings as the nine text-only baselines.",
                 "Frozen encoders, 170 tokens, balanced batch 32, AdamW 3e-4, "
                 "20 epochs max, patience 5, three seeds. CIRM-FND uses its full objective; "
                 "domain labels are training supervision and are not inputs at inference.", "",
                 "| Dataset | Seed | Status | Accuracy (%) | Macro-F1 (%) |",
                 "|---|---:|---|---:|---:|"]
        for r in statuses:
            met = r.get("target_metrics")
            acc = f"{100*met['accuracy']:.2f}" if met else "—"
            f1 = f"{100*met['macro_f1']:.2f}" if met else "—"
            lines.append(f"| {r['dataset']} | {r['seed']} | {r['status']} | {acc} | {f1} |")
        for r in combined[-4:]:
            if r["role"] == "seen" and "macro_f1" in r:
                ds = r["dataset"]
                best = max((b for b in combined if b["dataset"] == ds and b["role"] == "seen"
                            and b["model"] in runner.CORE), key=lambda b: b["macro_f1"])
                lines.append(f"\n{ds}: accuracy {100*r['accuracy']:.2f}%, Macro-F1 "
                             f"{100*r['macro_f1']:.2f} ± {100*r['macro_f1_sd']:.2f}%; "
                             f"vs strongest text-only baseline {best['model']}: "
                             f"{100*(r['macro_f1']-best['macro_f1']):+.2f} percentage points.")
        lines += ["", "The combined JSON includes all baseline rows and both CIRM-FND protocols. "
                  "Native MDFEND/M3FEND have different input contracts.",
                  "Resume with START_CIRM_SEEN.cmd. Checkpoints and logs are retained."]
        (REPORT / "EXPERIMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return counts


def execute(m):
    runner.REPORT = REPORT
    runner.RUNTIME = RUNTIME
    runner.publish = publish
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    ctypes.set_last_error(0)
    lock = kernel.CreateMutexW(None, False, "Local\\FNDCIRMSeen20261113")
    if not lock:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        kernel.CloseHandle(lock)
        raise RuntimeError("CIRM-FND known-domain campaign is already running")
    kernel.SetThreadExecutionState(0x80000001)
    try:
        runner.emit("Verifying the exact known-domain baseline snapshot.")
        publish(m, "staging")
        stage(m)
        assert psutil.virtual_memory().available >= 10 * runner.GIB
        runner.emit("Starting 6 CIRM-FND runs on cuda:0; one worker per dataset.")

        def dataset_worker(dataset):
            for job in m["jobs"]:
                if job["dataset"] == dataset:
                    runner.run_job(m, job)

        with ThreadPoolExecutor(max_workers=m["worker_limit"]) as pool:
            list(pool.map(dataset_worker, DATASETS))
        counts = publish(m, "finalizing")
        state = "completed" if counts["completed"] == len(m["jobs"]) else "completed_with_failures"
        publish(m, state)
        runner.emit(f"{state}: {counts['completed']}/6 completed; {counts['failed']} failed")
    except Exception:
        publish(m, "blocked")
        runner.emit(traceback.format_exc())
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        kernel.CloseHandle(lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = prepare()
    if args.execute:
        execute(manifest)
    else:
        print(f"Sealed {len(manifest['jobs'])} jobs at {REPORT / 'campaign.json'}")
