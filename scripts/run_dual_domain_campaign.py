"""Fill in the missing seen/unseen results in one local offline CUDA queue."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from threading import RLock
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psutil
import yaml
from common.io import ROOT, read_json, sha
from common.registry import DIRECTORIES
from scripts.build_dual_domain_runtime import make_source
from scripts.run_reference_campaign import now, save

REPORT = ROOT / "reports/dual_domain_20261112"
RUNTIME = Path.home() / "AppData/Local/FNDDualDomain/20261112"
SEEN_CACHE = Path.home() / "AppData/Local/FNDReference/20261112/cache/tokens"
DG_CACHE = ROOT / "cache/tokens"
BASE = ROOT / "reports/baselines_full_20261110"
REFERENCE = ROOT / "reports/reference_full_20261112"
NATIVE = {"mdfend": "weibo21", "m3fend": "en3"}
CORE = ("erm", "groupdro", "textcnn", "bigru", "plain_moe", "eann_text", "vrex", "dear", "mermaid")
PROTOCOL = {"weibo21": "weibo21_lodo_v1", "en3": "en3_m3fend_lodo_v1"}
SEEDS = (2021, 2022, 2023)
LOCK = RLock()
GIB = 2**30


def emit(message):
    with LOCK:
        line = f"[{now()}] {message}"
        print(line, flush=True)
        with (REPORT / "console.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def split_dir(dataset, protocol, target):
    return ROOT / "data/splits" / dataset / protocol / target


def prepare():
    REPORT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "campaign.json"
    if path.exists():
        assert sha(path) == (REPORT / "campaign.sha256").read_text().strip()
        m = read_json(path)
        assert m["runtime"] == str(RUNTIME)
        return m
    sources = make_source(ROOT, REPORT / "runtime_source", DIRECTORIES.values())
    code_paths = sorted((p for p in sources if p.endswith(".py") and p.split("/")[0] in
                         ("common", *DIRECTORIES.values())), key=Path)
    source_hash = sha256("".join(sha(REPORT / "runtime_source" / p) for p in code_paths).encode()).hexdigest()
    inputs = {"reports/HARDWARE_CHECK.json", "configs/hardware/local_rtx5060ti_16gb.yaml",
              "pretrained/encoders.lock.json", "data/processed/en3/auxiliary_sidecar.jsonl"}
    for lock in read_json(ROOT / "pretrained/encoders.lock.json").values():
        inputs.update((Path(lock["path"]) / n).as_posix() for n in lock["assets"])
    aux_ids = set()
    with (ROOT / "data/processed/en3/auxiliary_sidecar.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            assert sum(len(row[k]) for k in ("content_emotion", "comments_emotion", "emotion_gap", "style_feature")) == 222
            assert row["sample_id"] not in aux_ids
            aux_ids.add(row["sample_id"])
    jobs = []
    def add(mid, dataset, protocol, target, seed, seen):
        directory = DIRECTORIES[mid]
        cfg = yaml.safe_load((ROOT / directory / "configs/formal.yaml").read_text(encoding="utf-8"))
        split = split_dir(dataset, protocol, target)
        mapping = read_json(split / "source_domain_mapping.json")
        assert sorted(mapping.values()) == list(range(len(mapping)))
        assert seen or target not in mapping
        inputs.update(p.relative_to(ROOT).as_posix() for p in split.iterdir() if p.is_file())
        counts = {}
        for subset in ("source_train", "source_val", "target_test"):
            ids = (split / f"{subset}.ids").read_text().splitlines()
            assert len(ids) == len(set(ids))
            if mid == "m3fend":
                assert set(ids) <= aux_ids, (dataset, target, subset, "missing real auxiliary features")
            counts[subset] = len(ids)
        role = "seen" if seen else "unseen"
        jid = f"{role}_{dataset}_{mid}_{target}_{seed}"
        cfg.update(dataset=dataset, protocol=protocol, target_domain=target,
                   profile="upstream_compat_v1" if seen else "matched_frozen_v1",
                   max_length=170 if seen else 128, num_domains=len(mapping), seed=seed,
                   run_stage="formal", epochs=20, patience=5, steps=None, batch_size=32,
                   max_train_samples=None, max_val_samples=None, device="cuda:0",
                   seen_balanced=seen, unseen_mean_domain=not seen,
                   feature_cache_read_roots=[str(SEEN_CACHE), str(DG_CACHE)],
                   campaign_id=REPORT.name, campaign_job_id=jid)
        if not seen:
            cfg["implementation_variant"] += "_source_mean_unknown_v1"
        dest = REPORT / "configs" / (jid + ".yaml")
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        jobs.append(dict(id=jid, model=mid, directory=directory, dataset=dataset,
                         protocol=protocol, role=role, target=target, seed=seed,
                         profile=cfg["profile"], counts=counts, config=str(dest),
                         config_sha256=sha(dest)))
    # Include both tracks in the first tranche, so issues surface early.
    for seed in SEEDS:
        for mid in CORE:
            for dataset in PROTOCOL:
                add(mid, dataset, "upstream_seen_domain", "seen", seed, True)
            if mid == "erm":
                for model, dataset in NATIVE.items():
                    for split in sorted((ROOT / "data/splits" / dataset / PROTOCOL[dataset]).iterdir()):
                        if split.is_dir():
                            add(model, dataset, PROTOCOL[dataset], split.name, seed, False)
    assert Counter(j["role"] for j in jobs) == {"seen": 54, "unseen": 36}
    first = ("seen_weibo21_groupdro_seen_2021", "unseen_en3_m3fend_covid_2021",
             "unseen_weibo21_mdfend_disasters_2021", "seen_weibo21_erm_seen_2021")
    by_id = {j["id"]: j for j in jobs}
    jobs = [by_id[jid] for jid in first] + [j for j in jobs if j["id"] not in first]
    ref_paths = [REFERENCE / "results" / f"{DIRECTORIES[mid]}_{seed}.json"
                 for mid in NATIVE for seed in SEEDS]
    previous = [BASE / "aggregate.json", BASE / "progress.json", *ref_paths]
    assert read_json(BASE / "progress.json")["completed"] == 297
    assert all(read_json(r)["status"] == "completed" for r in ref_paths)
    m = dict(created_utc=now(), runtime=str(RUNTIME), code_hash=source_hash, jobs=jobs,
             sources={p: sha(REPORT / "runtime_source" / p) for p in sources},
             assets={p: sha(ROOT / p) for p in sorted(inputs)},
             reused={str(p): sha(p) for p in previous},
             worker_limit=2, unknown_domain_policy="mean of trained source-domain embeddings; inference only",
             target_policy="freeze best on source validation before target scoring; no target-driven tuning",
             seen_sampler="batch=32, all known domains represented, rotate remainder",
             scope="nine common baselines on both datasets; MDFEND on Weibo21 and M3FEND on En-3")
    save(path, m)
    (REPORT / "campaign.sha256").write_text(sha(path), encoding="ascii")
    return m


def stage(m):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(RUNTIME).free >= 40 * GIB, "Need room for checkpoints plus disk headroom"
    assert SEEN_CACHE.is_dir() and DG_CACHE.is_dir()
    for origin, files in ((ROOT, m["assets"]), (REPORT / "runtime_source", m["sources"])):
        for rel, h in files.items():
            src, dst = origin / rel, RUNTIME / rel
            assert sha(src) == h, src
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + ".staging")
                shutil.copyfile(src, tmp)
                assert sha(tmp) == h
                tmp.replace(dst)
            assert sha(dst) == h, dst
    for p, h in m["reused"].items():
        assert sha(p) == h, p
    check = subprocess.check_output([sys.executable, "-c",
          "from common.training import code_hash; print(code_hash())"], cwd=RUNTIME, text=True).strip()
    assert check == m["code_hash"]


def result_path(job):
    return REPORT / "results" / (job["id"] + ".json")


def publish(m, state):
    with LOCK:
        old = {(r["dataset"], r["variant"]): r for r in read_json(BASE / "aggregate.json")}
        cells = defaultdict(list)
        counts = Counter()
        for j in m["jobs"]:
            r = read_json(result_path(j)) if result_path(j).exists() else {"status": "pending"}
            counts[r["status"]] += 1
            cells[j["dataset"], j["model"], j["role"]].append((j, r))
        save(REPORT / "progress.json", dict(state=state, updated_utc=now(), total=90,
             **{k: counts[k] for k in ("completed", "failed", "running", "pending")}))
        combined = []
        for dataset in PROTOCOL:
            for model in CORE + tuple(k for k, v in NATIVE.items() if v == dataset):
                for role in ("seen", "unseen"):
                    items = cells[dataset, model, role]
                    if items:
                        complete = [r["target_metrics"] for j, r in items if r["status"] == "completed"]
                        n, expected = len(complete), len(items)
                        metrics = {k: statistics.mean(x[k] for x in complete) for k in ("accuracy", "macro_f1")} if n == expected else {}
                        provenance = "new_adapted" if role == "unseen" else "new"
                    elif role == "unseen":
                        g = old[dataset, model]
                        assert g["complete"]
                        n = expected = g["completed_runs"]
                        metrics = dict(accuracy=g["accuracy"], macro_f1=g["mean_macro_f1"])
                        provenance = "reused"
                    else:
                        vals = [read_json(REFERENCE / "results" / f"{DIRECTORIES[model]}_{s}.json")["target_metrics"] for s in SEEDS]
                        n = expected = len(vals)
                        metrics = {k: statistics.mean(v[k] for v in vals) for k in ("accuracy", "macro_f1")}
                        provenance = "reused_native"
                    combined.append(dict(dataset=dataset, model=model, role=role, completed=n,
                                         expected=expected, provenance=provenance, **metrics))
        save(REPORT / "combined_results.json", combined)
        lines = ["# Seen and unseen domain baseline experiments", "",
                 f"State: {state}. New runs: {counts['completed']}/90 complete; {counts['failed']} failed.", "",
                 "Seen: fixed original known-domain split. Unseen: leave-one-domain-out. "
                 "Scores are percentages. Seen is pooled test score averaged over seeds; unseen weights domains equally. "
                 "Different split and preprocessing settings mean the seen-to-unseen difference is descriptive.", "",
                 "MDFEND and M3FEND use source-mean domain embedding in unseen inference; "
                 "M3FEND keeps the real 222 auxiliary inputs on En-3. Adapted results are labeled and do not imply equal inputs.", "",
                 "| Dataset | Model | Protocol | Runs | Accuracy | Macro-F1 | Origin |",
                 "|---|---|---|---:|---:|---:|---|"]
        for r in combined:
            acc = f"{100*r['accuracy']:.2f}" if "accuracy" in r else "—"
            f1 = f"{100*r['macro_f1']:.2f}" if "macro_f1" in r else "—"
            lines.append(f"| {r['dataset']} | {r['model']} | {r['role']} | {r['completed']}/{r['expected']} | {acc} | {f1} | {r['provenance']} |")
        lines += ["", f"Runtime: `{RUNTIME}`. Resume via `START_DUAL_DOMAIN.cmd`."]
        (REPORT / "EXPERIMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return counts


def invoke(job, step, attempt, argv):
    path = REPORT / "logs" / f"{job['id']}.{step}.{attempt}.log"
    path.parent.mkdir(exist_ok=True)
    emit(subprocess.list2cmdline(argv))
    with path.open("w", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(argv, cwd=RUNTIME, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                log.write(line)
                emit(f"[{job['id']}] {line.rstrip()}")
            rc = proc.wait()
    if rc:
        raise RuntimeError(f"{step} exited {rc}: {path}")


def latest(job):
    base = RUNTIME / job["directory"] / "outputs" / job["dataset"] / job["protocol"] / job["target"] / job["profile"] / "formal" / str(job["seed"])
    found = []
    for p in base.glob("*/resolved_config.yaml"):
        if yaml.safe_load(p.read_text(encoding="utf-8")).get("campaign_job_id") == job["id"]:
            found.append(p.parent)
    return max(found, default=None)


def run_job(m, job):
    path = result_path(job)
    prev = read_json(path) if path.exists() else {}
    if prev.get("status") == "completed":
        return
    attempt = prev.get("attempt", 0) + 1
    state = dict(status="running", attempt=attempt, started_utc=now())
    save(path, state)
    publish(m, "running")
    try:
        assert shutil.disk_usage(RUNTIME).free > 26 * GIB
        assert psutil.virtual_memory().available > 6 * GIB
        assert sha(job["config"]) == job["config_sha256"]
        rd = latest(job)
        evaluator = str(RUNTIME / "scripts/evaluate_run.py")
        if not (rd and (rd / "resource_usage.json").exists()):
            argv = [sys.executable, "-u", str(RUNTIME / job["directory"] / "train.py"),
                    "--config", job["config"], "--device", "cuda:0"]
            if rd and (rd / "last.pt").exists():
                ordinary = ("best.pt", "metrics.json", "predictions_source_val.jsonl")
                staged = ("train_log.jsonl", "stage_calibration.json")
                if all((rd / n).exists() for n in ordinary) or (job["model"] in ("dear", "mermaid") and all((rd / n).exists() for n in staged)):
                    argv += ["--resume", str(rd / "last.pt")]
            invoke(job, "train", attempt, argv)
            rd = latest(job)
        assert rd and (rd / "resource_usage.json").is_file()
        assert read_json(rd / "run_manifest.json")["identity"]["code_hash"] == m["code_hash"]
        state["run_dir"] = str(rd)
        if not (rd / "reload_check.json").is_file():
            invoke(job, "reload", attempt, [sys.executable, "-u", evaluator, "--run-dir",
                                             str(rd), "--split", "source_val", "--reload-check"])
        assert read_json(rd / "reload_check.json")["passed"]
        source_check = rd / "cache_online_check_source_val.json"
        if not source_check.exists():
            shutil.copyfile(rd / "cache_online_check.json", source_check)
        save(rd / "protocol_frozen.json", dict(source_selection_completed=True,
             queue_hash=sha(REPORT / "campaign.json"), code_hash=m["code_hash"],
             source_metrics_sha256=sha(rd / "metrics.json"), frozen_utc=now()))
        if not all((rd / n).is_file() for n in ("metrics_target_test.json", "predictions_target_test.jsonl")):
            invoke(job, "test", attempt, [sys.executable, "-u", evaluator, "--run-dir", str(rd), "--split", "target_test"])
        metric = read_json(rd / "metrics_target_test.json")
        ids_file = split_dir(job["dataset"], job["protocol"], job["target"]) / "target_test.ids"
        ids = ids_file.read_text().splitlines()
        pred = [json.loads(s)["sample_id"] for s in (rd / "predictions_target_test.jsonl").read_text(encoding="utf-8").splitlines()]
        assert metric["n"] == job["counts"]["target_test"] == len(pred) == len(ids)
        assert set(pred) == set(ids)
        shutil.copyfile(rd / "cache_online_check.json", rd / "cache_online_check_target_test.json")
        state.update(status="completed", target_metrics=metric, finished_utc=now())
    except Exception:
        state.update(status="failed", error=traceback.format_exc(), finished_utc=now())
        emit(f"{job['id']} failed: {state['error']}")
    save(path, state)
    counts = publish(m, "running")
    emit(f"PROGRESS {counts['completed']}/{len(m['jobs'])} completed; {counts['failed']} failed")


def execute(m):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    ctypes.set_last_error(0)
    mutex = kernel.CreateMutexW(None, False, "Local\\FNDDualDomain20261112")
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        kernel.CloseHandle(mutex)
        raise RuntimeError("Campaign already running")
    kernel.SetThreadExecutionState(0x80000001)
    try:
        emit("Staging isolated runtime and verifying frozen inputs.")
        publish(m, "staging")
        stage(m)
        assert psutil.virtual_memory().available > 9 * GIB
        emit("Starting 90 formal jobs with two CUDA workers.")
        with ThreadPoolExecutor(max_workers=m["worker_limit"]) as pool:
            list(pool.map(lambda j: run_job(m, j), m["jobs"]))
        counts = publish(m, "finalizing")
        state = "completed_with_failures" if counts["failed"] else "completed"
        publish(m, state)
        emit(f"{state}: {counts['completed']}/90; {counts['failed']} failed")
    except Exception:
        publish(m, "blocked")
        emit(traceback.format_exc())
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        kernel.CloseHandle(mutex)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = prepare()
    if args.execute:
        execute(manifest)
    else:
        print(f"Sealed {len(manifest['jobs'])} jobs: {REPORT / 'campaign.json'}")
