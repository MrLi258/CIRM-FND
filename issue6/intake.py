"""Read-only source/asset intake and execution-byte identities for Issue 6."""
import gc
import hashlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
ASSET = CODE.parent / "experiments"
OUT = CODE / "outputs/issue-6"
REPORT = CODE / "reports/issue-6"
ARCHIVE = CODE / "reports/dual_domain_20261112/runtime_source"
OLD = "c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0"
EVIDENCE = "173f30d34a2badfb033baf883913fc771f27cd6f"
CONTRACT = "4ece8b6068bd1d6127cfbae1edca2c8b34f8fba4"
BEST = {"weibo21": "6728a3570b61b6f064f780f93d95bf99ed4270c33571087dc59fef2698a2fab3",
        "en3": "2867171d71111bd1d4db47630132baa2de1d5a1c8b8e267f63cde3c456228ca4"}
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "WANDB_MODE": "disabled", "WANDB_DISABLED": "true",
           "HF_HOME": str(OUT / "cache/hf"), "TORCH_HOME": str(OUT / "cache/torch"),
           "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"}
os.environ.update(OFFLINE)

from cirm_attempts.assets import bind_archive, now, read_json, sha, verify_inputs, write_json


def execution_sources():
    paths = {CODE / "finetune_fulltext/__init__.py", CODE / "finetune_fulltext/encoding.py", CODE / "requirements-lock.txt",
             REPORT / "task_contract.md", CODE / "START_ISSUE6.cmd"}
    for folder, pattern in ((CODE / "issue6", "*.py"), (CODE / "cirm_attempts", "*.py"),
                            (ARCHIVE / "common", "*.py"), (CODE / "scripts", "*issue6*"),
                            (CODE / "CIRM-FND/variants", "cirm_dual*/*.py"),
                            (CODE / "CIRM-FND/variants", "cirm_dual*/configs/*.json")):
        paths.update(folder.glob(pattern))
    return {path.relative_to(CODE).as_posix(): sha(path) for path in sorted(paths) if path.is_file()}


def git_bytes(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=CODE)


def legacy_best(dataset, manifest, model, expected_schedule):
    import torch
    old_root = Path(manifest["actual_roots"]["code"])
    identity = manifest["identity"]
    best = Path(manifest["best"]["path"])
    result = dict(run_id=manifest["run_id"], path=str(best), sha256=BEST[dataset], eligible=False)
    try:
        if identity["execution_code_ref"] != OLD or manifest["best"]["sha256"] != BEST[dataset] or sha(best) != BEST[dataset]:
            raise ValueError("legacy execution or best identity mismatch")
        for rel, expected in identity["source"].items():
            if hashlib.sha256(git_bytes(OLD, rel)).hexdigest() != expected:
                raise ValueError(f"old execution bytes differ: {rel}")
        for name, path in manifest["actual_imports"].items():
            rel = Path(path).relative_to(old_root).as_posix()
            if rel not in identity["source"]:
                raise ValueError(f"unlocked legacy import: {name}={rel}")
        schedule = identity["sampling"]
        if schedule != expected_schedule or sha(schedule["path"]) != schedule["sha256"]:
            raise ValueError("legacy sampling checksum mismatch")
        payload = torch.load(best, map_location="cpu", weights_only=False)
        if (payload["identity"] != identity or payload["checkpoint_role"] != "best" or
            payload["selected_on"] != "source_val" or payload["step"] != manifest["selected_step"]):
            raise ValueError("selected checkpoint metadata mismatch")
        model.load_state_dict(payload["model"], strict=True)
        result.update(eligible=True, reason="B32 candidate only; requires matching locked recipe, schedule, initialization and R1 execution semantics",
                      strict_cpu_reload=True, selected_step=manifest["selected_step"], execution_code_ref=OLD,
                      config=manifest["cfg"], runtime=manifest["runtime"], training_rng=manifest["initial_rng_summary"],
                      import_paths=manifest["actual_imports"], sampling_sha256=schedule["sha256"])
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        result["reason"] = str(error)
    return result


def main():
    import torch
    from cirm_attempts.loader import initialization_summary, load_variant, make_initialization
    from finetune_fulltext.encoding import OnlineEncoder
    roots = SimpleNamespace(code=CODE, asset=ASSET, archive=ARCHIVE, reports=REPORT, run=OUT)
    bind_archive(roots)
    from common.data import select_records
    import sklearn, psutil, transformers
    torch.set_num_threads(2)
    legacy_plan = read_json(CODE / "reports/issue-3/run_plan.json")
    report = dict(attempt_id="issue-6", task_revision=1, contract_ref=CONTRACT,
                  old_evidence_ref=EVIDENCE, checked_at=now(), python=sys.executable,
                  environment={name:importlib.metadata.version(name) for name in
                               ("torch", "transformers", "numpy", "scikit-learn", "psutil", "safetensors", "tokenizers")},
                  platform=platform.platform(), cuda_build=torch.version.cuda, offline=OFFLINE, inputs={},
                  initialization={}, r1_reuse={}, source_partitions={}, old_manifest_sha256={},
                  r0_reuse=dict(eligible=False, reason="Registered old four-cell matrix always uses a content adversary."),
                  device="cpu", target_records_parsed=False)
    for dataset in BEST:
        old_job = next(j for j in legacy_plan["jobs"] if j["cfg"]["dataset"] == dataset and j["cfg"]["cell"] == "D")
        rel = f"reports/issue-3/{old_job['id']}/run_manifest.json"
        if (CODE / rel).read_bytes().replace(b"\r\n", b"\n") != git_bytes(EVIDENCE, rel).replace(b"\r\n", b"\n"):
            raise ValueError(f"Archived manifest changed: {rel}")
        manifest = read_json(CODE / rel)
        cfg = manifest["cfg"]
        report["old_manifest_sha256"][dataset] = sha(CODE / rel)
        identity = verify_inputs(roots, cfg, manifest["identity"]["input_identity"])
        report["inputs"][dataset] = identity
        initial = dict(legacy_plan["initialization"][dataset])
        path = Path(initial["path"])
        if path.is_file() and sha(path) == initial["file_sha256"]:
            state = torch.load(path, map_location="cpu", weights_only=True)
        else:
            state = make_initialization(cfg["num_domains"], seed=2021)
            path = OUT / "initialization" / f"{dataset}_head.pt"
            if shutil.disk_usage(CODE).free < 28 * 2**30:
                raise ValueError("Insufficient room to rebuild initialization")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            torch.save(state, temp)
            os.replace(temp, path)
            initial.update(path=str(path), file_sha256=sha(path))
        if initialization_summary(state)["sha256"] != initial["sha256"]:
            raise ValueError("untrained tensor identity changed")
        report["initialization"][dataset] = initial
        model = torch.nn.Module()
        model.head = load_variant(cfg["variant_id"], cfg["num_domains"], initialization=state)
        model.encoder = OnlineEncoder(ASSET / identity["encoder"]["path"])
        if model.encoder.capacity != 510:
            raise ValueError("expected complete 510-body-token windows")
        for part in ("source_train", "source_val"):
            rows = select_records(cfg, part)
            if any(row["domain"] == cfg["target_domain"] for row in rows):
                raise ValueError("target leaked into source")
            ids = [r["sample_id"] for r in rows]
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate source IDs")
            report["source_partitions"].setdefault(dataset, {})[part] = len(rows)
        report["r1_reuse"][dataset] = legacy_best(dataset, manifest, model, legacy_plan["sampling"][dataset])
        del model, state, rows
        gc.collect()
        print(dataset, "inputs verified, legacy R1:", report["r1_reuse"][dataset]["reason"], flush=True)
    report.update(passed=True, completed_at=now(), cuda_context_created=torch.cuda.is_initialized(),
                  free_disk_bytes=shutil.disk_usage(CODE).free)
    write_json(REPORT / "offline_assets.json", report)


if __name__ == "__main__":
    main()
