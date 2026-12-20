"""Offline read-only source/encoder intake and execution source hashing for Issue #10 Stage 0."""
from __future__ import annotations

import gc
import importlib.metadata
import os
import platform
import shutil
import sys
from pathlib import Path

from .data import build_tokenized_split, compute_source_priors, verify_encoder_lock
from .model import load_base_encoder
from .resources import OFFLINE_ENV, Roots
from .status_io import now, sha, write_json

os.environ.update(OFFLINE_ENV)

STAGE0_FOLDS = [
    ("weibo21", "weibo21_lodo_v1", "disasters"),
    ("weibo21", "weibo21_lodo_v1", "finance"),
    ("en3", "en3_m3fend_lodo_v1", "covid"),
    ("en3", "en3_m3fend_lodo_v1", "gossipcop"),
    ("en3", "en3_m3fend_lodo_v1", "politifact"),
]


def execution_sources(roots: Roots) -> dict[str, str]:
    paths: set[Path] = set()
    for rel in (
        "START_ISSUE10.cmd",
        "scripts/run_issue10_console.ps1",
        "scripts/start_issue10_from_explorer.ps1",
        "tools/issue10_start_receipt.py",
        "requirements-lock.txt",
    ):
        p = roots.code / rel
        if p.is_file():
            paths.add(p)
    for folder, pat in (
        (roots.code / "issue10", "*.py"),
        (roots.code / "CIRM-FND/variants/cirm_v2_s0_plain_v1", "*.md"),
        (roots.code / "CIRM-FND/variants/cirm_v2_base_deconf_v1", "*.md"),
    ):
        if folder.exists():
            paths.update(folder.glob(pat))
    return {p.relative_to(roots.code).as_posix(): sha(p) for p in sorted(paths) if p.is_file()}


def main() -> int:
    import torch

    roots = Roots.create()
    os.environ["HF_HOME"] = str(roots.out / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out / "cache/torch")
    torch.set_num_threads(4)

    report = {
        "attempt_id": "issue-10",
        "stage": "stage0",
        "task_revision": 1,
        "checked_at": now(),
        "python": sys.executable,
        "roots": roots.as_dict(),
        "platform": platform.platform(),
        "cuda_build": torch.version.cuda,
        "environment": {
            pkg: importlib.metadata.version(pkg)
            for pkg in ("torch", "transformers", "numpy", "scikit-learn", "psutil", "safetensors", "tokenizers")
        },
        "offline_env": OFFLINE_ENV,
        "encoders": {},
        "folds": {},
        "target_records_parsed": False,
        "cuda_context_created": False,
    }

    tokenizers = {}
    for dataset in ("weibo21", "en3"):
        lock = verify_encoder_lock(roots.asset, dataset)
        enc, tok, window, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
        report["encoders"][dataset] = {
            "lock": lock,
            "model_type": enc.config.model_type,
            "hidden_size": enc.config.hidden_size,
            "num_hidden_layers": enc.config.num_hidden_layers,
            "window": window,
            "body_capacity": cap,
            "local_load_ok": True,
        }
        tokenizers[dataset] = (tok, window, cap)
        del enc
        gc.collect()

    for dataset, protocol, target_domain in STAGE0_FOLDS:
        tok, window, cap = tokenizers[dataset]
        tr = build_tokenized_split(roots.asset, dataset, protocol, target_domain, "source_train", tok, capacity=cap, allow_target=False)
        va = build_tokenized_split(roots.asset, dataset, protocol, target_domain, "source_val", tok, capacity=cap, allow_target=False)
        priors_raw = compute_source_priors(tr.records, tr.domain_mapping, label_smoothing=0.0)
        priors_ls = compute_source_priors(tr.records, tr.domain_mapping, label_smoothing=0.05)
        key = f"{dataset}/{target_domain}"
        report["folds"][key] = {
            "dataset": dataset,
            "protocol": protocol,
            "target_domain": target_domain,
            "num_source_domains": len(tr.domain_mapping),
            "source_domain_mapping": tr.domain_mapping,
            "source_train": {**tr.split_info, "coverage": tr.coverage_stats(window)},
            "source_val": {**va.split_info, "coverage": va.coverage_stats(window)},
            "source_train_priors_ls0": priors_raw,
            "source_train_priors_ls005": priors_ls,
        }
        print(
            f"[intake] {key}: train={len(tr.records)} (chunks={tr.coverage_stats(window)['total_chunks']}), "
            f"val={len(va.records)}, domains={len(tr.domain_mapping)}",
            flush=True,
        )

    report["cuda_context_created"] = bool(torch.cuda.is_initialized())
    report["free_disk_bytes"] = shutil.disk_usage(roots.code).free
    report["passed"] = True
    report["completed_at"] = now()
    write_json(roots.report / "offline_assets.json", report)
    print(f"[intake] PASSED -> {roots.report / 'offline_assets.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
