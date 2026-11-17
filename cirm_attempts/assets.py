"""Explicit, read-only binding to the Issue 3 data and archived dependencies."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


@dataclass(frozen=True)
class Roots:
    code: Path
    asset: Path
    run: Path
    archive: Path

    @classmethod
    def create(cls, asset_root, run_root=None):
        code = Path(__file__).resolve().parents[1]
        asset = Path(asset_root).resolve()
        run = Path(run_root).resolve() if run_root else code / "outputs/issue-3"
        if code == asset or run == asset or run.is_relative_to(asset):
            raise ValueError("Issue 3 requires isolated code/run roots outside the protected asset tree")
        return cls(code, asset, run, code / "reports/dual_domain_20261112/runtime_source")

    @property
    def reports(self):
        return self.code / "reports/issue-3"

    def as_dict(self):
        return {key: str(value) for key, value in vars(self).items()}


def bind_archive(roots):
    """Bind io before importing any module that copies ROOT with from-import.

    Existing incompatible imports fail closed instead of late monkeypatching them.
    All legacy calls used by this attempt are read-only data/sampler/metrics calls.
    """
    for name, module in list(sys.modules.items()):
        if name.startswith("common.") and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(roots.archive):
                raise RuntimeError(f"Foreign archived dependency already imported: {name}")
            if name not in {"common.io", "common.registry", "common.modules"} and getattr(module, "ROOT", roots.asset) != roots.asset:
                raise RuntimeError(f"Late asset binding prohibited: {name}")
    sys.path.insert(0, str(roots.archive)) if str(roots.archive) not in sys.path else None
    io = importlib.import_module("common.io")
    io.ROOT = roots.asset
    registry = importlib.import_module("common.registry")
    registry.ROOT = roots.archive
    return io


def source_identity(roots):
    files = [*sorted((roots.code / "cirm_attempts").glob("*.py")),
             roots.code / "finetune_fulltext/encoding.py",
             *sorted(roots.archive.glob("common/*.py"))]
    for variant in ("cirm_mask_uncond_v1", "cirm_dual_uncond_v1", "cirm_mask_cond_v1", "cirm_dual_cond_v1"):
        files.extend(sorted((roots.code / "CIRM-FND/variants" / variant).glob("*.py")))
    return {p.relative_to(roots.code).as_posix(): sha(p) for p in files}


def split_directory(roots, cfg):
    return roots.asset / "data/splits" / cfg["dataset"] / cfg["protocol"] / cfg["target_domain"]


def verify_inputs(roots, cfg, expected=None):
    """Hash target files without parsing or exposing target examples or results."""
    folder = split_directory(roots, cfg)
    names = ["manifest.json", "source_domain_mapping.json"] + [f"{part}.{ext}" for part in
             ("source_train", "source_val", "target_test") for ext in ("ids", "jsonl")]
    manifest = read_json(folder / "manifest.json")
    if manifest["split_seed"] != 2021 or manifest["protocol"] != cfg["protocol"] or manifest["target"] != cfg["target_domain"]:
        raise RuntimeError("Split protocol/seed/target mismatch")
    lock = read_json(roots.asset / "pretrained/encoders.lock.json")["zh" if cfg["dataset"] == "weibo21" else "en"]
    revision = {"weibo21": "5c58d0b8ec1d9014354d691c538661bf00bfdb44", "en3": "e2da8e2f811d1448a5b465c236feacd80ffbac7b"}
    if lock["revision"] != revision[cfg["dataset"]]:
        raise RuntimeError("Encoder revision differs from Issue 3")
    for name, expected_sha in lock["assets"].items():
        if sha(roots.asset / lock["path"] / name) != expected_sha:
            raise RuntimeError(f"Encoder asset checksum mismatch: {name}")
    identity = {"split_path": folder.relative_to(roots.asset).as_posix(),
                "split": {name: sha(folder / name) for name in names}, "manifest": manifest, "encoder": lock}
    historical = {"weibo21": "000_weibo21_cirm_fnd_disasters_2021", "en3": "027_en3_cirm_fnd_covid_2021"}[cfg["dataset"]]
    baseline = read_json(roots.code / "reports/finetune_fulltext_20261113/completed_records_20261117/finetune_fulltext_v1" /
                         historical / "run_manifest.json")["identity"]
    if identity["split"] != baseline["split"] or identity["encoder"] != baseline["encoder"]:
        raise RuntimeError("Data or encoder differs from the fixed base-commit archived manifest")
    if expected is not None and identity != expected:
        raise RuntimeError("Input assets changed since plan preparation")
    return identity


class Split:
    def __init__(self, roots, cfg, part, encoder, *, allow_target=False):
        if part == "target_test" and not allow_target:
            raise RuntimeError("Target access is only allowed through the locked evaluation stage")
        bind_archive(roots)
        import torch
        from common.data import select_records
        self.records = select_records(dict(cfg, allow_target_evaluation=allow_target), part)
        self.mapping = read_json(split_directory(roots, cfg) / "source_domain_mapping.json")
        if part != "target_test" and len(self.mapping) != cfg["num_domains"]:
            raise RuntimeError("Source domain count mismatch")
        self.ids = encoder.tokenize([row["text"] for row in self.records])
        self.y = torch.tensor([row["class_id"] for row in self.records], dtype=torch.long)
        self.d = torch.tensor([self.mapping.get(row["domain"], -1) for row in self.records], dtype=torch.long)
        self.part = part

    def batch(self, indices, device, encoder):
        return encoder([self.ids[i] for i in indices]), self.y[indices].to(device), self.d[indices].to(device)

    def stats(self, encoder):
        lengths = [len(ids) + encoder.special for ids in self.ids]
        return {"n": len(lengths), "tokens": sum(lengths), "longest": max(lengths, default=0),
                "over_window": sum(n > encoder.window for n in lengths), "truncated": 0}
