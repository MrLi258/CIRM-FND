"""Build a paired, immutable plan from the five archived campaigns."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path, PureWindowsPath

import yaml

from .runtime import ARCHIVE, CAMPAIGN, PROFILE, ROOT, load_archive

OLD_CAMPAIGNS = (
    "cirm_full_20261109", "baselines_full_20261110",
    "reference_full_20261112", "dual_domain_20261112", "cirm_seen_20261113",
)


def source_identity():
    from common.io import sha
    files = [
        *Path(__file__).parent.glob("*.py"), *ARCHIVE.glob("*/*.py"),
        ARCHIVE / "third_party/MERMAID/utils/merging.py",
    ]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def prepare():
    load_archive()
    from common.data import split_path
    from common.io import read_json, sha, write_json

    manifest = CAMPAIGN / "campaign.json"
    if manifest.exists():
        return load_plan()
    jobs, seen, splits = [], {}, {}
    for old in OLD_CAMPAIGNS:
        folder = ROOT / "reports" / old
        original = read_json(folder / "campaign.json")
        expected_files = original.get("files", {})
        if old == "cirm_full_20261109":
            with (folder / "ALL_RUNS.csv").open(encoding="utf-8-sig", newline="") as f:
                metrics = {r["job_id"]: r for r in csv.DictReader(f)}
        elif old == "baselines_full_20261110":
            with (folder / "ALL_RUNS.csv").open(encoding="utf-8-sig", newline="") as f:
                metrics = {(r["dataset"], r["variant"], r["target"], int(r["seed"])): r for r in csv.DictReader(f)}
        for row in original["jobs"]:
            jid = row.get("job_id", row.get("id"))
            if old == "reference_full_20261112":
                source = folder / "runtime_source" / row["config"]
            else:
                source = folder / "configs" / PureWindowsPath(row["config"]).name
            original_cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
            frozen_cfg = dict(original_cfg, seed=row.get("seed", original_cfg["seed"]))
            # Configs were materialized with Windows line endings on the training host.
            # Keep the archived SHA alongside the local byte hash for cross-checks.
            old_result = folder / "results" / f"{jid}.json"
            if old == "cirm_full_20261109":
                scores = metrics[jid]
            elif old == "baselines_full_20261110":
                scores = metrics[(frozen_cfg["dataset"], frozen_cfg["model_id"], frozen_cfg["target_domain"], frozen_cfg["seed"])]
            else:
                scores = read_json(old_result)["target_metrics"]
            pair = {
                "campaign": old, "job": jid, "variant": frozen_cfg.get("ablation", frozen_cfg["model_id"]),
                "config": source.relative_to(ROOT).as_posix(),
                "config_sha256": sha(source), "archived_config_sha256": row.get("config_sha256", expected_files.get(row.get("config"))),
                "profile": frozen_cfg["profile"], "max_length": frozen_cfg["max_length"],
                "accuracy": float(scores["accuracy"]), "macro_f1": float(scores["macro_f1"]),
            }
            unique = yaml.safe_dump({k: v for k, v in frozen_cfg.items()
                                     if k not in ("campaign_id", "campaign_job_id", "ablation")})
            if unique in seen:
                seen[unique]["paired_frozen_runs"].append(pair)
                continue
            cfg = dict(frozen_cfg)
            cfg.pop("feature_cache_read_roots", None)
            cfg.update(profile=PROFILE, campaign_id=CAMPAIGN.name, campaign_job_id=jid,
                       max_length=None, cache_mode="online", cache_storage_dtype=None,
                       compute_dtype="encoder_bfloat16_head_float32", encoder_lr=2e-5,
                       encoder_token_budget=2048, encoder_windowing="nonoverlap_full_document_v1")
            split = split_path(cfg).relative_to(ROOT).as_posix()
            if split not in splits:
                names = ["manifest.json", "source_domain_mapping.json"] + [
                    f"{part}.{ext}" for part in ("source_train", "source_val", "target_test") for ext in ("ids", "jsonl")
                ]
                splits[split] = {name: sha(ROOT / split / name) for name in names}
            job = {"id": jid, "cfg": cfg, "split": split, "paired_frozen_runs": [pair]}
            if any(item["id"] == jid for item in jobs):
                raise RuntimeError(f"Duplicate job id: {jid}")
            jobs.append(job)
            seen[unique] = job
    # Put the proposed model first, alternating language and protocol for early evidence.
    groups = defaultdict(list)
    rest = []
    for j in jobs:
        c = j["cfg"]
        if c["model_id"] == "cirm_fnd" and not c.get("ablation"):
            groups[(c["dataset"], c["protocol"])].append(j)
        else:
            rest.append(j)
    ordered = []
    # Alternate primary cells before filling in folds/seeds.
    keys = sorted(groups, key=lambda k: (k[1] == "upstream_seen_domain", k[0] != "weibo21"))
    for i in range(max(map(len, groups.values()))):
        ordered += [groups[k][i] for k in keys if i < len(groups[k])]
    ordered += rest
    lock = read_json(ROOT / "pretrained/encoders.lock.json")
    for j in ordered:
        path = CAMPAIGN / "configs" / (j["id"] + ".yaml")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(j["cfg"], sort_keys=False), encoding="utf-8", newline="\n")
        j["config_sha256"] = sha(path)
    represented = set()
    for job in ordered:
        c = job["cfg"]
        group = (c["model_id"], c["dataset"], c["protocol"], c.get("ablation"))
        job["retain_best"] = group not in represented
        represented.add(group)
    plan = dict(profile=PROFILE, source=source_identity(), splits=splits, encoders=lock,
                jobs=ordered, original_pairs=sum(len(j["paired_frozen_runs"]) for j in ordered),
                retained_best=len(represented),
                auxiliary_sha256=sha(ROOT / "data/processed/en3/auxiliary_sidecar.jsonl"))
    write_json(manifest, plan)
    (CAMPAIGN / "campaign.sha256").write_text(sha(manifest) + "\n", encoding="ascii")
    return plan


def load_plan(verify=True):
    from common.io import read_json, sha

    path = CAMPAIGN / "campaign.json"
    if sha(path) != (CAMPAIGN / "campaign.sha256").read_text().strip():
        raise RuntimeError("Campaign manifest hash mismatch")
    plan = read_json(path)
    if verify and plan["source"] != source_identity():
        raise RuntimeError("Training code changed after the plan was frozen; use a new campaign")
    return plan


def job_identity(plan, job):
    from common.io import sha
    expected = plan["splits"][job["split"]]
    for name, hash_ in expected.items():
        if sha(ROOT / job["split"] / name) != hash_:
            raise RuntimeError(f"Split artifact changed: {name}")
    path = CAMPAIGN / "configs" / (job["id"] + ".yaml")
    if sha(path) != job["config_sha256"]:
        raise RuntimeError(f"Configuration changed: {job['id']}")
    return dict(
        campaign_sha256=sha(CAMPAIGN / "campaign.json"),
        config_sha256=job["config_sha256"], split=expected,
        encoder=plan["encoders"]["zh" if job["cfg"]["dataset"] == "weibo21" else "en"],
        run_id=job["id"],
    )
