"""Prepare the pinned FineFake release and audit the six source-only tokenizer paths.

Run with --zip <FineFake.zip> --asset-root <experiments>. Shared files are
create-only or verified byte for byte on rerun. No model or image is loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from issue10 import data, stage15_cf
from issue10.status_io import now, sha

DATASET = "finefake"
PROTOCOL = "finefake_lodo_v1"
SEED = 2021
TOPICS = ("business", "conflict", "entertainment", "health", "politics", "society")
PARTS = ("source_train", "source_val", "target_test")
PKL_SIZE = 186_750_768
PKL_SHA = "d78cb3e83c9b52b8ab56674eef0ad77db9b6199018cb438d14004e5c2e654fd9"
EXPECTED_REASONS = {"Uncategorized": 113, "conflicting_label": 48, "cross_domain_duplicate": 188}
BASE = "00790d479a57c30cb7bc9d3e390e6ea0979e349b"
SPEC_SHA = "6c45ceb15dbd07815178cbf6826a51bbfd6cc32e586d9ff6f4ed5a4a821b8a14"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def save(path, payload):
    """Keep published local inputs immutable and use LF across platforms."""
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
    require(sha(path) == digest(payload), f"Different contents at {path}")


def save_json(path, obj):
    save(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def save_rows(path, rows):
    # Escape Unicode line separators too: issue10 reads JSONL via str.splitlines().
    save(path, "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows))


def verify_pickle(payload):
    require(len(payload) == PKL_SIZE and digest(payload) == PKL_SHA, "FineFake.pkl size/SHA-256 mismatch")


def extract(archive, external):
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if m.filename == "FineFake.pkl"]
        require(len(members) == 1 and members[0].file_size == PKL_SIZE, "Invalid FineFake.zip member")
        payload = z.read(members[0])
        verify_pickle(payload)
        save(external / "FineFake.pkl", payload)
        manifest = {
            "archive": archive.name, "archive_sha256": sha(archive),
            "archive_bytes": archive.stat().st_size, "entries": len(z.infolist()),
            "member": members[0].filename, "bytes": len(payload), "sha256": digest(payload),
        }
    save_json(external / "FineFake.pkl.manifest.json", manifest)
    return manifest


def read_release(path):
    import pandas as pd

    payload = path.read_bytes()
    verify_pickle(payload)  # Deserialize exactly the bytes checked, including on reruns.
    frame = pd.read_pickle(io.BytesIO(payload))  # Handles the release's older pandas index.
    require(frame.index.equals(pd.RangeIndex(16_909)), "Unexpected release row index")
    fields = ["text", "topic", "label", "fine-grained label", "platform", "image_path"]
    return frame[fields].to_dict("records")


def canonical(index, row):
    raw, fine = row["label"], row["fine-grained label"]
    require(raw in (0, 1) and fine in range(6) and (raw == 1) == (fine == 0),
            f"Invalid polarity at row {index}")
    domain = row["topic"].lower()
    require(domain in TOPICS or row["topic"] == "Uncategorized", f"Unknown topic at row {index}")
    text = unicodedata.normalize("NFC", row["text"].replace("\r\n", "\n").replace("\r", "\n")).strip()
    require(text, f"Empty text at row {index}")
    key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    parts = row["image_path"].replace("\\", "/").split("/")
    require(len(parts) >= 3 and parts[0] == "Image" and parts[1], f"Invalid image path at row {index}")
    return {
        "sample_id": f"finefake:released_v1:full:{index}", "text": text,
        "label_raw": int(raw), "class_id": 1 - int(raw), "label_fake": 1 - int(raw),
        "domain_raw": row["topic"], "domain": domain, "original_split": "full",
        "text_sha256": digest(text.encode()), "group_id": digest(key.encode()),
        "dataset_version": "finefake_released_v1", "fine_grained_label": int(fine),
        "platform": row["platform"], "image_subsource": parts[1],
    }


def partition(records):
    reference, quarantine, dg, merged = [], [], [], []
    groups = defaultdict(list)
    for r in records:
        if r["domain_raw"] == "Uncategorized":
            quarantine.append(dict(r, reason="Uncategorized"))
        else:
            reference.append(r)
            groups[r["group_id"]].append(r)
    for group, items in sorted(groups.items()):
        if len({r["class_id"] for r in items}) > 1:
            reason = "conflicting_label"
        elif len({r["domain"] for r in items}) > 1:
            reason = "cross_domain_duplicate"
        else:
            items.sort(key=lambda r: r["sample_id"])
            ids = [r["sample_id"] for r in items]
            dg.append(dict(items[0], merged_source_ids=ids))
            if len(ids) > 1:
                merged.append({"group_id": group, "members": ids, "kept": ids[0], "removed": ids[1:]})
            continue
        quarantine.extend(dict(r, reason=reason) for r in items)
    return reference, dg, quarantine, merged


def fine_counts(records):
    counts = Counter(r["fine_grained_label"] for r in records)
    return [counts[i] for i in range(6)]


def prepare(release, out):
    raw = [canonical(i, row) for i, row in enumerate(read_release(release))]
    reference, dg, quarantine, merged = partition(raw)
    reasons = Counter(r["reason"] for r in quarantine)
    redundant = sum(len(m["removed"]) for m in merged)
    require((len(reference), len(dg), reasons, redundant) == (16796, 15283, EXPECTED_REASONS, 1277),
            f"Unexpected release counts: {len(reference)}, {len(dg)}, {reasons}, {redundant}")
    accounted = [sid for r in dg for sid in r["merged_source_ids"]] + [r["sample_id"] for r in quarantine]
    require(Counter(accounted) == Counter(r["sample_id"] for r in raw), "Row accounting mismatch")
    counts = Counter((r["domain"], r["class_id"]) for r in dg)
    by_domain = {d: [counts[d, y] for y in (0, 1)] for d in TOPICS}
    mapping = {
        "raw_to_fake": {"0": 1, "1": 0}, "class_id": {"0": "Real", "1": "Fake"},
        "rule": "class_id = label_fake = 1 - int(label_raw)", "verified": True,
        "evidence": "All rows: raw 1 iff fine-grained label 0, raw 0 iff fine-grained label 1..5",
        "raw_counts": Counter(str(r["label_raw"]) for r in raw), "source_sha256": PKL_SHA,
    }
    for name, rows in (("reference_records", reference), ("dg_records", dg),
                       ("quarantine", quarantine), ("dedup_report", merged)):
        save_rows(out / f"{name}.jsonl", rows)
    save_json(out / "label_mapping.json", mapping)
    save(out / "domain_label_counts.csv", "domain,real,fake\n" + "".join(
        f"{domain},{real},{fake}\n" for domain, (real, fake) in by_domain.items()))
    audit = {
        "raw": len(raw), "reference": len(reference), "dg": len(dg), "quarantine": len(quarantine),
        "reasons": reasons, "merged_groups": len(merged), "redundant_rows": redundant,
        "counts": by_domain, "counts_view": "dg_records [real, fake]",
        "fine_grained_raw": fine_counts(raw), "fine_grained_dg": fine_counts(dg),
        "reference_hash": sha(out / "reference_records.jsonl"), "dg_hash": sha(out / "dg_records.jsonl"),
        "label_mapping_hash": sha(out / "label_mapping.json"),
    }
    save_json(out / "data_audit.json", audit)
    return dg, audit


def split_ids(records, target):
    """Match scripts/make_splits.py including RNG reset and stratum traversal."""
    split = {part: [] for part in PARTS}
    strata = defaultdict(list)
    for r in records:
        if r["domain"] == target:
            split["target_test"].append(r["sample_id"])
        else:
            strata[r["domain"], r["class_id"]].append(r["sample_id"])
    rng = random.Random(SEED)
    for _, ids in sorted(strata.items()):
        ids.sort()
        rng.shuffle(ids)
        n = max(1, round(len(ids) * 0.2))
        split["source_val"].extend(ids[:n])
        split["source_train"].extend(ids[n:])
    return {part: sorted(ids) for part, ids in split.items()}


def write_fold(root, target, dg, audit):
    out = data.split_dir(root, DATASET, PROTOCOL, target)
    sources = [d for d in TOPICS if d != target]
    by_id = {r["sample_id"]: r for r in dg}
    for part, ids in split_ids(dg, target).items():
        save(out / f"{part}.ids", "\n".join(ids) + "\n")
        save_rows(out / f"{part}.jsonl", (by_id[i] for i in ids))
    save_json(out / "source_domain_mapping.json", {d: i for i, d in enumerate(sources)})
    save_json(out / "manifest.json", {
        "dataset": DATASET, "protocol": PROTOCOL, "target": target, "source_domains": sources,
        "split_seed": SEED, "data_view": "dg_records", "data_hash": audit["dg_hash"],
        "label_mapping_hash": audit["label_mapping_hash"], "cleaning": "nfc_newline_strip_v1",
        "group_rule": "sha256_utf8_nfkc_casefold_whitespace_collapse_v1",
        "id_hashes": {p: sha(out / f"{p}.ids") for p in PARTS},
    })
    return out


def overlap_counts(parts):
    result = {}
    for key in ("sample_id", "group_id"):
        values = {part: {r[key] for r in rows} for part, rows in parts.items()}
        require(all(len(values[p]) == len(parts[p]) for p in PARTS), f"Repeated {key} within split")
        result[key] = {f"{a}/{b}": len(values[a] & values[b]) for a, b in combinations(PARTS, 2)}
        require(not any(result[key].values()), f"Leaked {key}: {result[key]}")
    return result


def coverage(split):
    for length, chunks in zip(split.body_lengths, split.doc_chunks, strict=True):
        require(all(2 <= len(c) <= 512 for c in chunks)
                and sum(len(c) - 2 for c in chunks) == length, "Window coverage mismatch")
    lengths = sorted(split.body_lengths)
    return {
        **split.coverage_stats(512),
        "mean_body_tokens": round(sum(lengths) / len(lengths), 2),
        "p95_body_tokens": lengths[(95 * len(lengths) - 1) // 100],
        "max_body_tokens": lengths[-1],
    }


def hashes(directory):
    return {p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file()}


def audit_fold(root, target, dg, tokenizer):
    folder = data.split_dir(root, DATASET, PROTOCOL, target)
    # Check the target file only for structural integrity and label counts.
    # Never pass it through the tokenizer, lexicon or model.
    parts = {"target_test": data.read_jsonl(folder / "target_test.jsonl")}
    stats = {}
    for part in ("source_train", "source_val"):
        split = data.build_tokenized_split(root, DATASET, PROTOCOL, target, part,
                                           tokenizer, allow_target=False)
        require(all(d >= 0 for d in split.d), f"Unknown source in {part}")
        parts[part] = split.records
        stats[part] = coverage(split)
        if part == "source_train":
            lexicon = stage15_cf.build_precision_domain_lexicon(split, tokenizer, dataset=DATASET)
            require(lexicon["mode"] == "en_subword" and lexicon["selected_count"], "Empty/wrong lexicon")
            lexicon.pop("items")
            lexicon["top10_preview"] = lexicon.pop("top40_preview")[:10]
        del split
    manifest = data.read_json(folder / "manifest.json")
    expected = split_ids(dg, target)
    by_id = {r["sample_id"]: r for r in dg}
    summaries = {}
    for part in PARTS:
        path = folder / f"{part}.ids"
        require(sha(path) == manifest["id_hashes"][part], f"Invalid ID hash: {part}")
        ids = path.read_text(encoding="utf-8").splitlines()
        rows = parts[part]
        require(ids == expected[part] and rows == [by_id[i] for i in ids], f"Split mismatch: {part}")
        summaries[part] = {"n": len(rows), "fine_grained": fine_counts(rows)}
    return {
        "splits": summaries, "overlap": overlap_counts(parts), "tokenization": stats,
        "lexicon": lexicon, "sha256": hashes(folder),
    }


def markdown(report):
    audit, folds, encoder = report["data"], report["folds"], report["encoder"]
    lines = [
        "# FineFake six-topic LODO data audit", "",
        f"Generated {report['generated_at']} on CPU with split seed {SEED}. "
        f"Base commit `{BASE}`. Protocol `{PROTOCOL}`.", "",
        f"Of {audit['raw']:,} rows, {audit['reference']:,} have named topics. "
        f"Quarantine accounts for {audit['quarantine']} rows "
        f"({audit['reasons']['Uncategorized']} uncategorized, {audit['reasons']['conflicting_label']} "
        f"with label conflicts and {audit['reasons']['cross_domain_duplicate']} cross-topic duplicates). "
        f"Removing {audit['redundant_rows']:,} redundant rows in {audit['merged_groups']:,} groups "
        f"leaves **{audit['dg']:,} unique documents**.", "",
        "Every raw label agrees with its fine-grained code after inversion. Raw 1 maps to real (0), "
        "raw 0 to fake (1). The six counts below follow codes 0 through 5. "
        "Fine labels, platform and image subsource are diagnostic metadata only.", "",
        "Text preserves case after NFC, newline normalization and trimming. Groups use SHA-256 "
        "of NFKC case-folded text with whitespace collapsed. The lexicographically first ID survives. "
        "These checks cover exact normalized duplicates only.", "",
        "## Partition checks", "",
        "Each fold holds out the entire target. Each source topic and class contributes 20% "
        "to validation rounded to the nearest integer (minimum one). All pairwise sample ID and "
        "group ID intersections are empty. Target files were checked for data integrity and counts only.", "",
        "| Target | Train | Val | Test | Real | Fake | Fake % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for target, fold in folds.items():
        train, val, test = (fold["splits"][p]["n"] for p in PARTS)
        real, fake = audit["counts"][target]
        lines.append(f"| {target} | {train} | {val} | {test} | {real} | {fake} | {100*fake/test:.2f} |")
    lines += ["", "### Fine-grained counts", "",
              "| Target | Train (0–5) | Val (0–5) | Test (0–5) |", "|---|---|---|---|"]
    for target, fold in folds.items():
        cells = [", ".join(map(str, fold["splits"][p]["fine_grained"])) for p in PARTS]
        lines.append(f"| {target} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Offline source tokenization", "",
        f"Verified {encoder['repo']} at `{encoder['revision']}`. Each independent window holds "
        "up to 510 body tokens plus BOS and EOS. All body tokens were retained. "
        "Documents recur as sources across folds. No model training or target scoring took place.", "",
        "| Target | Source | Body tokens | Mean | P95 | Max | Multi-window docs | Windows | Max windows/doc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for target, fold in folds.items():
        for part, s in fold["tokenization"].items():
            lines.append(f"| {target} | {part} | {s['body_tokens']} | {s['mean_body_tokens']} | "
                         f"{s['p95_body_tokens']} | {s['max_body_tokens']} | {s['over_window_docs']} | "
                         f"{s['total_chunks']} | {s['max_chunks']} |")
    lines += ["", "### Source training lexicons", "",
              "The Ġ prefix marks a leading space in RoBERTa subwords.", "",
              "| Target | Selected | First ten subwords |", "|---|---:|---|"]
    for target, fold in folds.items():
        lex = fold["lexicon"]
        terms = ", ".join(item["term"] for item in lex["top10_preview"])
        lines.append(f"| {target} | {lex['selected_count']} | {terms} |")
    lines += ["", "## SHA-256 verification", "",
              "The [JSON audit](finefake_lodo_v1_audit.json) includes every split file, encoder asset, "
              "lexicon and source module hash. The data and weights remain local.", ""]
    for name, value in [("FineFake.zip", report["release"]["archive_sha256"]),
                        ("FineFake.pkl", report["release"]["sha256"]),
                        *report["processed_sha256"].items(),
                        *((t + "/manifest.json", f["sha256"]["manifest.json"]) for t, f in folds.items())]:
        lines.append(f"- {name}  `{value}`")
    return "\n".join(lines) + "\n"


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="", USE_TORCH="0", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.asset_root.resolve()
    external = root / "data/external/finefake"
    processed = root / "data/processed/finefake"
    release = extract(args.zip, external)
    dg, audit = prepare(external / "FineFake.pkl", processed)
    print("Verified release and canonical counts", audit, flush=True)
    for target in TOPICS:
        write_fold(root, target, dg, audit)

    from transformers import AutoTokenizer

    lock = data.verify_encoder_lock(root, DATASET)
    require(lock["repo"] == "FacebookAI/roberta-base", "Unexpected English encoder")
    tokenizer = AutoTokenizer.from_pretrained(root / lock["path"], local_files_only=True)
    folds = {}
    for target in TOPICS:
        folds[target] = audit_fold(root, target, dg, tokenizer)
        print(target, folds[target]["tokenization"], flush=True)
    modules = [Path(__file__).resolve(), Path(data.__file__), Path(stage15_cf.__file__),
               ROOT / "issue10/status_io.py"]
    report = {
        "protocol": PROTOCOL, "split_seed": SEED, "base_commit": BASE,
        "scope": "Delegated CPU-only FineFake v1 data preparation and source tokenizer audit",
        "engineering_spec_sha256": SPEC_SHA, "generated_at": now(),
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in modules},
        "python": sys.version.split()[0], "unicode": unicodedata.unidata_version,
        "packages": {pkg: version(pkg) for pkg in ("pandas", "transformers", "tokenizers")},
        "release": release, "external_sha256": hashes(external), "processed_sha256": hashes(processed),
        "data": audit, "encoder": lock, "encoder_lock_sha256": sha(root / "pretrained/encoders.lock.json"),
        "tokenizer": type(tokenizer).__name__, "body_capacity": 510, "allow_target": False,
        "folds": folds,
    }
    out = ROOT / "reports/data_audits"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{PROTOCOL}_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (out / f"{PROTOCOL}_audit.md").write_text(markdown(report), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
