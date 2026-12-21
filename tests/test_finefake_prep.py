"""CPU-only tests. No release data, encoder assets or network required."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from scripts import make_splits
from scripts import prepare_finefake as prep


def row(text="Hello", domain="Health", label=1, fine=0):
    return {
        "text": text, "topic": domain, "label": label, "fine-grained label": fine,
        "platform": "site", "image_path": "Image/source/subfolder/123.jpeg",
    }


def test_unverified_pickle_never_reaches_pandas(monkeypatch):
    payload = b"wrong file"
    monkeypatch.setattr(prep, "PKL_SIZE", len(payload))
    read = Mock()
    monkeypatch.setattr(pd, "read_pickle", read)
    with pytest.raises(ValueError, match="SHA-256"):
        prep.read_release(Mock(read_bytes=Mock(return_value=payload)))
    read.assert_not_called()


@pytest.mark.parametrize("fine", range(6))
def test_polarity_and_metadata(fine):
    raw = int(fine == 0)
    r = prep.canonical(9, row(label=raw, fine=fine))
    assert r["class_id"] == r["label_fake"] == 1 - raw
    assert r["label_raw"] == raw and r["fine_grained_label"] == fine
    assert (r["platform"], r["image_subsource"]) == ("site", "source")
    assert r["domain"] == "health"
    assert r["sample_id"] == "finefake:released_v1:full:9"
    with pytest.raises(ValueError, match="polarity"):
        prep.canonical(9, row(label=1 - raw, fine=fine))


@pytest.mark.parametrize("bad", [row(label=2), row(label=0, fine=6), row(text="  "), row(domain="Other")])
def test_invalid_row_fails_closed(bad):
    with pytest.raises(ValueError):
        prep.canonical(1, bad)


def test_normalization_and_jsonl_round_trip():
    r = prep.canonical(0, row("  Ａß\t  Cafe\u0301\r\nNew\rLine\u2028end! "))
    assert r["text"] == "Ａß\t  Café\nNew\nLine\u2028end!"
    assert r["group_id"] == hashlib.sha256("ass café new line end!".encode()).hexdigest()
    assert r["text_sha256"] == hashlib.sha256(r["text"].encode()).hexdigest()
    with pytest.MonkeyPatch.context() as patch:
        save = Mock()
        patch.setattr(prep, "save", save)
        prep.save_rows(None, [r, r])
        assert [json.loads(line) for line in save.call_args.args[1].splitlines()] == [r, r]


def test_exclusions_precede_dedup_and_representative_is_lexical():
    raw = {
        2: row("HELLO"), 10: row("Hello"), 11: row("hello", "Uncategorized", 0, 2),
        12: row("cross"), 13: row("CROSS", "Business"),
        14: row("both"), 15: row("Both", "Politics", 0, 4),
        16: row("same", label=0, fine=1), 17: row("Same", label=0, fine=5),
    }
    reference, dg, excluded, merged = prep.partition(prep.canonical(i, r) for i, r in raw.items())
    assert len(reference) == 8 and len(dg) == 2
    assert Counter(r["reason"] for r in excluded) == {
        "Uncategorized": 1, "conflicting_label": 2, "cross_domain_duplicate": 2,
    }
    kept = next(r for r in dg if r["text"] == "Hello")
    assert kept["sample_id"].endswith(":10")
    assert [sid.split(":")[-1] for sid in kept["merged_source_ids"]] == ["10", "2"]
    assert sum(len(g["removed"]) for g in merged) == 2


def test_splits_match_repository_script_and_coverage(monkeypatch):
    records = []
    for d in prep.TOPICS:
        for fine, size in [(0, 8), (1, 6)]:
            for _ in range(size):
                i = len(records)
                records.append(prep.canonical(i, row(str(i), d, 1 - fine, fine)))
    # Run the existing CLI in memory to guard RNG order and exact ID membership.
    written = {}
    monkeypatch.setattr(sys, "argv", ["make_splits.py", "--dataset", "finefake",
                                     "--protocol", "finefake_lodo_v1", "--all-targets"])
    monkeypatch.setattr(make_splits, "rows", lambda _: records)
    monkeypatch.setattr(make_splits, "sha", lambda _: "test")
    monkeypatch.setattr(make_splits, "jsonl", lambda *_: None)
    monkeypatch.setattr(make_splits, "write_json", lambda *_: None)
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    monkeypatch.setattr(Path, "write_text", lambda p, s, **kwargs: written.update(
        {(p.parent.name, p.stem): s.splitlines()}))
    make_splits.main()
    by_id = {r["sample_id"]: r for r in records}
    for target in prep.TOPICS:
        ids = prep.split_ids(records[::-1], target)
        assert ids == {part: written[target, part] for part in prep.PARTS}
        parts = {part: [by_id[sid] for sid in group] for part, group in ids.items()}
        assert {r["domain"] for r in parts["target_test"]} == {target}
        assert set().union(*ids.values()) == set(by_id)
        assert len(ids["source_val"]) == 5 * (2 + 1)
        assert all(not any(v.values()) for v in prep.overlap_counts(parts).values())


@pytest.mark.parametrize("key", ["sample_id", "group_id"])
def test_overlap_detection(key):
    parts = {p: [prep.canonical(i, row(str(i)))] for i, p in enumerate(prep.PARTS)}
    parts["target_test"][0][key] = parts["source_val"][0][key]
    with pytest.raises(ValueError, match=key):
        prep.overlap_counts(parts)


def test_target_guard():
    with pytest.raises(ValueError, match="forbidden"):
        prep.data.build_tokenized_split(Path("."), prep.DATASET, prep.PROTOCOL, "health",
                                        "target_test", None, allow_target=False)
