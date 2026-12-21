"""Offline audit. Only unpickle a trusted, independently checked file."""

import argparse
import hashlib
import json
import unicodedata

from issue10.status_io import sha, write_json
from . import stage_roots

TOPICS = ("politics", "entertainment", "business", "health", "society", "conflict")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def audit(frame):
    fields = ["text", "topic", "label"]
    if (
        not frame.columns.is_unique
        or not set(fields) <= set(frame.columns)
        or frame[fields].isna().any().any()
    ):
        raise ValueError("Need unique, non-null text/topic/label columns")
    records = {}
    for text, topic, label in frame[fields].itertuples(index=False, name=None):
        topic = str(topic).strip().casefold()
        if (
            not isinstance(text, str)
            or not text.strip()
            or topic not in TOPICS
            or label not in (0, 1, "0", "1")
        ):
            raise ValueError("Expected nonempty text, six known topics and binary labels")
        normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        key = digest(normalized)
        value = (topic, int(label))
        if records.setdefault(key, value) != value:
            raise ValueError("Duplicate text has conflicting topic or label")
    if set(t for t, _ in records.values()) != set(TOPICS) or {y for _, y in records.values()} != {0, 1}:
        raise ValueError("Incomplete topic or label coverage")
    by_topic = {t: [] for t in TOPICS}
    for key in sorted(records):
        by_topic[records[key][0]].append(key)
    folds = {}
    for t in TOPICS:
        source = sorted(k for k, (topic, _) in records.items() if topic != t)
        folds[t] = dict(source_ids=source, target_ids=by_topic[t], sha256=digest([source, by_topic[t]]))
    return dict(
        status="audited",
        rows=len(frame),
        duplicates=len(frame) - len(records),
        label_semantics="pending dataset documentation",
        records_sha256=digest(records),
        records=records,
        folds=folds,
        manifest_sha256=digest(folds),
    )


def inspect(folder, trusted_sha256=None):
    paths = sorted(folder.glob("*.pkl"))
    if not paths:
        return dict(status="waiting_for_external_asset", folder=str(folder))
    if len(paths) != 1:
        raise ValueError("Expected exactly one FineFake .pkl")
    path = paths[0]
    actual = sha(path)
    if trusted_sha256 != actual:
        return dict(status="waiting_for_trusted_sha256", sha256=actual)
    import pandas as pd

    return dict(**audit(pd.read_pickle(path)), file_sha256=actual)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trusted-sha256", help="Only for a trusted pickle, which can execute code")
    roots = stage_roots()
    result = inspect(roots.asset / "data/external/finefake", p.parse_args().trusted_sha256)
    dest = roots.report / "finefake" / (result.get("file_sha256", result["status"]) + ".json")
    write_json(dest, result)
    print(result["status"], dest)


if __name__ == "__main__":
    main()
