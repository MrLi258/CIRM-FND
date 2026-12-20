"""Asset gate only. Do not infer a new protocol for absent ARG-CN inputs."""

import json
from pathlib import Path
from .status_io import sha


def check_arg_cn(asset_root):
    folder = Path(asset_root) / "data/external/arg_cn"
    sizes = dict(train=5204, val=1951, test=1951)
    files = {s: folder / f"{s}.json" for s in sizes}
    missing = [p.name for p in files.values() if not p.is_file()]
    if missing:
        return dict(status="waiting_for_external_asset", missing=missing)
    hashes = {s: sha(p) for s, p in files.items()}
    try:
        texts = {}
        for split, path in files.items():
            rows = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(rows, list) or len(rows) != sizes[split]:
                raise ValueError(f"Unexpected {split} count")
            values = [r.get("content", r.get("text")) for r in rows]
            if not all(isinstance(x, str) and x.strip() for x in values):
                raise ValueError(f"Invalid {split} text")
            texts[split] = set(values)
        if texts["train"] & texts["test"]:
            raise ValueError("Exact train/test overlap")
        if hashes != {s: sha(p) for s, p in files.items()}:
            raise ValueError("Asset changed during verification")
    except (ValueError, TypeError, AttributeError) as e:
        return dict(status="invalid_external_asset", sha256=hashes, error=str(e))
    return dict(status="ready", counts=sizes, sha256=hashes, overlap=0)
