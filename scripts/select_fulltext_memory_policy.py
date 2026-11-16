"""Select measured activation-retention limits without editing the sealed campaign."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    selected = {}
    for dataset in ("weibo21", "en3"):
        path = args.report / dataset / "summary.json"
        if not path.is_file():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        candidates = [
            row for name, row in rows.items()
            if name != "baseline"
            and row.get("ordinary_speedup", 0) >= 1.025
            and row.get("extreme_speedup", 0) >= 0.98
            and row.get("peak_allocated_gib", 100) < 10
            and row.get("peak_reserved_gib", 100) < 13
            and row.get("validation_max_abs_logit_delta", 1) <= 1e-5
            and row.get("max_loss_delta", 1) <= 5e-4
            and row.get("max_gradient_norm_delta", 1) <= 1e-3
        ]
        if candidates:
            # Ignore timing noise when several ceilings retain the same work.
            best = max(r["ordinary_speedup"] for r in candidates)
            fastest = max(candidates, key=lambda r: r["ordinary_speedup"])
            row = min((r for r in candidates if r["ordinary_speedup"] >= best / 1.02
                       or abs(r["mean_retained_encoder_tokens"] - fastest["mean_retained_encoder_tokens"]) < 1),
                      key=lambda r: r["retain_limit"])
            selected[dataset] = dict(retain_limit=row["retain_limit"], reserve_gib=4.5,
                                     evidence=path.relative_to(ROOT).as_posix(),
                                     ordinary_speedup=row["ordinary_speedup"],
                                     extreme_speedup=row["extreme_speedup"])
    policy = dict(version="activation_retention_v1", models=["cirm_fnd"], datasets=selected,
                  code_sha256={name: hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest()
                               for name in ("fulltext_memory_policy.py", "run_fulltext_memory_worker.py")})
    path = ROOT / "reports/finetune_fulltext_20261113/memory_policy.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    print(json.dumps(policy, indent=2), flush=True)


if __name__ == "__main__":
    main()
