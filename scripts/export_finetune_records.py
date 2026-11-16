"""Archive completed full-text run metadata without touching training or weights."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKS = ("finetune_fulltext_v1", "finetune_fulltext_large_batch_v1", "finetune_fulltext_batch_ceiling_v1")
FILES = ("result.json", "run_manifest.json", "training_complete.json", "protocol_frozen.json",
         "metrics_source_val.json", "source_token_coverage.json", "baseline_execution_policy.json")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Snapshot differs; choose a new --snapshot: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, help="New archive suffix, for example 20261117")
    args = parser.parse_args()
    if not args.snapshot or any(c not in "0123456789abcdefghijklmnopqrstuvwxyz_-" for c in args.snapshot):
        parser.error("snapshot must use lowercase ASCII letters, digits, underscore or hyphen")
    dest = ROOT / "reports/finetune_fulltext_20261113" / ("completed_records_" + args.snapshot)
    if dest.exists():
        parser.error(f"Snapshot directory already exists; choose a new --snapshot: {dest}")
    rows, files = [], []
    for track in TRACKS:
        for result_path in sorted((ROOT / "outputs" / track).glob("*/result.json")):
            run = result_path.parent
            result_bytes = result_path.read_bytes()
            result = json.loads(result_bytes)
            manifest = json.loads((run / "run_manifest.json").read_bytes())
            if result["job"] != run.name:
                raise ValueError(f"Run identity mismatch: {run.name}")
            for name in FILES:
                source = run / name
                if not source.is_file():
                    continue
                data = result_bytes if name == "result.json" else source.read_bytes()
                json.loads(data)  # Reject incomplete writes, not merely an existing filename.
                relative = Path(track) / run.name / name
                write_once(dest / relative, data)
                files.append({"source": source.relative_to(ROOT).as_posix(), "archive": relative.as_posix(),
                              "bytes": len(data), "sha256": sha(data)})
            metrics = result["target_metrics"]
            rows.append({"track": track, "job": run.name, "seed": result["seed"], "dataset": result["dataset"],
                         "protocol": result["protocol"], "model": result["model"], "target": result["target"],
                         "ablation": result.get("ablation") or "full", "batch_size": manifest["cfg"]["batch_size"],
                         "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
                         "result_path": (Path(track) / run.name / "result.json").as_posix()})
    if not rows:
        raise RuntimeError("No completed result records found")
    index_path = dest / "manifest.json"
    created = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    progress = json.loads((ROOT / "reports/finetune_fulltext_20261113/progress_seed2021.json").read_bytes())
    index = {"created_at": created, "scope": "Completed result.json records; immutable metadata copies, no model weights or news text.",
             "record_count": len(rows), "unique_seed2021_jobs": len({r["job"] for r in rows if r["seed"] == 2021}),
             "tracks": {t: sum(r["track"] == t for r in rows) for t in TRACKS},
             "progress_snapshot": progress, "files": files}
    write_once(index_path, (json.dumps(index, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_once(dest / "INDEX.csv", csv_buffer.getvalue().encode("utf-8"))
    readme = f"""# 已完成微调全文实验的轻量归档

快照时间：{created}。共 {len(rows)} 个实际配置记录，覆盖 {index['unique_seed2021_jobs']} 个 seed 2021 作业。

[逐项索引](INDEX.csv)保留实际训练轨道、batch、seed、协议和指标；[文件清单](manifest.json)记录源位置及原始字节 SHA-256。同名作业在不同轨道下分别保存，不将不同配置合并为独立重复实验。

索引中的 macro_f1 与 accuracy 来自 result.json 的 target_metrics，使用 0–1 数值，不是百分数；索引不重新选模或计算跨种子统计。

只复制已经产出 result.json 的作业元数据，包括实际 run manifest、选模及重载信息、token 覆盖摘要。模型权重、原始新闻、逐样本预测和可变 live 诊断仍在训练机。存在记录不表示可以凭此仓库直接恢复训练。

进度文件在归档时记录 {progress['completed']}/{progress['total']}，来源时间 {progress['updated_utc']}；这是文件快照，未在本次归档中核验实时进程。每次后续归档使用新的 snapshot 名称，保留本目录原样。
"""
    write_once(dest / "README.md", readme.encode("utf-8"))
    for item in files:
        assert sha((dest / item["archive"]).read_bytes()) == item["sha256"]
    print(json.dumps({"directory": dest.relative_to(ROOT).as_posix(), "records": len(rows),
                      "seed2021_jobs": index["unique_seed2021_jobs"], "files": len(files),
                      "bytes": sum(f["bytes"] for f in files)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
