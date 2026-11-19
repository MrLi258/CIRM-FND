"""Refresh research continuity docs from saved metadata; no training or network calls."""
from __future__ import annotations

import hashlib
import argparse
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "research_handoff"
TZ = timezone(timedelta(hours=8))


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name: str, content: str):
    path = DOCS / name
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content.rstrip() + "\n", encoding="utf-8")
    os.replace(temp, path)


def local_time(value: str) -> str:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(TZ).strftime("%Y-%m-%d %H:%M:%S %z")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-root', type=Path, default=ROOT,
                        help='Read saved experiment metadata from this root; write only this worktree docs.')
    args = parser.parse_args()
    asset_root = args.asset_root.resolve()
    route = load(DOCS / "route.json")
    archive = asset_root / route["archive_dir"]
    progress_path = asset_root / route["progress_path"]
    # Read one snapshot of each input; do not combine partially written JSON.
    progress_bytes = progress_path.read_bytes()
    progress = json.loads(progress_bytes.decode("utf-8-sig"))
    metrics = load(archive / "metrics.json")
    manifest = load(archive / "manifest.json")
    generated = datetime.now(TZ).isoformat(timespec="seconds")
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip())
    rows = []
    labels = {"weibo21_lodo_v1": "Weibo21 未见域", "en3_m3fend_lodo_v1": "En-3 未见域"}
    for key, group in metrics["same_seed_full_pairs"].items():
        dataset, protocol = key.split("/", 1)
        label = labels.get(protocol, ("Weibo21" if dataset == "weibo21" else "En-3") + " 已知域")
        f1 = group["metrics"]["macro_f1"]
        rows.append(f"| {label} | {100*f1['frozen_seed2021']:.2f} | {100*f1['finetune_seed2021']:.2f} | {f1['delta_pp']:+.2f} |")
    group_labels = {"full_cirm_fnd": "CIRM-FND 完整模型", "ablation": "中文消融", "baselines": "基线与参考"}
    group_lines = [f"- {group_labels.get(k, k)}：{v['completed']}/{v['total']}。" for k, v in progress["groups"].items()]
    github = route["github"]
    current = f"""# CIRM-FND 当前研究状态

整理时间：{generated}。进度来源时间：{local_time(progress['updated_utc'])}。结果快照时间：{local_time(metrics['created_at_utc'])}。

## 已保存的实验进度

seed {progress['seed']} 完成 {progress['completed']}/{progress['total']}，剩余 {progress['total']-progress['completed']} 项。

{chr(10).join(group_lines)}

进度文件最后记录状态 `{progress['state']}`，当前项 `{progress.get('active_job')}`，batch={progress.get('active_batch_size')}。这是磁盘快照；本次维护未核验实时进程，不据此估算剩余时间。

## 已完成的可比结果

同 seed 2021 的 Macro-F1，单位为百分数；变化单位为百分点。

| 数据与协议 | 冻结与截断 | 微调与全文 | 变化 |
|---|---:|---:|---:|
{chr(10).join(rows)}

新旧同时改变编码器是否训练、文本处理及部分 batch、精度和 dropout 行为，不能作单因素归因。未见域与已知域使用不同协议；单种子不报告跨种子 SD。新全文路径按编码器位置上限分窗后拼接 token 表示，并非全局无限长注意力。

## 当前结论

模型具备真假分类能力，但“内容表示去域—专家形成通用判别分工—辅助约束改善未见域泛化”的证据链尚未成立。原有领域头能从内容表示读出领域信息；门控平衡、低一致性损失和总准确率不能替代机制验证。具体测量范围与限制见完整报告，后续验证见 OPEN_QUESTIONS.md。

专家的目标是域无关的判别能力，例如矛盾或逻辑线索，不是军事、健康等领域专家。当前没有语义分工标签，也未证实这些能力已自动形成。

## 版本与证据

- 本地 Git HEAD：`{git_head}`；已有跟踪文件改动：{str(git_dirty).lower()}。此 HEAD 只标识当前工作区基底，不代表各次训练实际源码。
- 实际训练版本以 run manifest、封存 runtime_source 和源码哈希为准。
- 结果与诊断快照：`{route['archive_dir']}`；证据 SHA-256 见 `evidence.json` 和原包 `manifest.json`。
- 进度源：`{route['progress_path']}`；旧批次与新批次分别保留。
- 唯一交接渠道：[GitHub 仓库]({github['repository_url']})，默认分支 `{github['default_branch']}`。交接入口为 `{github['handoff_path']}`，按远程已核验的提交 SHA 和仓库文件路径定位。

本次刷新只生成本地文件，不确认远程发布。评审保存于 `{github['review_dir']}`；网页版只有 GitHub 只读权限时不能自动回写，须核验 GitHub 上的评审记录后才算回传。
"""
    pieces = [current]
    attempt_path = ROOT / 'reports/issue-3/attempt_status.json'
    if attempt_path.is_file():
        attempt = load(attempt_path)
        addition = f"""

## Issue #3 独立尝试

任务修订 {attempt['task_revision']}；状态 `{attempt['status']}`，阶段 `{attempt['current_stage']}`。
此处来源为本地 [attempt_status.json](../../reports/issue-3/attempt_status.json)，证据时间 {attempt['updated_at']}。
完成情况：{attempt['summary']}。正式完成 {attempt['formal_completed']}/8；GPU 累计 {attempt['gpu_seconds_used']} 秒。
接手基准 `c483208d46bef1f2e6d46e8f4fa29020b446d766`；新旧运行分开登记，默认模型未变。
上述旧队列进度来自只读资产根 `{asset_root}`，不是本任务训练进度。
"""
        current += addition
        pieces = [current]
    issue6_path = ROOT / 'reports/issue-6/postprocess/training_acceptance.json'
    if issue6_path.is_file():
        acceptance = json.loads(issue6_path.read_text(encoding="utf-8"))
        current += (f"\n## Issue #6 类别条件 MMD\n\n源训练队列于 {acceptance['terminal_ended']} 完成。"
                    f"已核验 {len(acceptance['rows'])} 个源选 best；预检至训练累计 GPU 阶段 "
                    f"{acceptance['training_gpu_seconds'] / 3600:.4f} 小时。"
                    "见[训练验收](../../reports/issue-6/postprocess/training_acceptance.json)"
                    "和[本轮交付](rounds/20261118_issue-6_conditional-mmd/delivery.md)。\n")
        result_path = issue6_path.parents[1] / "final" / "results.json"
        terminal_path = issue6_path.with_name("terminal_state.json")
        if result_path.is_file() and terminal_path.is_file():
            terminal = json.loads(terminal_path.read_text(encoding="utf-8"))
            if terminal["status"] == "POSTPROCESS_COMPLETE":
                result = json.loads(result_path.read_text(encoding="utf-8"))
                current += (f"\n后处理于 {terminal['ended_at']} 完成，包括 {result['probe_evaluable']} 个可评价探针，"
                            f"其中 {result['probe_converged']} 个达到预声明收敛条件。"
                            "八格目标指标、逐折机制判断和归档恢复见[最终报告](../../reports/issue-6/final/report.md)"
                            "与[关闭账本](../../reports/issue-6/postprocess/phase_ledger.json)。\n")
        pieces = [current]
    for name in ("BACKGROUND.md", "DECISIONS.md", "OPEN_QUESTIONS.md"):
        pieces.append((DOCS / name).read_text(encoding="utf-8"))
    handoff = "# CIRM-FND GitHub 研究交接\n\n从 GitHub 上已核验的指定提交读取本页与相关证据。区分已保存的事实、研究判断和待验证建议；模型评审回复不构成启动训练的指令。\n\n" + "\n\n---\n\n".join(pieces)
    files = [archive / "manifest.json", archive / manifest["main_report"], archive / manifest["code_excerpt"], archive / "metrics.json", archive / "diagnostic_summary.json", archive / "implementation_audit.json"]
    evidence = {"generated_at": generated, "git_head": git_head, "tracked_worktree_dirty": git_dirty,
                "progress_updated_utc": progress["updated_utc"], "progress_sha256": hashlib.sha256(progress_bytes).hexdigest(),
                "results_snapshot_utc": metrics["created_at_utc"],
                "asset_root": str(asset_root),
                "artifacts": [{"path": p.relative_to(asset_root).as_posix(), "bytes": p.stat().st_size, "sha256": digest(p)} for p in files]}
    write("CURRENT_STATE.md", current)
    write("HANDOFF_CURRENT.md", handoff)
    write("evidence.json", json.dumps(evidence, ensure_ascii=False, indent=2))
    print(json.dumps({"written": ["CURRENT_STATE.md", "HANDOFF_CURRENT.md", "evidence.json"], "progress": f"{progress['completed']}/{progress['total']}", "snapshot_utc": progress["updated_utc"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
