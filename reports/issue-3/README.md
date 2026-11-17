# Issue #3：独立双分支 × 类条件领域对抗

本目录对应 [Issue #3](https://github.com/MrLi258/CIRM-FND/issues/3) 修订 1；基准提交 `c483208d46bef1f2e6d46e8f4fa29020b446d766`。用户直接指令已授权完整有限尝试。当前完成范围看 [attempt_status.json](attempt_status.json) 和 [最终回传](../../docs/research_handoff/rounds/20261117_issue-3_dual_conditional/response.md)，不要把已实现代码、合成检查或预生成运行清单当成正式训练结果。

## 实现和证据

- [冻结接手契约](task_contract.md)、[接手回执](takeover.md)、[资产检查](asset_preflight.json)。
- [实现检查](implementation_checks.json)、[梯度检查](gradient_checks.json)、[诊断代码检查](diagnostic_checks.json)、[运行保护检查](validation_summary.json)。
- [初始化](initialization_manifest.json)、[八项运行计划](run_plan.json)、[真实源域 smoke 样本覆盖](smoke_selection.json)。分词覆盖不是训练 smoke；后者必须实际通过 CUDA BF16 encoder／FP32 下游的前向、反向、更新与重载检查。
- [固定探针协议](probe_protocol.json)、[四格状态／结果](paired_results.csv)、[机制说明](mechanism_review.md)。未执行项为空值，不填 0 分。不同语言分开报告；单 seed 不报告跨 seed SD。
- 每个 `issue-3_<dataset>_<target>_<cell>_s2021_r01/` 有自己的运行 manifest。只有源验证选出的 best 才能进入诊断和统一目标评价；source-val 曾参与选模，机制诊断不等于新的独立确认集。

## 隔离和固定预算

代码根是本独立 worktree；只读资产根是 `D:/course_files/mentor_group/graduate_paper/experiments`；输出默认是本 worktree 下 `outputs/issue-3`；张量公共组件来自本 worktree 内锁定的 `reports/dual_domain_20261112/runtime_source`。不复制大型原始数据和预训练权重，不修改旧运行包或环境。

固定顺序：中文 A→B→C→D，英文 A→B→C→D；train/split seed 2021、B32、全文独立分窗、最多 20 epoch／patience 5。smoke 每配置累计最多 20 次预留 optimizer steps；正式每项最多一次恢复。48 GPU 小时按 GPU 阶段墙钟保守计费（包含阶段内 CPU 与保存耗时），守护计时到限仅终止本次工作进程。新产物上限 20 GiB，保留 25 GiB 磁盘底线和原子保存余量。只允许记录 OOM 后降低内部 token budget，不改变科学配置或静默截断。

全部本轮 best 保留本地；活动运行保留一份 last／optimizer，成功重载 best 后只清理该运行的 last。旧资产不删除。GitHub 仅保存代码、配置、可分享元数据和结果；原文、预训练权重、checkpoint、表示缓存不上传。

实施时预先在上述 48 小时内划出 2 小时收尾余量：保守累计达到 46 小时后停止新增优化器工作，记录预算停止原因，将剩余额度留给已完成集合的诊断与评价；48 小时硬上限不变。这是资源执行策略，不是新模型、额外预算或按成绩删选候选；若余量仍不足，同样如实保留 partial。

## 原授权范围内的继续入口

在本独立 worktree 使用旧环境的 Python（不升级环境）。各命令先核验固定输入、来源及阶段要求；GPU 命令发现旧训练进程时记录 `waiting_for_resource` 并退出，不抢占或后台等待。若本次停在资源等待，解除资源占用后继续原任务，不重新申请同一范围授权。正式运行应沿用项目要求，在独立可见终端执行。

```powershell
$IssuePython = 'D:/course_files/mentor_group/graduate_paper/experiments/.venv/Scripts/python.exe'
$IssueAssets = 'D:/course_files/mentor_group/graduate_paper/experiments'
& $IssuePython -m cirm_attempts.runner prepare --asset-root $IssueAssets
& $IssuePython -m cirm_attempts.runner smoke --asset-root $IssueAssets
# 所有八项 smoke 通过、执行源码已提交、CPU 证据对应当前源码后才可锁定。
& $IssuePython -m cirm_attempts.runner lock --asset-root $IssueAssets
& $IssuePython -m cirm_attempts.runner train --asset-root $IssueAssets
& $IssuePython -m cirm_attempts.runner diagnose --asset-root $IssueAssets
& $IssuePython -m cirm_attempts.runner lock-target --asset-root $IssueAssets
& $IssuePython -m cirm_attempts.runner evaluate-target --asset-root $IssueAssets
& $IssuePython scripts/report_issue3.py
```

发生失败时先核对 manifest、恢复次数、完整 last 及实际资源；在原上限内用同一 run_id 继续。不得将以上命令无条件串联到失败阶段之后。`lock-target --partial-reason` 仍会要求实际失败／预算证据，不是任意跳过候选的开关。目标集合一旦锁定，拒绝继续本轮 smoke／正式训练。不可恢复时如实归档 partial／blocked，不清空状态重跑。

本任务不自动合并 PR，不改 `CIRM-FND/champion.yaml` 或旧默认执行入口。四种方法全部保留，包括以后可能得到的失败或负结果。架构标签依项目约定不移动，未声称平台已设置标签保护。
