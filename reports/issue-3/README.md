# Issue #3：独立双分支 × 类条件领域对抗

**2026-11-18 终态：固定8项训练、8项best诊断、8项目标评价全部完成。** 下列命令保留为执行来源说明，不是再次启动指令。源/诊断/目标三审计已通过，完整解释见[mechanism_result_analysis.md](mechanism_result_analysis.md)，执行/资产核验见[final_execution_audit.json](final_execution_audit.json)，最终预算与文件检查见[final_resource_status.json](final_resource_status.json)。最终远端回读和Issue回执以本轮delivery.md为准。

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

## 本轮有限执行与结果核对

本轮正式执行由 `scripts/run_issue3_console.ps1` 顺序驱动，状态见 `console_status.json`，终态记录为 `console_workflow_result.json`。已启动时不要另开第二个 driver 或手动并发运行上述 GPU 阶段。`scripts/watch_issue3_console.ps1` 仅显示训练日志，不驱动队列；此安排不承诺关闭 Codex 或电脑后仍能自动接续。启动与窗口观察的实际记录见 `console_launch_audit.json`。

`scripts/audit_issue3_completed_sources.py` 只读取已保存的源预测、学习曲线、训练日志和权重字节摘要，重算已完成项的源指标并追溯所选 best。`scripts/audit_issue3_diagnostics.py` 要求 driver 终态且资源 ledger 无活动 session，再核对 408 个线性与 36 个 MLP 槽位、合法不可评估项、专家诊断和一次性目标评价证据。两者均不会启动模型前向、拟合或目标评价；前者输出 `source_result_audit.json`，后者输出 `diagnostics_result_audit.json`。这些报告层检查不能替代封存运行代码的 CPU、梯度和真实 smoke 证据。

最终按保存结果生成图时，使用 `scripts/plot_issue3_results.py --check-only` 先核对终态审计与八项结果，再在独立绘图环境中运行该脚本。共享训练环境未安装 matplotlib，不为绘图升级该环境。绘图只读汇总元数据，输出图、输入与图文件摘要，不增加实验结果或不确定性估计。`scripts/export_issue3_console.py` 可将原始 UTF-16 控制台日志的完整记录前缀另存为 UTF-8，并保留原文件与导出范围说明。

`scripts/audit_issue3_targets.py` 也只在流程终态、ledger 无活动 session 且目标锁身份通过后工作。它用 `predictions_target_test.jsonl` 重算固定阈值的指标，与 `target_result.json` 的 `target_metrics` 比对，并核对原始划分的 ID、标签和领域；原文不输出。结果仅写入 `target_result_audit.json`。这是保存结果的独立 CPU 核对，不重新运行模型、不重新选择权重或阈值，也不启动第二次目标前向。

`execution_ref_byte_audit.json` 核对计划中的 33 个源码、8 个配置和探针协议与正式执行提交的 Git 原始字节。源码实际包含 LF 和 CRLF，两者均按原字节封存；本工作树所用仓库 local `core.autocrlf=false`。重建 checkout 时保留这些字节，例如为创建 worktree 的 Git 命令显式设置 `-c core.autocrlf=false`，不要自动格式化封存路径的换行。该核对不把提交后才锁定的 `run_plan.json` 整体当作执行提交内的同字节文件。

### 计算状态与最终交付状态

`report_issue3.py` 的 `attempt_status.status=completed` 表示八项正式结果、诊断、目标结果和 best 保留记录齐备，是计算产物状态。它不单独证明驱动已退出、资源账本无活动会话、最终三份独立审计通过，或 PR/Issue 已远端读回。整轮交付状态以最终 RESULT_TEMPLATE 回执为准，逐项核对这些条件后才声明交付完成。`console_workflow_result.json` 的 `gpu_workflow_completed` 也不替代分析、归档和远端交付。

`plot_environment.json` 记录仅用于保存结果制图的独立 CPU 环境，位于 `outputs/issue-3/plot_environment`，包括安装临时目录在内都计入新增资产预算。共享训练环境没有安装或升级绘图库。制图前须先核验终态以及源结果、诊断结构和目标指标三份审计；绘图脚本自身的输入门禁不替代独立目标指标审计。
