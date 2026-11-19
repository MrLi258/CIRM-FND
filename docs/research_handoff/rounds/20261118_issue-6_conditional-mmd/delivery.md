# Issue #6 交付定位

本次采用 Issue #6 修订 1，固定契约提交为 `4ece8b6068bd1d6127cfbae1edca2c8b34f8fba4`。本地执行提交为 `5149c196545cdde4729bc75669444a07c4fad653`。此文件与本轮启动回执一同提交于同一 Draft PR #7。交付提交 SHA 及远端核验记录见 Issue #6 的启动回执评论。

| 证据 | 路径 |
|---|---|
| CPU 与数学检查 | `reports/issue-6/implementation_checks.json` |
| 全部离线资产、初始化及旧 R1 重载 | `reports/issue-6/offline_assets.json` |
| 候选计费、压力、公共配方及核尺度 | `reports/issue-6/preflight_ledger.json`、`performance_lock.json`、`kernel_calibration.json` |
| 实际执行锁与完整矩阵 | `reports/issue-6/run_plan.json`、`launch_lock.json` |
| 实际进程、时间和源训练证据 | `reports/issue-6/launch_receipt.json`、同目录各新配置的 `smoke.json` |
| 本机接续 | 本目录 `response.md` |

已读取本地测量与保存的证据。本机检查点和原始数据位于回执所列位置，权重备份状态为 backed_up=false。独立探针、机制诊断、目标评价及全版本归档留待用户再次唤起。本阶段未合并或晋升默认。

## 2026-11-19 后处理启动回执

训练终端于 03:41:07 +08:00 完成。八个源选 best 通过文件哈希和源预测复核，七项来自本轮新训练，英文 R1 复用 Issue #3 的 D。训练阶段累计 34521.23 秒。后处理执行提交为 `7d0e6236272118c5c097b2876d3f49b795daf963`，锁定提交为 `a2c8c305674565009027f19a309a002cc4b0199e`。

北京时间 09:00:59.853，已在 Explorer 创建的可见终端 `CIRM-FND Issue 6 - diagnostics and evaluation` 验证队列 PID 36828、真实 worker PID 36392。Weibo R0 的冻结权重对 16 条真实源训练记录产生 17 种有限表示，首批 logit 范围为 −22.7815 至 19.1432，优化更新为 0。后续依次执行其余源提取、固定探针与机制诊断、八格目标锁、七项新目标评价和一项旧预测复核、逐折分析与本机归档。

终端标记位于 `outputs/issue-6/postprocess/`，包括 `POSTPROCESS_COMPLETE`、`FAILED` 和 `BUDGET_STOPPED`。用户看到终端结束后以 Issue #6 再次唤起，核对终态、预算和本机归档，再交付同一 Draft PR 的最终结果。[训练核验](../../../../reports/issue-6/postprocess/training_acceptance.json) · [后处理源码锁](../../../../reports/issue-6/postprocess/launch_lock.json) · [进程与实批回执](../../../../reports/issue-6/postprocess/launch_receipt.json)。
