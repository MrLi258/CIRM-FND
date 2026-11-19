# Issue #6 交付定位

## 当前交付 · 首次科学评审已回应，等待复审

七项新训练和一项历史对照的独立诊断、八格目标评价与归档均已完成。中文 R3 对 R0 通过源机制筛选，目标 Macro-F1 下降 3.32 个百分点，AUROC 同样下降。英文三项保留 `inconclusive`。R1→R2 两种域探针同向反升；另外两项同时存在必要 MLP 未收敛、线性门槛失败与任务保留失败。默认晋升为 `not_in_scope`。[逐项答复](response.md) · [修订报告](../../../../reports/issue-6/final/report.md)

本次呈现修订基于科学证据 `db7e037ff9a5ee25221e9ce0808f077cb6e0174c` 和首次受审 HEAD `656eeff3ade3d056dc51fe4a9815d34aeab2712b`。旧执行锁、终态与证据索引中的报告摘要对应当时封存的报告字节；复核历史哈希请读取[原报告](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/final/report.md)。复现当前 Markdown 可在仓库根目录调用纯渲染函数 `issue6_post.archive_report.render_saved()`，返回 UTF-8 编码前的报告文本。输入仅为已保存的汇总、槽位记录和摘要。

## 历史交付 · 首次启动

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

<!-- issue6 generated archive -->
## 修订 1 的本地归档

后处理提交 `7d0e6236272118c5c097b2876d3f49b795daf963`。8 个源选 best 及锁定目标预测已核对。权重保存在原本机路径。

[全版本证据索引](../../../../reports/issue-6/final/evidence.json) · [机器可读结果](../../../../reports/issue-6/final/results.json)。队列终态和最终 CPU 墙时在 archive worker 退出后写入。
<!-- /issue6 generated archive -->

## 最终验收与错误定位

**评审证据提交**为 `db7e037ff9a5ee25221e9ce0808f077cb6e0174c`。已从 GitHub 按这个完整 SHA 读回并核对报告、机器结果、证据索引、结账状态与账本、原始堆栈、版本登记和研究交接入口的 Git blob 身份。科学评审待进行，运行验收已完成。[固定报告](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/final/report.md) · [固定账本](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/postprocess/phase_ledger.json)。

北京时间 2026-11-19 09:25:45，原终端在 CPU 归档的 best 身份核对处遇到 `KeyError: 'CIRM_ISSUE6_PLAN_SHA256'`。前 18 个阶段的源诊断、480 槽和 8 份锁定目标结果均已关闭。补充程序校验计划、原执行锁和结果摘要，将核实过的哈希传给原归档器。归档 worker 用时 8.0 秒，10:14:23 +08:00 写入 `POSTPROCESS_COMPLETE`，追加训练、探针拟合和目标前向次数均为 0。原窗口及原 `FAILED` 标记保留首次失败事实。最终状态读取 `reports/issue-6/postprocess/terminal_state.json`。

| 验收项目 | 结果 |
|---|---|
| 有限清单归档 | 8 个源选 best、480 个可评价槽、24 个冻结权重梯度诊断批、112 项专家干预、80 对专家和 8 份目标预测可追溯。英文 R1 的 `remove_2` 因残余权重为零不可评价。 |
| 机制判断 | 中文 R2 对 R1、R3 对 R2 均为 `not_supported`，R3 对 R0 为 `exploratory_support`。英文三项均为 `inconclusive`。两个英文条件 MLP 达到 200 epoch 上限，保留全部曲线。 |
| 默认与评审 | 默认晋升为 `not_in_scope`。Issue #6、Draft PR #7 进入科学评审交接。 |
| 实际源码 | 训练 `5149c196545cdde4729bc75669444a07c4fad653`，训练状态 I/O 恢复 `cc5141680f050e0958589099e584fc839a23a1fd`，后处理 `7d0e6236272118c5c097b2876d3f49b795daf963`，CPU 归档修复 `43ac3cfc42942e0fa494fb7634dcd58bb7fd1be5`。原 18 个阶段与首次失败状态的固定快照为 `6354a3096ef51c2860c912e326e3ea4d32afb188`。 |
| 关闭账本 | 全部 GPU 35,223.33 秒，其中后处理 702.11 秒。队列 CPU 1,044.08 秒，内含拟合 715.72 秒、其他 CPU 328.37 秒。为终态发布后的独立均值、符号与文件摘要回读另保守计入 10 秒，交付 CPU 合计 1,054.08 秒。新增资产实测峰值 6.18 GiB。 |
| 资产边界 | 8 个 best 逐一复核 SHA-256，均为 `retained_local`、`backed_up=false`。远端交付代码、分数、预测、诊断、失败与预算记录。原始新闻、权重和表示缓存保留于本机。 |

[原始归档堆栈](../../../../reports/issue-6/postprocess/archive_recovery/original_traceback.log) · [恢复锁](../../../../reports/issue-6/postprocess/archive_recovery/recovery_lock.json) · [最终状态](../../../../reports/issue-6/postprocess/terminal_state.json) · [关闭账本](../../../../reports/issue-6/postprocess/phase_ledger.json) · [全版本索引](../../../../CIRM-FND/variants/registry.yaml)。
