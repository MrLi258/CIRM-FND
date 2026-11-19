# Issue #6 科学评审修订答复

七项新训练和一项历史对照的诊断、锁定目标评价、分析与归档已完成。当前等待 PR #7 第二次科学复审。默认晋升为 `not_in_scope`。[第一次评审](review.md) · [修订报告](../../../../reports/issue-6/final/report.md)

| 项目 | 对评审的答复 |
|---|---|
| R-1 收敛标记 | 以逐槽记录标注单项，以两槽共同资格标注均值。480 项均可评价，478 项操作性收敛。两个到达上限的英文 MLP 及其条件均值保留星号。 |
| R-2 英文三项 | R1→R2 的 c 线性与 MLP 条件域 BA 同向上升 5.77、3.33 个百分点，观测不支持域混淆改善。R2→R3 缺一个合格 MLP，z 线性门槛与任务保留失败。R0→R3 缺两个合格 MLP，三处线性降幅均不足，任务保留失败。三项均维持 `inconclusive`。 |
| R-3 中文解释 | R3 对 R0 仅在本折所测源表示上取得探索性支持，目标 Macro-F1 和 AUROC 均下降。R1→R2、R2→R3 均未获支持。 |
| R-4 交付状态 | 当前入口记录复审阶段；下方保留首次启动及其后各阶段的原始回执。 |

## 历史记录 · 本地训练启动回执

修订 1 · `verified_started` · `launch_and_handoff`。观察截止于 2026-11-18T17:37:38.774276+08:00。

执行提交 `5149c196545cdde4729bc75669444a07c4fad653`。锁定 run_plan.json 的 SHA-256 为 `466c0bad0d0341d74afc084973a769f820a2ae952ee0d95c225abe79663a43ef`。
工作树 `D:\course_files\mentor_group\graduate_paper\cirm-issue-6`；Python `D:\course_files\mentor_group\graduate_paper\experiments\.venv\Scripts\python.exe`。

| 折 | 逻辑批 | 编码器 / 下游 token 预算 | 普通批 样本/s | 正文 token/s | R1 |
|---|---:|---:|---:|---:|---|
| weibo21 | 256 | 4096 / 8192 | 160.61 | 20011 | train_matched |
| en3 | 32 | 2048 / 4096 | 15.88 | 21036 | reuse |

两折共 7 个新训练。每折用 R3、辅助系数 1、完整逻辑批损失及长文压力检查选配方，整折估时计入匹配 R1。每项最多 20 epoch，源验证 patience 5。

预检与 smoke 累计 0.142 GPU 阶段小时。按跑满 20 epoch 估计，后续正式训练与源验证、保存约 25.78 小时。前置和训练合计上限 44 小时，后处理保留 4 小时；CPU 后处理限 8 小时和 480 槽。新增峰值限 20 GiB，空闲底线 25 GiB 加原子保存余量。

窗口 `CIRM-FND Issue 6 - source training`。在交互桌面验证 Explorer → conhost → queue → worker 祖先关系、终端可见性及队列互斥锁。
队列 PID 36268（2026-11-18T17:35:58.016870+08:00），实际 worker PID 25468（2026-11-18T17:36:00.854655+08:00）。
当前项 `issue-6_weibo21_disasters_R0_s2021_r01` 在 source_train 已完成 optimizer step 54。loss=0.17431325，梯度范数=3.259987，256 条样本、29413 个正文 token。

本地路径见下表。正式 best / last 在首次源验证后建立。

| 资产 | 绝对路径 |
|---|---|
| queue_log | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\outputs\issue-6\queue.log` |
| queue_state | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\outputs\issue-6\queue_state.json` |
| worker_log | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\reports\issue-6\issue-6_weibo21_disasters_R0_s2021_r01\worker.log` |
| steps_log | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\reports\issue-6\issue-6_weibo21_disasters_R0_s2021_r01\steps.jsonl` |
| live | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\reports\issue-6\issue-6_weibo21_disasters_R0_s2021_r01\live.json` |
| run_manifest | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\reports\issue-6\issue-6_weibo21_disasters_R0_s2021_r01\run_manifest.json` |
| best | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\outputs\issue-6\issue-6_weibo21_disasters_R0_s2021_r01\best.pt` |
| last | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\outputs\issue-6\issue-6_weibo21_disasters_R0_s2021_r01\last.pt` |
| gpu_ledger | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\outputs\issue-6\gpu_ledger.json` |
| smoke | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\reports\issue-6\issue-6_weibo21_disasters_R0_s2021_r01\smoke.json` |
| offline_assets | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\reports\issue-6\offline_assets.json` |
| performance_lock | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\reports\issue-6\performance_lock.json` |
| plan | `D:\course_files\mentor_group\graduate_paper\cirm-issue-6\reports\issue-6\run_plan.json` |

完成、失败及预算停止标记分别为 `outputs/issue-6/TRAINING_COMPLETE`、`FAILED`、`BUDGET_STOPPED`，均相对于本工作树。
队列在本机串行推进，覆盖源验证、早停、保存验收和每槽至多一次的有限恢复。终端关闭、系统睡眠和重启超出本次独立性验证。

agent_state=handed_back_to_user；awaiting_user_resume=true。
用户看到终端结束后可唤起：“继续 Issue #6，读取启动回执与锁定计划，核验实际进程、标记及产物，按原契约和剩余预算完成后处理与归档。”

<!-- issue6 generated results -->
## 修订 1 的本地结果

- weibo21_disasters · R2−R1 not_supported, R3−R2 not_supported, R3−R0 exploratory_support
- en3_covid · R2−R1 inconclusive, R3−R2 inconclusive, R3−R0 inconclusive

[逐折指标、收敛状态、解释限制与证据](../../../../reports/issue-6/final/report.md)。默认晋升为 `not_in_scope`。
<!-- /issue6 generated results -->

**最终回执 · 2026-11-19 10:14:23 +08:00。** 八格源诊断与锁定目标评价已完成。归档的首次报错及修复均可追溯，最终本机状态为 `POSTPROCESS_COMPLETE`。研究结果等待 PR 评审。见[发布定位与预算](delivery.md)。
