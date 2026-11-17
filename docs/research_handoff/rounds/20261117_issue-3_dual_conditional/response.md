# Issue #3 执行回传（进行中：中文四格与英文 A/B/C 完成）

角色：Codex 执行者。Issue #3／task_revision 1／attempt_id issue-3。交付状态为 **进行中阶段快照，正式训练 7/8**；这不是本轮最终执行回传。

**后续监控方式更新（23:48+08:00）**：用户因夜间断网要求停止助手持续轮询，保留本地有限计算，之后再唤醒完成剩余审计和交付。原范围未取消，训练没有停止。再次接手先读 [OFFLINE_HANDOFF.md](OFFLINE_HANDOFF.md)，不要把下文 22:22 快照当作唤醒时的实时状态，也不要重复启动活动进程。

整理时间：2026-11-17T22:26:17+08:00。本页采用的结果证据时间为 `2026-11-17T22:22:18.865979+08:00`；状态证据时间为 `2026-11-17T22:22:21.968196+08:00`，其中进程观察时间为 `2026-11-17T22:22:18.865979+08:00`。以下计数固定于该快照，不代表读取本页时的实时进度。

## 实际完成范围

独立 worktree 为 `D:/course_files/mentor_group/graduate_paper/cirm-issue-3`，分支为 `codex/issue-3-dual-conditional`。已实现 A/B/C/D 四种方法、有限运行器、源域诊断和统一目标评价门禁。

历史验证记录为 41 项 CPU 用例通过、28 项 split／encoder 哈希匹配及真实源域 tokenizer 覆盖通过；本次文档整理没有重新运行这些测试。八项 CUDA BF16 encoder／FP32 下游 smoke 均已通过，每项 20 步，累计预算 189.4277 秒，重载源预测差值均为 0。正式训练由公共未训练初始化重置，不沿用 smoke 权重。

13:28 阶段快照已记录 Weibo21 disasters 的 A/B/C/D 全部正式完成，合计 47 个逻辑训练轮、9400 次优化器更新，恢复均为 0；15:45、19:23 节点分别记录 En-3 covid A、B 完成，历史节点均保留于 JOURNAL。英文 C 于 `2026-11-17T22:21:14.597514+08:00` 完成；截至本次 22:22 快照，固定矩阵为 7/8，英文 D 已进入正式训练，其进程在该快照中被观察为运行中。D 的首个正式调用记录时间为 `2026-11-17T22:21:21.489487+08:00`，从配对未训练初始化开始，retry_id=0。真实 best 机制诊断 **0/8**，统一目标评价 **0/8**，目标成绩仍为空。继续按原固定清单执行，不按当前源成绩删选候选。

旧队列最初占用 GPU，曾记录 waiting_for_resource。用户随后表示已自行停止旧进程、释放 GPU；12:30+08:00 只读核验后继续 smoke 和正式训练。Codex 未终止旧任务，未自动重启旧基线，原工作树与检查点保留。

## 执行与输入身份

- base_commit：`c483208d46bef1f2e6d46e8f4fa29020b446d766`。
- 架构实现／CPU 与 smoke 源码快照：`24a074827142b07f5736f021a8289a01406a12d6`。
- 正式 execution_code_ref：`c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`，来自锁定计划及实际运行 manifest。架构标签与正式执行身份分开记录。
- `reports/issue-3/execution_ref_byte_audit.json` 保存了 33 个源码文件、8 份配置和固定 probe protocol 与 c6 提交原始 Git blob 的逐字节 SHA-256 核对，审计通过；保留 LF/CRLF 原字节，不将可变、自引用的整份 run_plan 当作执行源码比较。该审计不代表新增训练或机制验证。
- 两折为 Weibo21 disasters／En-3 covid；train/split seed 2021，B32，全文独立分窗，encoder 微调，CUDA BF16 encoder／FP32 下游，固定阈值 0.5。encoder revision、输入／split 哈希、初始化及完整采样摘要见 `reports/issue-3/run_plan.json`、`initialization_manifest.json`；实际软件版本见 `environment.json` 和 `environment_packages.json`。
- run_id 为 `issue-3_weibo21_disasters_{A,B,C,D}_s2021_r01` 与 `issue-3_en3_covid_{A,B,C,D}_s2021_r01`。实际命令见逐运行 manifest 的 `command`；有限阶段入口见 `reports/issue-3/README.md` 和控制台记录。

## 中文源验证成绩与选择位置

下表仅为**源验证**，每项使用源域等权 Macro-F1、随后更低样本均值 BCE、随后更早权重的既定选择规则。Macro-F1 单位为百分数；BCE 为样本均值。best 轮／步与实际训练结束轮／步分别列出，不能互换。四项均在连续 5 轮未改善后停止。

| 方法 | 源域等权 Macro-F1 (%) | 源验证 BCE | best 轮 / 步 | 实际总轮 / 总步 | 恢复次数 |
|---|---:|---:|---:|---:|---:|
| A | 90.1426 | 0.370165 | 3 / 600 | 8 / 1600 | 0 |
| B | 91.8164 | 0.667237 | 6 / 1200 | 11 / 2200 | 0 |
| C | 91.4466 | 0.439358 | 10 / 2000 | 15 / 3000 | 0 |
| D | 90.7223 | 0.553137 | 8 / 1600 | 13 / 2600 | 0 |

## 英文 A/B/C 源验证成绩与选择位置

En-3 covid 单独报告，不与中文四格合并排名。A/B/C 均在连续 5 轮未改善后停止，恢复次数均为 0，best 重载源预测最大绝对差均为 0。D 尚未完成，英文四格比较目前不足。

| 方法 | 源域等权 Macro-F1 (%) | 源验证 BCE | best 轮 / 步 | 实际总轮 / 总步 | 恢复次数 |
|---|---:|---:|---:|---:|---:|
| A | 81.9542 | 0.306584 | 2 / 1020 | 7 / 3570 | 0 |
| B | 83.2126 | 0.383241 | 6 / 3060 | 11 / 5610 | 0 |
| C | 84.2267 | 0.385296 | 4 / 2040 | 9 / 4590 | 0 |

英文 B 相对 A 的源域等权 Macro-F1 点差为 **+1.2583 个百分点**；这仅是同折单 seed 的源验证观测，不作统计显著性判断，也不代表目标泛化或机制成立。B 是独立双映射／无条件对抗版本，不是 D；当前没有最终胜者结论。

C 的源域等权 Macro-F1 为 84.2267%，但样本整体 Macro-F1 为 **81.0666%**，低于 A 的 **82.0092%**；C 的 gossipcop／politifact 域内 Macro-F1 分别为 80.5509%／87.9024%。不同聚合口径可能呈不同方向，不能笼统称 C 的源任务全面提高。C 的正式训练闭合会话为 10749.6421 秒，保存的完成更新共处理 220437165 token，峰值 allocated 显存为 4.8175 GiB；该会话时间包含训练 CPU、源验证和检查点 IO，不是纯 GPU kernel 时间。

英文 A best 的 SHA-256 为 `6663d0d55aebc2c50ef0e5a71406ea9de3beedc486610167c9135f39baedbfe2`，本地保留位置为 `outputs/issue-3/issue-3_en3_covid_A_s2021_r01/best.pt`（相对本独立工作树）。英文 B best 的 SHA-256 为 `65c96ed9a934234d7d4f3379a620f16885a4eef11110b590232f6c84b575673b`，位置为 `outputs/issue-3/issue-3_en3_covid_B_s2021_r01/best.pt`。英文 C best 的 SHA-256 为 `f8d515e277f94e48cf7f5b351c3f7739d14b16effac6270db60dbd5a23248847`，位置为 `outputs/issue-3/issue-3_en3_covid_C_s2021_r01/best.pt`。三项 hash 均已由资产记录核对，未上传权重。

16:31 阶段的只读审计已补充追溯 best 对应的最后一次已完成优化器更新；19:23、22:22 审计分别增加英文 B、C。中文 A/B/C/D 此次更新的辅助损失系数 `s(t)` 均为 1；英文 A 仍为 **0.5（爬坡期）**，英文 B/C 为 **1（完整强度）**。该数值仅描述产生所选权重的最后一次更新，不是整个训练期间的恒定系数或累计作用量；中文 A 也只是到第 3 轮最后一次更新才达到 1。最终比较须同时保留所选轮次、步数和辅助项阶段，不能把所有差异归于充分训练后的对抗目标。唯一匹配依据为 `source_result_audit.json` 中的学习曲线记录与训练日志 `retry_id + step`；七个完成项各 20 条检查通过，未完成项不作推断。

源证据为 `reports/issue-3/normalized_results.json`、各运行 `metrics_source_val.json`、`predictions_source_val.jsonl`、`learning_curve.jsonl` 和 `run_manifest.json`。`source_result_audit.json` 于 `2026-11-17T22:22:05.110564+08:00` 对七个已完成运行的身份、选模位置、预测重算指标及保留权重摘要进行了只读 CPU 审计，七项均通过；它未读取目标文本／成绩、未拟合探针、未加载权重做前向。本次文档更新只读取这些已保存审计结果。

`reports/issue-3/numerical_trajectory_audit.json` 固定了 A/C 首轮各 510 条完整训练日志及学习曲线首行的原始字节前缀 SHA。初始 RNG、初始化和首轮采样一致，辅助加权项均为零；第 1 步保存的裁剪前梯度范数相差约 3.8×10⁻⁶，第 2 步分类损失开始分歧。具体来源尚未定位，不能归因于条件对抗收益、seed 方差或已确认 bug，也不能把第一次范数分歧归因于其后才执行的 fused AdamW 更新。附录编制时 C 仍运行，其范围始终是首轮限定观察；C 后来完成不改变该历史范围。保留既有 CUDA 非逐位确定性限制，没有为此新增前向、测试或重跑。

源验证差异尚不能回答内容表示是否减少专家可读域信息，也不能代表目标域泛化。best 条件领域探针、MLP 挑战、专家干预与统一目标评价仍未执行，不预判 D 获胜。后续四格分析必须保留容量净增 1,082,623 参数、单 seed、已观察目标的探索性质；不报告跨 seed SD，不给专家贴语义名称。

## 资产、预算与未完成项

中文四项及英文 A/B/C 共七项 best 均已实际重载验证，并在 `asset_status.json` 中逐项核对本地路径和 SHA-256，状态为 `retained_local`、`backed_up=false`。其本轮 last／optimizer 仅在 best 验证后按既定策略清理。英文 D 尚在运行，其 last／best 情况以其后续带时间记录为准，本页不把尚未完成的权重记作最终 best。`preservation_check.json` 于 `2026-11-17T22:22:17.146626+08:00` 对 79 个既定保护对象核验通过；该清单范围和观察时间不等同于全盘或全程保证，也未将源码上传等同于权重备份。

22:22 状态快照的保守累计预算为 35186.2724 秒（含已闭合阶段和活动阶段只读估计，不是纯 GPU kernel 时间）；本轮新增资产约 3.289 GiB，磁盘空闲约 83.339 GiB。原始字节数和观察时间见 `attempt_status.json` 的 `storage` 与 `process_observed_at`。上限仍为 8 项正式配置、48 GPU 小时、20 GiB 新资产、25 GiB 空闲底线及每项一次恢复；其中 2 小时预留收尾，46 小时停止优化器工作。没有发生额外配置、seed 或折的扩展。

未完成项是英文 D 正式训练（运行中）、八项 best 机制诊断、统一目标评价、最终结果分析与归档回执；当前不是失败或最终 partial 结论，原授权范围内继续推进。

## 归档、默认项与远端发布状态

四版本方法和配置位于 `CIRM-FND/variants/<variant_id>/`，登记见 `registry.yaml`。四个 `arch/<variant_id>-r1` 标签均保持指向架构实现提交 `24a074827142b07f5736f021a8289a01406a12d6`，此前已通过 GitHub refs 回读；依项目约定不移动，不声称平台标签保护。数据原文、预训练权重、checkpoint 和表示缓存不上传 GitHub。

继续通过主要 [Draft PR #4](https://github.com/MrLi258/CIRM-FND/pull/4) 交付；champion／旧默认入口未变，不自动合并。最近已发布并远端回读的六项阶段提交为 `91ccef5f9c0d8f206a57911023d5eb3ea6908d98`，凭证见 `reports/issue-3/remote_readback_six_runs.json`（记录回读时间 `2026-11-17 11:29:38 UTC`）；该快照覆盖此前六项完成，并已包含当时的阶段回传页。更早五项／报告工具快照仍由 `remote_readback_five_runs.json` 和 `remote_readback_reporting_tools.json` 保留。报告提交不同于正式执行 `c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0` 和架构提交 `24a074827142b07f5736f021a8289a01406a12d6`。

本次 22:22 七项完成快照及新增审计附录待主执行者纳入下一次证据提交；新的 evidence_snapshot_commit／PR head 在推送并逐项回读后另记，不能把先前六项快照称为已核验本次七项结果。最终交付仍待剩余阶段完成或达到停止条件，再以完整 delivery_commit 另行回传。后续研究建议保持 proposed，不自动增加基线、折或 seed。
