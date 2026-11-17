# Issue #3 执行回传（进行中：中文四格与英文 A 完成）

角色：Codex 执行者。Issue #3／task_revision 1／attempt_id issue-3。交付状态为 **进行中阶段快照，正式训练 5/8**；这不是本轮最终执行回传。

整理时间：2026-11-17T15:47:52+08:00。本页采用的结果证据时间为 `2026-11-17T15:45:41.275178+08:00`；状态证据时间为 `2026-11-17T15:45:43.160442+08:00`，其中进程观察时间为 `2026-11-17T15:45:41.275178+08:00`。以下计数固定于该快照，不代表读取本页时的实时进度。

## 实际完成范围

独立 worktree 为 `D:/course_files/mentor_group/graduate_paper/cirm-issue-3`，分支为 `codex/issue-3-dual-conditional`。已实现 A/B/C/D 四种方法、有限运行器、源域诊断和统一目标评价门禁。

历史验证记录为 41 项 CPU 用例通过、28 项 split／encoder 哈希匹配及真实源域 tokenizer 覆盖通过；本次文档整理没有重新运行这些测试。八项 CUDA BF16 encoder／FP32 下游 smoke 均已通过，每项 20 步，累计预算 189.4277 秒，重载源预测差值均为 0。正式训练由公共未训练初始化重置，不沿用 smoke 权重。

13:28 阶段快照已记录 Weibo21 disasters 的 A/B/C/D 全部正式完成，合计 47 个逻辑训练轮、9400 次优化器更新，恢复均为 0；该历史节点保留于 JOURNAL。截至本次 15:45 快照，En-3 covid A 也已正式完成，固定矩阵为 5/8；英文 B 的训练进程已被观察为运行中，C/D 尚未执行。真实 best 机制诊断 **0/8**，统一目标评价 **0/8**，目标成绩仍为空。继续按原固定清单执行，不按当前源成绩删选候选。

旧队列最初占用 GPU，曾记录 waiting_for_resource。用户随后表示已自行停止旧进程、释放 GPU；12:30+08:00 只读核验后继续 smoke 和正式训练。Codex 未终止旧任务，未自动重启旧基线，原工作树与检查点保留。

## 执行与输入身份

- base_commit：`c483208d46bef1f2e6d46e8f4fa29020b446d766`。
- 架构实现／CPU 与 smoke 源码快照：`24a074827142b07f5736f021a8289a01406a12d6`。
- 正式 execution_code_ref：`c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`，来自锁定计划及实际运行 manifest。架构标签与正式执行身份分开记录。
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

## 英文 A 源验证成绩与选择位置

En-3 covid A 单独报告，不与中文四格合并排名。其源验证域等权 Macro-F1 为 **81.9542%**，源验证 BCE 为 0.306584；best 为第 **2 轮／1020 步**，实际训练完成 **7 轮／3570 步**，连续 5 轮未改善后停止。恢复次数为 0，best 重载源预测最大绝对差为 0。B/C/D 尚未完成，英文四格比较目前不足。

英文 A best 的 SHA-256 为 `6663d0d55aebc2c50ef0e5a71406ea9de3beedc486610167c9135f39baedbfe2`，本地保留位置为 `outputs/issue-3/issue-3_en3_covid_A_s2021_r01/best.pt`（相对本独立工作树）。该 hash 已由资产记录核对，未上传权重。

16:31 的只读审计补充追溯了每个 best 对应的最后一次已完成优化器更新。中文 A/B/C/D 此次更新的辅助损失系数 `s(t)` 均为 1；英文 A 为 **0.5（爬坡期）**。该数值仅描述产生所选权重的最后一次更新，不是整个训练期间的恒定系数或累计作用量；中文 A 也只是到第 3 轮最后一次更新才达到 1。最终比较须同时保留所选轮次、步数和辅助项阶段，不能把所有差异归于充分训练后的对抗目标。唯一匹配依据为 `source_result_audit.json` 中的学习曲线记录与训练日志 `retry_id + step`；五个完成项各 20 条检查通过，未完成项不作推断。

源证据为 `reports/issue-3/normalized_results.json`、各运行 `metrics_source_val.json`、`predictions_source_val.jsonl`、`learning_curve.jsonl` 和 `run_manifest.json`。`source_result_audit.json` 在 15:45 对五个已完成运行的身份、选模位置、预测重算指标及保留权重摘要进行了只读 CPU 审计，五项通过；它未读取目标文本／成绩、未拟合探针、未加载权重做前向。

源验证差异尚不能回答内容表示是否减少专家可读域信息，也不能代表目标域泛化。best 条件领域探针、MLP 挑战、专家干预与统一目标评价仍未执行，不预判 D 获胜。后续四格分析必须保留容量净增 1,082,623 参数、单 seed、已观察目标的探索性质；不报告跨 seed SD，不给专家贴语义名称。

## 资产、预算与未完成项

中文四项及英文 A 共五项 best 均已实际重载验证，并在 `asset_status.json` 中逐项核对本地路径和 SHA-256，状态为 `retained_local`、`backed_up=false`。其本轮 last／optimizer 仅在 best 验证后按既定策略清理。英文 B 尚在运行，其 last／best 情况以其后续带时间记录为准，本页不把尚未完成的权重记作最终 best。旧资产保护沿用 `preservation_check.json` 的独立时点记录，未将源码上传等同于权重备份。

15:45 状态快照的保守累计预算为 11397.8580 秒（含已闭合阶段和活动阶段只读估计，不是纯 GPU kernel 时间）；本轮新增资产约 2.164 GiB，磁盘空闲约 84.470 GiB。上限仍为 8 项正式配置、48 GPU 小时、20 GiB 新资产、25 GiB 空闲底线及每项一次恢复；其中 2 小时预留收尾，46 小时停止优化器工作。没有发生额外配置、seed 或折的扩展。

未完成项是英文 B/C/D 三项正式训练、八项 best 机制诊断、统一目标评价、最终结果分析与归档回执；当前不是失败或最终 partial 结论，原授权范围内继续推进。

## 归档、默认项与远端发布状态

四版本方法和配置位于 `CIRM-FND/variants/<variant_id>/`，登记见 `registry.yaml`。四个 `arch/<variant_id>-r1` 标签均保持指向架构实现提交 `24a074827142b07f5736f021a8289a01406a12d6`，此前已通过 GitHub refs 回读；依项目约定不移动，不声称平台标签保护。数据原文、预训练权重、checkpoint 和表示缓存不上传 GitHub。

继续通过主要 [Draft PR #4](https://github.com/MrLi258/CIRM-FND/pull/4) 交付；champion／旧默认入口未变，不自动合并。本次是待发布的阶段证据整理，不能仅因本地文件已生成就称已远端回传。阶段 evidence_snapshot_commit／PR head／delivery_commit 由主执行者推送并逐项远端回读后记录；最终执行回传将在剩余工作完成或达到停止条件后另行给出。后续研究建议保持 proposed，不自动增加基线、折或 seed。
