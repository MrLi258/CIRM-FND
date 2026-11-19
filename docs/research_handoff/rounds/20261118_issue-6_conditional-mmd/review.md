# PR #7 第一次科学评审

以下为 GitHub COMMENT 评审全文。已回读评审及其证据身份。[原评审](https://github.com/MrLi258/CIRM-FND/pull/7#pullrequestreview-5968480273)

[ChatGPT 研究评审]

Issue #6 / task_revision 1 / attempt_id `issue-6`。审阅日期：2026-11-19（Asia/Shanghai）。

## 结论：需要修订报告呈现；保留已冻结的数值与判定

中文 R3 相对 R0 的 `exploratory_support` 按预声明规则成立，但只支持有限的源表示机制筛选；同一折目标 Macro-F1 和 AUROC 下降，不能据此宣称目标泛化改善、MMD 替换 GRL 成功或默认晋升。英文三项 `inconclusive` 都有冻结契约依据，但其中的确定性负结果必须与测量资格不足分开解释。

本次发现的必须修订项是逐槽收敛星号和英文判定的解释。未发现需要否决本轮运行、重训或追加探针才能处理的实质问题。有限尝试的计算与负结果具有研究归档价值；最终报告呈现需完成下列修订。默认晋升仍为 `not_in_scope`。

## 评审身份与访问范围

- 冻结契约：[`4ece8b6068bd1d6127cfbae1edca2c8b34f8fba4` / task_contract.md](https://github.com/MrLi258/CIRM-FND/blob/4ece8b6068bd1d6127cfbae1edca2c8b34f8fba4/reports/issue-6/task_contract.md)，先读契约，再读结果。
- 科学证据快照：`db7e037ff9a5ee25221e9ce0808f077cb6e0174c`，本评审的全部数值以此为准。
- `reviewed_head_sha`：`656eeff3ade3d056dc51fe4a9815d34aeab2712b`。已核对该 head 相对证据快照只在 `delivery.md` 补充 2 行发布定位，没有改变代码、契约或科学结果。契约 Git blob 与冻结版本相同。
- 实际训练源码：`5149c196545cdde4729bc75669444a07c4fad653`；实际后处理源码：`7d0e6236272118c5c097b2876d3f49b795daf963`。训练状态 I/O 恢复和 CPU 归档修复另有来源，不能用证据提交代替实际执行身份。
- 已读取最新 AGENTS、研究协作和执行约定、Issue 正文与全部 5 条回执、PR 当前说明；核对了报告、机器结果、480 个探针槽、关键拟合曲线、保存预测、MMD/判定/报告实现、运行 manifests、选模日志、恢复和预算记录、版本索引。
- 访问边界：只读远端固定文件，对保存结果做数值复核；未访问用户本机原始新闻、权重、表示缓存或实时进程，没有新训练、探针拟合或模型前向。本条评审发布不代表合并或新增研究授权。

## 1. 中文：机制筛选通过与目标降分分别支持什么

### 1.1 R3 相对 R0 确实通过冻结的源机制筛选

下表是 R0−R3 的下降量，单位均为**百分点（pp）**。域 BA 先对预期源域等权，再对真假两类等权。

| 表示 | 线性条件域 BA 下降 | MLP 条件域 BA 下降 | 任务 probe F1 下降 | 任务 probe AUROC 下降 |
|---|---:|---:|---:|---:|
| c | 3.1655 | 2.0566 | 0.6276 | 0.0801 |
| e_all | 11.5481 | 12.4922 | 0.6299 | 0.1373 |
| z | 24.5167 | 20.1282 | 0.7334 | 0.0398 |

正式源域等权 Macro-F1 只下降 0.1554pp。必要中文探针均达到操作性收敛；R3 至选中 best 第 275 步共有 250 个辅助活跃步，真假两类有效配对步率均为 100%，各自全部 28 个域对均出现。因此三处线性 ≥3pp、MLP 同向、源任务下降 ≤1pp 及覆盖条件确实同时满足。[机器结果](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/final/results.json) · [逐槽探针](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/postprocess/probes/results.jsonl) · [R3 实际步记录](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/issue-6_weibo21_disasters_R3_s2021_r01/steps.jsonl)

这一结果支持的措辞是：**在本折、seed2021、所测源表示和有限探针族中，R3 相对无内容对齐的 R0 降低了类别条件领域可读性，同时通过预先规定的源任务保留筛选。**

边界必须保留：

- c 仅高于 3pp 门槛 **0.1655pp**，属于边缘通过；工程门槛不是统计显著性或稳健性证明。
- R3 的 c/e_all/z 线性条件 BA 仍为 0.7751/0.6466/0.4365，均明显高于机会值 0.125；不能说领域信息已经消失、所有 Hc 已统计独立或专家形成了语义分工。
- 真正检验“替换 GRL”的 R2 相对 R1，c 线性 BA 只下降 **1.0601pp**，判 `not_supported` 正确。
- R3 相对 R2 虽改善 e_all/z，c 的线性/MLP BA 却反升 **1.2205/1.9597pp**，超过 1pp 护栏，判 `not_supported` 正确；而且此比较同时把 c 对齐权重降至三分之一。不能用 R3−R0 的通过替代上述两个比较。

上述限定已能从[逐折报告](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/final/report.md)和机器结果核实，应在报告结论段集中表述。

### 1.2 目标下降是独立的、已复核的负结果

对保存的中文 R0/R3 各 749 条预测核对 sample_id、标签与固定 0.5 阈值，并重新计算 Macro-F1 和连续 logit AUROC，结果与归档一致：

| 目标指标 | R0 | R3 | R3−R0 |
|---|---:|---:|---:|
| Macro-F1 | 0.8167023 | 0.7835260 | **−3.3176pp** |
| AUROC | 0.9324253 | 0.9247901 | **−0.7635pp** |
| 准确率 | 0.8544726 | 0.8157543 | −3.8718pp |
| 真新闻误报率 | 0.1666667 | 0.1055556 | −6.1111pp |
| 假新闻召回率 | 0.8611599 | 0.7908612 | −7.0299pp |

混淆矩阵从 `[[150,30],[79,490]]` 变成 `[[161,19],[119,450]]`：少 11 个真新闻误报，却多 40 个假新闻漏报，净少 29 个正确分类。[R0 保存预测](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/issue-6_weibo21_disasters_R0_s2021_r01/predictions_target_test.jsonl) · [R3 保存预测](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/issue-6_weibo21_disasters_R3_s2021_r01/predictions_target_test.jsonl)

这支持“本次锁定目标评价中 R3 的目标性能更差”，不支持“泛化改善”。AUROC 也下降，不能将其描述成纯阈值取舍且排序能力没有损失。源任务 probe 保留是已有源表示上另外拟合分类器的结果，并不保证原任务头迁移到目标域后保持性能。

两项结果不矛盾：冻结契约把目标指标作为独立报告项，没有把它加入源机制通过门；不能因目标降分事后撤销正确的源筛选标签，也不能因源筛选通过淡化目标负结果。单 seed、source_val 被选模和诊断复用、目标已有历史观测，均限制稳定性与因果归因。现有证据不能直接确定目标下降究竟由哪些表示、权重或优化变化导致。

## 2. 英文：三个 inconclusive 是否符合预声明

**标签可以保留，但解释必须分层。** 契约 §7.2 明确必要槽未收敛即 `inconclusive`；§8 明确 MLP 下降量 Δ<0 记为 `inconclusive`，没有要求“线性先下降”。判定代码先处理缺失/未收敛/挑战，再处理任务保留和域门槛失败。契约没有完整列出这些原因同时存在时的互斥优先级，因此不应把实现中的全部排序说成契约唯一规定，也不应看过结果后重排规则。[冻结契约 §7–8](https://github.com/MrLi258/CIRM-FND/blob/4ece8b6068bd1d6127cfbae1edca2c8b34f8fba4/reports/issue-6/task_contract.md) · [archive_screen.py](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/issue6_post/archive_screen.py)

| 比较 | inconclusive 的直接依据 | 同时已确定的结果 |
|---|---|---|
| R2 相对 R1 | c 的 MLP 下降量为 −3.3330pp，触发冻结负 Δ 规则；关键槽均收敛 | c 线性下降量也为 −5.7725pp，即两种探针**一致反升**。任务保留通过，但“降低 c 领域可读性”未获本次观测支持；并非两个探针彼此矛盾 |
| R3 相对 R2 | R3 的 z/y1 MLP 触 200 epoch，未达预声明 patience 平台停止 | z 线性仅下降 0.0197pp，未到 3pp；正式源 F1 下降 1.3356pp，c 任务 probe F1/AUROC 下降 2.2532/1.1248pp，**任务保留明确失败** |
| R3 相对 R0 | R0 c/y0 和 R3 z/y1 MLP 未达预声明收敛 | c/e_all/z 线性分别仅下降 2.7465/2.3649/1.3849pp，全部不到 3pp；正式源 F1 下降 2.3831pp，c/e_all 任务 F1 下降 2.5582/2.0462pp，**任务保留明确失败** |

数据来自[机器结果及全部失败原因](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/final/results.json)与[480 槽原始记录](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/postprocess/probes/results.jsonl)；逐槽重新聚合的条件 BA 与机器结果一致。

因此，后两项应同时表达“完整机制测量资格不足”和“已确认的任务门/线性门失败”。当前 report 明细已经列出这些失败，应保留并提升到摘要。即使不考虑两个未收敛 MLP，本轮保存的其他失败也阻止正向筛选，不能暗示只需补足这两个槽便可转为支持。

实际未收敛仅以下 2 个，均是可评价的有限结果，不是缺组或超时：

| 槽位 | 停止原因 | epoch / best epoch |
|---|---|---:|
| `en3_covid__R0__mlp_domain__c__y0` | epoch_limit，未触 patience15 | 200 / 200 |
| `en3_covid__R3__mlp_domain__z__y1` | epoch_limit，未触 patience15 | 200 / 198 |

完整曲线及 strict-best/patience 记录吻合：[R0 c/y0](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/postprocess/probes/issue-6_en3_covid_R0_s2021_r01/slots/en3_covid__R0__mlp_domain__c__y0/epochs.json) · [R3 z/y1](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/postprocess/probes/issue-6_en3_covid_R3_s2021_r01/slots/en3_covid__R3__mlp_domain__z__y1/epochs.json)。

## 3. 必须修订与建议修订

### R-1 / P2：按单槽资格修正星号，区分 completed 与 converged

[archive_report.py 第 56–59 行](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/issue6_post/archive_report.py#L56-L59)把整个 y0/y1 条件对的 `usable` 同时用于 y0、y1、条件均值三列。由此[英文表第 145、156 行](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/final/report.md#L141-L156)把实际已收敛的 **R0 c/y1** 和 **R3 z/y0** 也标了星号，与“带星号的探针有缺组、未评估或未操作性收敛”的脚注不一致。

最小修复：y0/y1 按各自 `evaluable && converged` 标记；条件均值按两槽共同资格标记。保留真正不合格两槽及两个条件均值的星号。报告明确写 **480 完成、480 可评价、478 操作性收敛、2 个 MLP 触上限**。R0 c/y1 实际 patience 停于 18 epoch，R3 z/y0 停于 54 epoch。原始 BA、曲线和总判定无需改变。

### R-2 / P2：解释英文“cross-probe conflict”并并列任务保留失败

[报告第 108 行](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/final/report.md#L106-L115)沿用契约标签 `cross-probe conflict`，但本比较线性、MLP 实际同向反升。保留原协议字段和 `inconclusive`，补充真实方向，不能继续把它当作两种探针意见相反的科学描述。

报告结论、PR 摘要和最终交接应说明：英文 R2−R1 两探针一致反向；R3−R2 与 R3−R0 除必要 MLP 未收敛外，已有明确任务保留失败和线性门槛失败。不要改冻结阈值或事后重标原状态，也不要为得到更好标签延长/重复拟合。

### R-3：补齐自包含的研究结论与最终账本定位

在报告结论中合并说明中文“源机制有限支持、目标 F1/AUROC 下降、相邻两比较未获支持”，避免把唯一的 `exploratory_support` 当作整个替换方案成功。

建议附“最终关闭补充”，引用训练 I/O 修复 `cc5141680f050e0958589099e584fc839a23a1fd`、CPU 归档修复 `43ac3cfc42942e0fa494fb7634dcd58bb7fd1be5` 和最终闭合账本，说明 report 原 CPU 数是归档退出前快照。Issue/PR 的旧 ready/尚未训练段落可加历史标记，保留原记录。这些属于呈现和定位修订，不是新的实验问题。

## 4. 执行与归档的独立结论

核对的远端记录支持：7 项新训练加英文 R1 旧 D 复用；中文 B256 补匹配 R1、英文 B32 配方匹配；每折 6 个预检候选、含校准计费分别约 65.11/218.32 秒；七份 epoch 日志选出的 best 和 patience5 与 manifests 一致，均不超过 20 epoch。中文 R1 使用一次同科学配置恢复，CPU 归档修复没有追加训练/探针/目标前向。

GPU 账本加总 **35,223.33 秒（9.7843 小时）**；闭合 CPU **1,044.08 秒**，另保守登记交付回读 10 秒，合计 **1,054.08 秒**；新增资产记录峰值 **6.18 GiB**，均在本轮预算内。启动、交还、再接手和恢复有固定回执。这里确认的是已保存代码和记录的内部一致性，不是重新认证本机实时资源或终端存活。[训练 GPU 账本](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/postprocess/training_gpu_ledger.json) · [完整闭合账本](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/postprocess/phase_ledger.json) · [最终交付定位](https://github.com/MrLi258/CIRM-FND/blob/656eeff3ade3d056dc51fe4a9815d34aeab2712b/docs/research_handoff/rounds/20261118_issue-6_conditional-mmd/delivery.md)

全部版本和失败应继续保留；8 个 best 登记为 `retained_local / backed_up=false`，GitHub 代码、预测和指标归档不等于权重已远端备份。[证据索引](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/reports/issue-6/final/evidence.json) · [版本索引](https://github.com/MrLi258/CIRM-FND/blob/db7e037ff9a5ee25221e9ce0808f077cb6e0174c/CIRM-FND/variants/registry.yaml)

## 5. 下一次交接

Codex 可在原任务范围内逐项响应 R-1/R-2/R-3，使用保存的 480 槽和既有结果修正报告生成/脚注/解释，以新提交保留本次冻结快照，做针对呈现风险的检查并远端读回。无需新训练、补 probe、重新目标前向或更改阈值；不扩折、seed、候选或预算。未来若改进状态设计，可预先把“测量资格、域门槛、任务保留”分栏，但不能追溯改变本轮契约。

归档判断：有限执行和负结果证据可接受；报告呈现修订后可完成本轮研究归档评审。机制判断：保留中文一个 `exploratory_support`、两个 `not_supported` 和英文三个有明确限定的 `inconclusive`。默认判断：`not_in_scope`。本评审使用 COMMENT，不合并 PR，不改默认。
