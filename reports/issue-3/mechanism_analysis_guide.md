# Issue #3 最终机制分析提纲与字段对照

**文档性质：分析提纲，不是真实实验结果，也不是新的实验协议。** 本文依据已冻结的 `probe_protocol.json`、`cirm_attempts/analysis.py`、`cirm_attempts/diagnostics.py` 及独立审计、报告、绘图脚本整理；没有读取目标数据、拟合探针或执行模型。实际结论必须在流程终态后，用保存结果和通过的审计填入。本文不改变固定八项、停止规则、工程门槛或执行引用 `c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`。

## 1. 最终叙述顺序与证据资格

1. 先区分实现检查、正式训练、源域机制诊断和目标性能。CPU/smoke 通过不等于机制成立；`diagnostics_complete.json` 存在不等于全部探针拟合成功。
2. 每个运行只使用源验证选定的 best。核对运行 ID、variant、配置、冻结代码、best 字节重哈希、缓存身份、协议锁和固定样本身份；不要用 last、最后 live 批或另一 checkpoint 替代。
3. 报告完整计划槽位、实际可评估槽位、失败与无定义；再解释分数。`diagnostics_result_audit.json` 的 `audit_status=passed` 仅表示保存证据一致，合法 unavailable 仍可能存在。
4. 对 Weibo21/disasters 和 En3/covid 分别写四格与机制结论；不合并两种语言的分数，不虚构跨 seed SD 或显著性。
5. 目标性能在锁定评价后单独报告；不得用目标分数改机制门槛、选择表示、epoch、阈值或决定重拟合。最终目标指标还需独立目标审计核对；绘图脚本当前并不读取 `target_result_audit.json`，因此“图已生成”不能代替目标指标审计通过。

最终审计门禁以 console/workflow 终态和无 active ledger 为准。若明确预算停止留下历史 `running/failed`，仅在既有终态预算证据组合成立时按 `budget_ended_historical_incomplete` 解释；不得把陈旧状态当正在运行，也不得把普通运行中状态当合法 partial。

## 2. 必须完整保留的探针矩阵

所有正式 best 的线性领域探针均覆盖 `all`、`y=0`（真新闻）、`y=1`（假新闻）；以下共 17 个表示必须逐一保留。

| 表示组 | 精确字段 | 表示数 | 阅读目的与边界 |
|---|---|---:|---|
| 池化与 token 摘要 | `c`, `u`, `hc_summary` | 3 | `hc_summary` 为 Hc 的 masked mean 与 masked max 拼接；摘要不是完整 token 信息的穷尽检验。 |
| 各专家表示 | `e_0`, `e_1`, `e_2`, `e_3`, `e_4` | 5 | 逐专家报告可读领域信息；不把专家命名为新闻领域或推理能力。 |
| 拼接与混合 | `e_concat`, `z` | 2 | 预声明主筛选位置；拼接是五专家输出，z 是门控混合表示。 |
| 路由 | `g` | 1 | 检查门控中可读域信息；不等同语义分工。 |
| 专家预测 | `expert_logit_0`, `expert_logit_1`, `expert_logit_2`, `expert_logit_3`, `expert_logit_4` | 5 | 各专家经共享真假头产生的 logit。 |
| 最终预测 | `final_logit` | 1 | 检查最终输出中的领域可辨信息；不将真假类别与领域的总体关联直接解释为额外泄漏。 |

线性计划为每 best `17×3=51` 槽，八项共 **408** 槽。固定 MLP 仅在 A/D 的 `c`、`e_concat`、`z` 上覆盖三个条件，每个适用 best `3×3=9` 槽，四项共 **36** 槽；全计划 **444**。每折 204 个线性槽加 18 个 MLP 槽。A/D 每 best 总计 60，B/C 每 best 51。未声明位置没有 MLP 是设计事实，不计作缺失拟合。

每行保留 `kind`, `representation`, `condition`, `status`, `balanced_accuracy`, `domain_recall`, `effective_domains`, `chance_reference`, `counts`, `n_fit`, `n_tune`, `n_val`，以及实际 `reason`、`missing`、`warnings`、`iterations` 或 MLP 的 `epochs`, `best_epoch`, `best_tune_ce`, `tune_ce_history`。复杂结构以每运行 `diagnostics/probe_results.json` 为准，不从 CSV 的字符串表示猜测计数。

样本规则是各 `(d,y)` 确定性选取不超过 128 条，各方法同 ID，固定划分 probe_fit/probe_tune。标准化和探针参数只在 probe_fit 拟合；MLP 选轮仅用 probe_tune；source_val 是最终探针检验集，且它此前已经参与 CIRM 选模。领域 BA 是预期源域召回率等权平均，机会参考使用保存行中的 `1/D`；缺少预期域不能悄悄缩小 D 来报告。

## 3. 每折 D 对 A 的预声明工程判据

对同一折、同一表示 r 和探针种类 k，只有 A 与 D 的 `y=0`、`y=1` 四行全部 `status=ok`，域集合/身份一致，才能计算：

`conditional_BA(m,r,k) = (BA(m,r,k,y=0) + BA(m,r,k,y=1)) / 2`

`drop_pp(r,k) = 100 × [conditional_BA(A,r,k) − conditional_BA(D,r,k)]`

`source_delta_pp = 100 × [source_domain_macro_f1(D) − source_domain_macro_f1(A)]`

这是真假两类等权平均，不按样本数加权，也不以 `all` 行代替。报告均值时仍并列两类原值；一类下降、另一类上升的现象不能被均值隐藏。

| 检查 | 冻结实现的精确含义 |
|---|---|
| 主表示 | `e_concat` **或** `z`；两者全部报告，明确 OR 筛选具有探索性质。`c` 的 MLP 是重要辅助证据，但不能替代主表示。 |
| 线性下降 | 至少一个主表示 `drop_pp(linear) >= 3`。0.03 是概率尺度的差，即 3 个百分点。 |
| 源任务保留 | `source_delta_pp >= -1`；口径是源验证**域等权** Macro-F1，不是样本整体 Macro-F1，也不是目标 Macro-F1。 |
| A 基线可解释 | 对所用表示，A 的条件均值必须高于保存的 chance + 0.03。`<=` 该边界记 near-chance。冻结 screen 对 linear 和 MLP 都执行此检查；不能从近机会水平的 A 强判改善。 |
| MLP 挑战 | 同一主表示的 A/D 固定 MLP 两类均可评估，且 `drop_pp(mlp) >= 0`。相等仅是方向相容，不是 MLP 已证实减少；负值与线性结论相冲突。MLP 不另加 3pp 门槛。 |
| 不确定项 | 缺组、拟合失败、中断、缺失、基线 near-chance 或不可评估的 MLP，均不能当作门槛通过。保留原因。 |

`mechanism_screen.json` 按折输出 `source_domain_macro_f1_D_minus_A`、`task_retained`、各表示/种类的 `A`, `D`, `drop_A_minus_D`, `baseline_near_chance`, `passes_drop`，并保留原始 `per_class`。摘要状态为：

- `exploratory_support`：至少一个主表示满足上述实现条件；仅支持所测表示与固定探针范围内的探索性解释。
- `task_retention_failed`：源任务损失超过 1pp，不算机制成功，即便域探针下降。
- `not_supported`：存在足够可评估的主表示，但工程下降或 MLP 相容条件未满足。
- `inconclusive`：缺少充分可解释的证据，例如缺组、基线 near-chance、MLP 不可评估。没有真实 probe 时生成的该状态表示“尚无诊断证据”，不是负机制结果。

该门槛不是显著性检验或独立性证明。高 probe 分数说明固定探针能够读出领域信息；低分也可能受容量、优化、样本和摘要损失影响。独立双映射相对 mask 增加参数，容量/优化解释必须保留。两个折可得到不同结论，不能强行概括为 D 普遍胜出。

## 4. 四格任务结果与机制联系

A=`cirm_mask_uncond_v1`，B=`cirm_dual_uncond_v1`，C=`cirm_mask_cond_v1`，D=`cirm_dual_cond_v1`。每折完整报告 A/B/C/D 的源域等权 Macro-F1；目标评价完成后另列 Macro-F1、AUROC、accuracy、真新闻误报率、假新闻召回率、预测假新闻比例。

`four_cell_contrasts.csv` 已提供 B−A、C−A、D−B、D−C、D−B−C+A，`difference_pp` 为百分点；有缺格时 `status=unavailable` 并保留 `missing_cells`。机制主判据的 D−A 来源是 screen，与这些四格差分口径分开。

| 最终观测组合 | 可写入结果分析的解释 |
|---|---|
| 任务保留，主表示条件 BA 下降达门槛，MLP 相容 | 所测范围内有探索性支持；仍不证明领域独立、因果解耦或跨 seed 稳定。 |
| 任务性能升、领域 probe 未下降 | 性能改善与预期机制尚未建立联系；容量和优化解释仍成立。 |
| 域 probe 下降但源任务明显损失 | 抑制可读域信息与保留真假任务发生冲突。 |
| c 下降但 e_concat/z 仍高 | 池化处变化没有充分覆盖专家可读信息；作为观察和后续问题，不即时扩模型。 |
| 线性下降但 MLP 上升 | 弱线性探针可能漏掉信息，不能以线性单项宣布成功。 |
| B 或 C 优于 D | 保留负结果；不能预设双映射与条件化组合一定最好。 |
| 仅一类下降，或两个折方向不同 | 完整列出类别/折差异，不只报告平均或胜出表示。 |

源任务判据采用正式选定 best 保存的 `run_manifest.source_metrics`。缓存诊断也保存 `diagnostics/source_metrics.json`；审计的 `source_metric_delta_diagnostic_minus_selected_evaluation` 显示二者差值。分组执行等可能造成细微差别，应按实际证据解释，不把诊断重算的更有利分数替换正式选模结果。

## 5. 专家、路由和离线消融

每个正式 best 在 source_val 上有 14 个干预行：`actual`、`equal_weight`、`top_1`、`single_0`…`single_4`、`remove_0`…`remove_4`、`oracle_min_bce_uses_true_y`。全八项应有 **112 行**；每 best 五专家的两两组合共 10 行，全矩阵 **80 行**。这是保存 best/cache 上的离线干预，不是新增训练或目标模型成绩。

| 证据 | 必须阅读的字段与解释 |
|---|---|
| 干预任务效果 | `macro_f1`, `domain_macro_f1`, `auroc`, `accuracy`, `bce`, `real_false_positive_rate`, `fake_recall`, `predicted_fake_ratio`；以同一缓存的 `actual` 为参照，必要时由保存值计算差，标明推导。 |
| 干预输出变化 | `mean_abs_logit_distance`, `max_abs_logit_distance`, `prediction_disagreement`, `logit_correlation`；小距离/高相关不能单独推出任务等价。 |
| 误差重叠 | `error_overlap_fraction` 是共同错误占全样本比例；`error_jaccard` 是共同错误/错误并集，分母不同，不能混称。 |
| 专家两两关系 | `expert_pairs.csv` 的 `expert_i`, `expert_j`, `logit_correlation`, `mean_abs_logit_distance`, `error_overlap_fraction`, `error_jaccard`。该表没有逐对 `prediction_disagreement` 或 `max_abs_logit_distance` 字段，不补造。 |
| 路由 | 每运行 `diagnostics/routing_diagnostics.json` 的 `mean_gate`, `top1_fraction`, `mean_entropy`；向量按专家 0…4 对齐，总体均衡不证明单样本等权，也不证明语义专长。 |
| 移除专家 | 移除后重新归一化剩余门控；剩余质量过小会合法 unavailable，并保存 `zero residual gate mass`，不能填成 0 分。 |
| Oracle | `uses_true_y_to_route=true`，按逐样本最小 BCE 选专家；是使用真实标签的潜在互补性诊断，不可部署。不能把它称为所有 Macro-F1 等指标的严格最优上界或正式性能。 |

logit 常量或方差过小会令相关性无定义；两个输出均无错误会使错误 Jaccard 的并集为零而无定义。`null`/CSV 空值必须保留并解释，不能当相关性 0、Jaccard 0 或计算失败。相关干预仍可有合法任务分数。通用真假判别专家的设计意图保持不变，不按领域或臆测的逻辑能力贴标签。

## 6. 审计、汇总与图表字段对照

下表路径均相对 `reports/issue-3/`；`<run>` 为固定运行 ID。

| 要回答的问题 | 原始保存证据 | 报告/审计对应字段 | 图表覆盖与边界 |
|---|---|---|---|
| best/代码身份是否一致 | `<run>/run_manifest.json`，best 文件，诊断锁/缓存摘要 | `diagnostics_result_audit.runs[].best_sha256_rehashed`, `eligible_for_diagnostics`；`normalized_results.records[].checkpoint_sha256`, `execution_code_ref` | 图按源审计及诊断审计交叉核对 best；图生成不是新增实测。 |
| 全部线性和 MLP 槽位是否交代 | `<run>/diagnostics/probe_fit_records/*.json` 与 `probe_results.json` | 审计 `planned_probe_slots`, `eligible_probe_slots`, `slot_classification_counts`；每 run `probe_audit.slots`、`extra_slots` | 现有图不展示全 17 表示。全矩阵清单和文字分析必须保留。 |
| BA、样本数与原因 | `<run>/diagnostics/probe_results.json:results` | `normalized_results.probe_by_run[run]`；汇总 `probe_results.csv` | `conditional_domain_probes.png/pdf` 仅画 A/D 的 e_concat、z，两类×linear/MLP，使用保存 `chance_reference`。 |
| 每折工程门槛 | 源 manifest + A/D probe 行 | `mechanism_screen.json`、`mechanism_review.md` | 图显示原始分数，不自动判定完整 screen；图上的低 BA 不证明独立。 |
| 四格任务与差分 | 源 manifest，锁定后 target_result | `paired_results.csv`、`normalized_results.records`、`four_cell_contrasts.csv` | `task_macro_f1.png/pdf` 区分 source domain-equal 与 target Macro-F1，单 seed 无误差棒。 |
| 干预/专家对是否齐全 | `<run>/diagnostics/expert_diagnostics.csv`, `expert_pairs.csv` | 同名汇总 CSV；审计 `observed_expert_rows`, `observed_expert_pair_rows`、每 run `expert_audit` | 现有图不画专家与消融，应在文本/表格中报告。 |
| 路由是否有证据 | `<run>/diagnostics/routing_diagnostics.json` | 审计检查和每运行原始 JSON | reporter 没有汇总路由表，不能从 summary CSV 推断路由。 |
| 未定义与缺失是否正确保留 | 原始 result/reason/fit claim | `expert_audit.mathematically_undefined_fields_or_interventions`、probe 槽位分类 | `plot_manifest*.json:unavailable` 保留原因，图显示 N/A；不是 0。 |
| 阶段是否真正完成 | workflow、ledger、完成标记 | `attempt_status.stages[]` 和顶层 `diagnostics_completed`；审计 `terminal_gate_passed`, `errors` | plot 默认要求八项完整；合法终态 partial 需显式选项并标注 PARTIAL，不能绕过失败审计。 |
| 目标一次性/身份与数值 | target lock、started/result、ledger，保存预测 | 诊断审计 `target_session_intervals` 与目标身份；目标审计 `passed_target_runs`, `recomputed_target_metrics` | plot 只依赖源/诊断结构审计，不自动消费独立目标指标审计。 |

`plot_manifest.json`（partial 时为 `plot_manifest_partial.json`）同时保存输入哈希、图文件哈希和实际绘制的点；引用图时链接清单。`probe_results.csv` 是全矩阵汇总，图仅是其中的选定展示；不能把图的 32 个核心条件点说成全部 444 个槽位。

## 7. 槽位计数与最终回传检查

用审计的互斥分类逐槽计数，不能把 completion marker 当成完成拟合数：

| 槽位分类 | 最终表述 |
|---|---|
| `ok` | 有保存可评估结果；仍需单列 warning/迭代触顶标记。 |
| `missing_groups_no_fit` | 缺所需域/类别组，没有进行该槽拟合；不是失败后的 0 分。 |
| `fit_pipeline_failed` | 已记录的拟合/处理异常导致 unavailable；保留具体 reason。 |
| `interrupted_claim` | 已持久化 claim，但未保存完成；最终不可评估，不允许自动重拟合。 |
| `not_eligible_no_completed_best` | 正式运行未完成，因此不能以未选定权重补诊断。 |
| `missing_fit_record`, `duplicate_or_conflicting_records`, `invalid_fit_state` | 证据缺失或冲突，需报告审计问题，不能静默选择一个或填补。 |

`overlapping_flags_not_additional_slots` 的 `linear:with_warning`、`linear:warning_message_count`、`linear:linear_iteration_cap_reached` 是重叠标记/警告条数，不要加到 408/36 的分母里，也不要与失败数相加冒充互斥类别。`diagnostics_complete.probe_rows`、`probe_ok`、`probe_unavailable` 应与明细一致，unavailable 与某些结构错误必须区分。

最终正文每折至少给出：A/B/C/D 任务结果与缺项；完整 probe 表链接；e_concat/z 的 A/D 两类 linear/MLP、等权条件均值、机会参考、差值及源任务差；冻结 screen 状态和支持/反驳/不足原因；专家/路由/消融主要观察及无定义项；所有拟合异常/中断/警告数量。结论须写“在本折、固定探针和单 seed 的所测范围内”，并保留 source_val 参与选模、目标曾被历史研究观察、模型容量和优化等限制。

归档时还要区分 `selected_best_epoch` 与 `completed_training_epochs`，区分训练会话吞吐与总预算时间；总预算包含 smoke、训练、诊断、目标评价以及会话中的 CPU/IO，不能写成纯 GPU kernel 时间。完成研究尝试不以性能提升或机制获得支持为条件，也不触发默认模型/champion 修改或自动合并。
