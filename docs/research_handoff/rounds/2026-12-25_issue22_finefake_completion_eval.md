# 2026-12-25 · Issue #22 · FineFake 六折统计归档

修订 1，M5。用户在训练结束后要求继续英文终评并只做留一域统计归档，由上级会话转述。沿用 [工程书](../../../reports/issue-22/task_contract.md) 和 [启动回执](../../../reports/issue-22/completion/launch_receipt.json)。保留 Draft PR #23、开放的 Issue #22 与原 champion。本轮不合并、不晋升、不新增实验。

## 主要观测

FineFake 六折共 15,283 条，split_seed=2021，B32。百分数均按目标域等权，主指标为 Macro-F1。2021 的 FT_ERM、A0、G1、V3_full 来自 #19。其余 36 项单种子运行与 36 项复核运行来自 #22。两条 zero 行只去掉源阈值偏移，不计作独立实验。

### 2021 · 六折域等权（%）

| 方法 | Macro-F1 | Accuracy | AUROC |
|---|---:|---:|---:|
| FT_ERM | 75.659 | 76.039 | 83.403 |
| EANN_Text | 76.174 | 76.397 | 82.328 |
| MDFEND | 75.990 | 76.097 | 83.662 |
| PlainMoE | 74.320 | 74.710 | 82.013 |
| VREx | 74.521 | 74.819 | 81.099 |
| GroupDRO | 76.035 | 76.286 | 82.070 |
| A0 | 76.599 | 76.733 | 84.401 |
| V3_debiased | 75.461 | 75.581 | 83.578 |
| V3_debiased_zero | 75.461 | 75.581 | 83.578 |
| G1 | 76.499 | 76.725 | 84.910 |
| V3_full | 75.517 | 75.634 | 83.772 |
| V3_full_zero | 75.405 | 75.549 | 83.772 |

### 三个训练种子（2021–2023）

| 单模型 | F1 均值 ± 样本 SD | Acc | AUROC | 另列集成 F1 |
|---|---:|---:|---:|---:|
| FT_ERM | 75.476 ± 0.317 | 75.681 ± 0.419 | 83.375 ± 0.035 | 75.921 |
| A0 | 76.328 ± 0.312 | 76.498 ± 0.299 | 84.443 ± 0.389 | 76.979 |
| G1 | 76.862 ± 0.486 | 77.141 ± 0.575 | 84.802 ± 0.402 | 77.292 |

### 单模型配对差（百分点）

| 左减右 | 指标 | 均值 ± SD | 折胜/平/负 | 折精确 p | 种子胜/平/负 |
|---|---:|---:|---:|---:|---:|
| A0-FT_ERM | macro_f1 | +0.852 ± 0.487 | 5/0/1 | 0.093750 | 3/0/0 |
| A0-FT_ERM | accuracy | +0.817 ± 0.512 | 4/1/1 | 0.125000 | 3/0/0 |
| A0-FT_ERM | auroc | +1.067 ± 0.417 | 5/0/1 | 0.062500 | 3/0/0 |
| G1-FT_ERM | macro_f1 | +1.386 ± 0.482 | 5/0/1 | 0.062500 | 3/0/0 |
| G1-FT_ERM | accuracy | +1.460 ± 0.691 | 6/0/0 | 0.031250 | 3/0/0 |
| G1-FT_ERM | auroc | +1.426 ± 0.373 | 6/0/0 | 0.031250 | 3/0/0 |
| G1-A0 | macro_f1 | +0.534 ± 0.796 | 4/0/2 | 0.156250 | 2/0/1 |
| G1-A0 | accuracy | +0.643 ± 0.874 | 4/0/2 | 0.125000 | 2/0/1 |
| G1-A0 | auroc | +0.359 ± 0.789 | 5/0/1 | 0.093750 | 2/0/1 |

V3_debiased 的 LOSO-Cal 门禁通过 0/6 折，最终非零偏移 0/6 折。主表按已锁定的源验证决策报告。目标最优阈值差只作事后诊断。

样本区间基于折内配对重采样 20,000 次，随机种子 2021。折级双侧检验枚举 64 种符号，种子级枚举 8 种，未作多重校正。训练集跨折重叠，已观察目标不能充当独立重复。不能将配方差异归因于单个组件，也不能从 effE 推断专家语义分工。

## 执行与核验

- 训练含预检 157877.58/194400 秒，72/72 完成，0 重试。71 项早停，entertainment 的 MDFEND 达到 16 轮上限。外部五基线未记录 C1–C4，保留学习曲线与停训原因。
- 后处理 1765.33/7200 秒。执行命令 python -m finefake_completion.eval_completion --after-user-resume。全部 72 份源拟合锁定后排他认领一次目标评测，逐项新鲜重载并逐行核对 source_val 通过后才生成目标预测。72 份 best.pt 留在本机，Git 仅保存哈希和轻量证据。
- 执行 f196b7e39696f95186aa9dec14258b9576742d49，封存计划 06c26f595ae3826e72f799d3ff3df3f7db6587e4，旧档快照 b2c2c20d719a4be676e59e386599cb20a6f8f52e。
- 计划 SHA-256 5be0f1c331408da5133041935242bfa9b0024393b61d973b04a29548586117c2，源锁 SHA-256 014b82b3b040c64d5d658490d49da13209222cf54826ad4ecdbe04b293863ea3。
- [完整双语索引、逐折矩阵、区间、造假类别与平台表](../../../reports/issue-22/completion/completion_summary.md)，[机器可读结果](../../../reports/issue-22/completion/lodo_archive_summary.json)，[CPU 复算脚本](../../../reports/issue-22/completion/summarize_completion.py)。
- [训练与终评账本](../../../reports/issue-22/completion/training_receipt.json)，[计划](../../../reports/issue-22/completion/run_plan.json)，[源锁](../../../reports/issue-22/completion/source_lock.json)，[目标锁](../../../reports/issue-22/completion/target_once.lock)，[封存评测器输出](../../../reports/issue-22/completion/completion_summary.json)，[版本登记](../../../CIRM-FND/variants/registry.yaml)。
- [#22 远端回执](https://github.com/MrLi258/CIRM-FND/issues/22) 记录交付提交与读回状态。本记录仅供审阅，未推进后续阶段。

## 双语留一域索引 · Bilingual LODO ledger

中文 Weibo21 · weibo21_lodo_v1 · 9 folds · 8,713 documents. 英文 FineFake · finefake_lodo_v1 · 6 folds · 15,283 documents. Both use text and independent encoder windows. Language, labels, encoder, topics and recipes differ. 两库分列，不合并样本或跨库排名。下表只对同一轨道的完整九折计算域等权均值。

Historical evidence snapshot on origin/main at b2c2c20d719a4be676e59e386599cb20a6f8f52e. The snapshot locates archived evidence. Each available execution SHA and run path is recorded in lodo_archive_summary.json → bilingual → rows → folds. Early full-text records have manifest identities and file hashes without an inferred execution commit. No historical checkpoints were loaded.

### Weibo21 · 完整九折 / complete nine-fold records (%)

| Track / stage | Cell | Seed | Batch × folds | F1 | Acc | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| finetune_fulltext_v1 | erm | 2021 | B32 × 1 + B128 × 8 | 84.517 | 86.004 | 93.496 |
| finetune_fulltext_v1 | textcnn | 2021 | B32 × 1 + B128 × 8 | 84.212 | 85.731 | 93.215 |
| finetune_fulltext_v1 | bigru | 2021 | B32 × 1 + B128 × 8 | 84.436 | 86.325 | 93.070 |
| finetune_fulltext_v1 | eann_text | 2021 | B32 × 9 | 85.019 | 86.553 | 91.980 |
| finetune_fulltext_v1 | vrex | 2021 | B32 × 1 + B128 × 8 | 84.573 | 85.865 | 93.340 |
| finetune_fulltext_v1 | groupdro | 2021 | B32 × 1 + B128 × 8 | 83.971 | 85.557 | 93.232 |
| finetune_fulltext_v1 | dear | 2021 | B32 × 9 | 84.371 | 86.008 | 90.491 |
| finetune_fulltext_v1 | mermaid | 2021 | B32 × 9 | 81.488 | 83.349 | 88.317 |
| finetune_fulltext_v1 | plain_moe | 2021 | B32 × 9 | 85.195 | 86.593 | 93.407 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/disentangled_moe | 2021 | B256 × 9 | 84.331 | 85.767 | 92.907 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/prediction_consistency | 2021 | B256 × 9 | 84.151 | 85.529 | 93.035 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/routing_consistency | 2021 | B256 × 9 | 84.739 | 86.331 | 93.044 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/no_domain_adversary | 2021 | B256 × 9 | 84.209 | 85.737 | 92.832 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/no_domain_supervision | 2021 | B256 × 9 | 84.482 | 86.083 | 93.194 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/route_only_consistency | 2021 | B256 × 9 | 83.970 | 85.390 | 93.074 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/unmasked_expert_input | 2021 | B256 × 9 | 84.136 | 85.709 | 93.061 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/unmasked_router_input | 2021 | B256 × 9 | 83.531 | 85.166 | 91.961 |
| issue-10/stage2a | Final | 2021 | B128 × 9 | 83.632 | 85.200 | 92.536 |
| issue-10/stage2b | G1 | 2021 | B32 × 9 | 86.198 | 87.526 | 92.622 |
| issue-10/stage2b | G2 | 2021 | B32 × 9 | 85.427 | 86.848 | 93.004 |
| issue-10/stage2c | G1 | 2022 | B32 × 9 | 84.778 | 86.190 | 92.352 |
| issue-10/stage2c | G1 | 2023 | B32 × 9 | 85.679 | 87.142 | 92.879 |
| issue-15/stage_a | A0 | 2021 | B32 × 9 | 85.394 | 86.854 | 92.608 |
| issue-15/stage_a | A1 | 2021 | B32 × 9 | 85.114 | 86.515 | 92.727 |
| issue-15/stage_a | A2 | 2021 | B32 × 9 | 85.333 | 86.747 | 92.292 |
| issue-15/stage_a | A3 | 2021 | B32 × 9 | 85.211 | 86.672 | 93.405 |
| issue-19/bilingual | V3_debiased | 2021 | B32 × 9 | 85.958 | 87.348 | 92.225 |
| issue-19/bilingual | V3_debiased_zero | 2021 | B32 × 9 | 85.935 | 87.325 | 92.225 |
| issue-19/bilingual | V3_full | 2021 | B32 × 9 | 85.200 | 86.671 | 92.072 |
| issue-19/bilingual | V3_full_zero | 2021 | B32 × 9 | 85.224 | 86.677 | 92.072 |
| issue-19/bilingual | V3_hetero | 2021 | B32 × 9 | 84.415 | 85.835 | 91.498 |

### Weibo21 · 部分折 / partial coverage, no nine-fold estimate

| Track / stage | Cell | Seed | Batch × folds | Observed targets |
|---|---:|---:|---:|---:|
| finetune_fulltext_v1 | cirm_fnd | 2021 | B32 × 2 | disasters, education |
| finetune_fulltext_v1 | cirm_fnd | 2022 | B32 × 1 | disasters |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd | 2021 | B256 × 7 | entertainment, finance, health, military, politics, science, society |
| issue-10 | S0_deconf | 2021 | B128 × 2 | disasters, finance |
| issue-10 | S0_plain | 2021 | B128 × 2 | disasters, finance |
| issue-10/stage1 | M1_loramoe | 2021 | B128 × 3 | disasters, entertainment, finance |
| issue-10/stage1 | M2_cfmask | 2021 | B128 × 3 | disasters, entertainment, finance |
| issue-10/stage1 | M3_full | 2021 | B128 × 3 | disasters, entertainment, finance |
| issue-10/stage1 | M0_plain | 2021 | B128 × 1 | entertainment |
| issue-10/stage15 | V1_llrd_moe | 2021 | B128 × 3 | disasters, entertainment, finance |
| issue-10/stage15 | V2_causal_ortho | 2021 | B128 × 3 | disasters, entertainment, finance |

### Separate historical CIRM references · seed 2021 (%)

| Track | F1 | Acc | AUROC |
|---|---:|---:|---:|
| Frozen / truncated · #10 Stage 2B reference | 82.568 | 84.356 | 91.435 |
| Full text · mixed B32 × 2 + B256 × 7 | 83.891 | 85.364 | 92.859 |

The mixed row is a descriptive reconstruction from two disjoint sets of targets. Its nine folds do not share one batch recipe. Freezing, length, precision and training also differ. No single-factor interpretation or matched rerun is implied.

### Weibo21 · G1 · Stage 2B / 2C (%)

| Estimator | F1 | Acc | AUROC |
|---|---:|---:|---:|
| Single model · 2021–23 | 85.552 ± 0.718 | 86.952 ± 0.688 | 92.618 ± 0.263 |
| Raw probability ensemble | 86.038 | 87.416 | 93.800 |

证据路径 / evidence paths at the snapshot

- reports/finetune_fulltext_20261113/completed_records_20261117/INDEX.csv and adjacent manifest.json. Checked each indexed LODO result and run manifest. Excluded seen-domain and En-3 jobs. ERM, TextCNN, BiGRU, VREx and GroupDRO mix disasters B32 with eight B128 folds under finetune_fulltext_baseline_autotuned_v1. The index track remains finetune_fulltext_v1. The original CIRM full rows span two tracks and are left separate. No complete MDFEND row in that index.
- reports/issue-10/{stage0_results.json,stage1/stage1_results.json,stage15/stage15_results.json}. Early coverage only. M0 also referenced two S0_plain folds. No duplicate runs added.
- reports/issue-10/{stage2a/stage2a_results.json,stage2b/stage2b_results.json,stage2c/confirmation.json}. Final uses B128. G1/G2 use B32. Source-selected G2 remains G_star. G1 in 2C reuses the nine 2B seed-2021 runs. The raw ensemble and the single-model average are different estimands.
- reports/issue-15/stage_a/stage_a_summary.json covers B32 A0–A3. reports/issue-19/bilingual/bilingual_summary.json adds Weibo21 V3 cells, reuses A0–A3/G1, and supplies the 24 FineFake controls. The zero-shift rows reuse identical logits.
- FineFake 见主表及 reports/issue-22/completion/{run_plan.json,source_lock.json,completion_summary.json}. The #22 plan is pinned at 06c26f595ae3826e72f799d3ff3df3f7db6587e4. The Issue #22 receipt pins the results commit. B32 全文微调基线与自然采样对照的采样、优化和选模配方不同。仅 FT_ERM、A0、G1 各有三个训练种子。
