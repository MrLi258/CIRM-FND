# Issue #10 Stage 1 交付记录、6 折递进消融与机制诊断报告

- **关联 Issue / PR**：[Issue #10](https://github.com/MrLi258/CIRM-FND/issues/10) · [Draft PR #11](https://github.com/MrLi258/CIRM-FND/pull/11)
- **分支与隔离工作树**：`codex/issue-10-cirm-v2-loramoe`（独立工作树 `D:\course_files\mentor_group\graduate_paper\cirm-issue-10`，主仓 `experiments` 与 `champion.yaml` 未改动）
- **核心代码执行提交（Execution SHA）**：`08d89b9e908bf4ede70322c105732d813987e7f2`（续跑与 QuickEdit 保护提交：`cd4bd2639a95c80dd8adbf8e2e1ecc29c4974e74`）
- **封存计划提交（Plan Lock SHA）**：`2f414214080374b1fcf291e6ed37365d7874d336`（`reports/issue-10/stage1/run_plan.json` SHA-256：`45a472eba93b797099822f440c31059102e3e8cf3b29dfe9a5bd05ebb2aa005c`）
- **用户授权来源**：用户 2026-12-16 批准规划并启动 Stage 1，2026-12-17 批准方案 B（`+6.08h` 续跑锁 `15c96615b962b7f8ed20e5846fdea3d97cb148f2`）并于停机后批准执行全量核验、锁定目标评测、机制诊断与归档定型。
- **验证与预算结账**：
  - 进程与锁：无残留 Python 进程，`LOCK_HELD=False`，`active=null`，终态标记 `BUDGET_STOPPED`（`15.4292h / 15.50h`，严格留守 5 分钟预算边界）。
  - 完成情况：**17/19 项新运行完成**（外加 5 项严格复用 Stage 0 `M0_plain`，共 22 组锁定评测覆盖全部 6 折；Weibo21 全 3 折 + En-3 `politifact` + `gossipcop` 均 `M0..M3` 4/4 齐备，`en3/covid` 完成 `M0 + M1`，`M2` 第 3 epoch 安全退出保留 `last.pt`，`M3` 未启动）。
  - 一致性：17/17 项 `best.pt` SHA-256 与 manifest 一致、独立全量重加载核验全部满足 `source_val_reload_max_abs_logit_diff == 0.0`；19 项 CPU 单元测试通过。
  - GPU 账本：预检 + 训练 `15.4292h`（含 12-16 下午 QuickEdit 暂停空等约 `1.35h`），锁定目标评测与三项机制诊断 `1043.0s`（`0.2897h`），端到端累计 **`15.7189h`**。

## 核心结论摘要

详细 6 折主表、历史对比与机制诊断明细见 [stage1_summary.md](../../../reports/issue-10/stage1/stage1_summary.md) 与 [stage1_results.json](../../../reports/issue-10/stage1/stage1_results.json)：

1. **已成立的机制突破**：
   - **专家塌缩彻底根治**：16 项 LoRA-MoE 运行目标域有效专家数全部稳定在 **`3.77–3.96 / 4.00`**（单专家最大占比 `31.8%–46.0%`，旧版为 `99.9967%`），单专家敲除带来 `0.11–0.66` logit 变化，证实多专家确实分化。
   - **源域词掩码反事实（`M2_cfmask`）真实起效**：源验域词掩码翻转率普遍腰斩（`-50%~-60%`），并推动 **`weibo21/disasters` 创下项目历史新高 `84.83% F1 / 93.66% AUROC`**（超越微调 CIRM `+6.60pp`、`M0` `+2.42pp`）。
   - **预训练锚定大幅恢复 En-3 排序**：`en3/gossipcop` AUROC 从 `M0` 的 `62.12%` 跳升至 **`69.80%`（+7.68pp）**，诊断 oracle F1 达 **`63.28%–64.24%`**；Weibo21 3 难折均值 `M1` 达 **`84.09%`**（`M2` AUROC **`93.26%`**），刷新历史微调基线纪录；全折 ECE 随 `M0→M3` 显著下降。
2. **诚实暴露的两大瓶颈（建议先做短平快 Stage 1.5 再开 36 项 Stage 2）**：
   - **Weibo21 距离稳超 `≥ 86.0%` 仍有 ~0.6–1.0pp 缺口**：`M1` 在 3 难折达 `84.09%`（外推全 9 折约 `85.3%–85.5%`），主因底层 `0–5` 全冻结 + `k/o` 冻结 + `adapter_drop=0.25` + `tr=0.05` 四重限制造成 8 源域欠适配（`finance` AUC 落后全微调 PlainMoE 2.0pp），且中文 `top_k=400` 单字掩码误伤了金融常用字（`finance M2 -2.12pp`）。
   - **En-3 存在“窄源真新闻流形 vs 广域 OOD 判假”正偏移**：`gossipcop` 与 `politifact` 在排序良好的情况下预测假率仍高达 `70%–91%`（`drop_adapters=True` 同样 `88%–94%`），需通过 **源域类内均值差正交分类头正则 $\mathcal{L}_{\text{ortho-}w}$ + 同类跨域流形 Mixup** 在纯单条零样本下消除域均值偏移。

## 归档与证据路径

- 锁定与汇总：`reports/issue-10/stage1/{stage1_target_lock.json,stage1_results.json,stage1_summary.md,stage1_gpu_ledger.json,stage1_continuation_lock.json}`
- 变体登记：`CIRM-FND/variants/registry.yaml`（已登记 `cirm_v2_loramoe_anchor_v1`、`cirm_v2_cfmask_v1`、`cirm_v2_full_v1`，`default_promotion: not_in_scope`，未修改 `champion.yaml`）
- 逐运行清单、词典与预测：`reports/issue-10/stage1/issue-10_s1_*/`（17 项已完成 + 1 项预算停机记录）
- 权重状态：17 份源选 `best.pt` 与 `en3/covid M2` `last.pt` 保留在本地 `outputs/issue-10/stage1/`（未入 Git 备份）。
