# Issue #10 Stage 0 交付记录与全 5 折根因对照分析（10/10 完成）

- **关联 Issue / PR**：[Issue #10](https://github.com/MrLi258/CIRM-FND/issues/10) · [Draft PR #11](https://github.com/MrLi258/CIRM-FND/pull/11)
- **分支与隔离工作树**：`codex/issue-10-cirm-v2-loramoe`（独立工作树 `D:\course_files\mentor_group\graduate_paper\cirm-issue-10`，主仓 `experiments` 未改动）
- **核心代码执行提交（Execution SHA）**：`ce1116b81ae6ebdaf409bda2e6b69f187389874a`（续跑支持提交：`cd177c13da66cd7ced602b63d994b7d4334d1b63`，续跑封存提交：`b0f7d83806a65c57fea4fdde18358be0b1494c7d`）
- **封存计划提交（Plan Lock SHA）**：`3f3df1d`（`reports/issue-10/run_plan.json` SHA-256：`c7d299f0d783f637c2dfdece4182e2d8b0413a65293bad32bd6d8b3c0801993e`）
- **用户授权来源**：用户 2026-12-15 批准 Stage 0 初始 4.00h 预算，2026-12-16 批准追加 `+1.3h` 补齐 `en3/politifact` 2 项并随后规划启动 Stage 1。
- **验证状态**：
  - 进程/锁核验：无残留 Python 进程，`LOCK_HELD=False`，`active=null`，终态标记 **`TRAINING_COMPLETE`**（10/10 完成）。
  - 产物核验：全部 **10/10 项（5 对完整配对折）** `status=completed`，10/10 份 `best.pt` SHA-256 与 manifest 一致，独立全量重加载核验全部满足 `source_val_reload_max_abs_logit_diff == 0.0`；13 项 CPU 单元测试通过。
  - 预算结账：全 10 项预检 + 源训练累计 **4.8858h**，10 项锁定目标评测累计 `680.6s`（`0.1891h`），端到端 GPU 总计 **5.0749h / 5.40h**（严格低于授权上限）。

## 核心结论摘要

详细指标与逐折对照见 [stage0_summary.md](../../../reports/issue-10/stage0_summary.md) 与 [stage0_results.json](../../../reports/issue-10/stage0_results.json)：

1. **新基座 `S0_plain`（`cirm_v2_s0_plain_v1`）刷新 En-3 全 3 折与 Weibo21 难折记录**：
   - **En-3 全 3 折均值 57.14%**（`covid 73.56%` / `gossipcop 51.29%` / `politifact 46.58%`），较历史微调 CIRM（45.83%）**+11.31pp**，较冻结 CIRM（54.44%）**+2.70pp**，高于项目所有历史模型。
   - **Weibo21 两难折均值 84.37%**（`disasters 82.41%` / `finance 86.33%`），高于微调 CIRM（80.78%，**+3.59pp**）、微调 ERM（83.94%）与历史 9 折最强微调 PlainMoE 同两折均值（84.28%；其 9 折均值 85.20%）。
2. **关键负结果：`S0_deconf` 在全部 5 折目标 Macro-F1 均败给 `S0_plain`（`-0.38 / -2.70 / -3.09 / -21.91 / -4.64pp`，均值 `-6.54pp`）**：
   - 未零中心化先验偏移 $\delta_d$ 叠加有效温度卡在 `8.0` 的 `LogitNorm` 在负均值源域上造成严重正阈值漂移（`gossipcop` 预测假率 89.4%，`politifact` 85.7%），而在 `disasters / gossipcop / politifact` 三折 AUROC 反而略高，明确证伪未中心化先验偏移 + 硬限幅余弦头。
3. **补跑 `en3/politifact` 暴露出核心新根因——双源域高秩微调引发“预训练表征扭曲（Feature Distortion）”**：
   - `en3/politifact` 上 `S0_plain` 仅得 **46.58% F1 / 54.53% AUROC**（`y0_mean=+2.63, y1_mean=+3.29`，预测假率 79.3%），而完全冻结 RoBERTa 的 `frozen_erm`（64.07% F1 / 68.95% AUC）、`frozen_vrex`（63.19% F1 / 68.73% AUC）和 `frozen_groupdro`（**76.79% AUC**，En-3 三折均值 AUROC **75.01%** vs `S0_plain` **65.71%**）显著更强；说明双源域下无锚定微调扭曲了预训练语义空间，直接指导 Stage 1 引入 **预训练锚定残差 LoRA-MoE（Stochastic Adapter DropPath + 相对信任域正则）+ 源域高域区分词掩码反事实不变性（`L_cf_mask`）+ VREx**。

## 归档与证据路径

- 锁定与汇总：`reports/issue-10/{stage0_target_lock.json,stage0_results.json,stage0_summary.md,stage0_gpu_ledger.json,stage0_continuation_lock.json}`
- 变体登记：`CIRM-FND/variants/registry.yaml`（已更新 `cirm_v2_s0_plain_v1`、`cirm_v2_base_deconf_v1` 为全 5 折完成状态，`default_promotion: not_in_scope`，未修改 `champion.yaml`）
- 逐运行清单与预测：`reports/issue-10/issue-10_s0_*/`（全部 10 项）
- 权重状态：10 份源选 `best.pt` 保留在本地 `outputs/issue-10/`（未入 Git 备份）。
