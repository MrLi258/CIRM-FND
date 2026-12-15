# Issue #10 Stage 0 交付记录与根因对照分析

- **关联 Issue / PR**：[Issue #10](https://github.com/MrLi258/CIRM-FND/issues/10) · [Draft PR #11](https://github.com/MrLi258/CIRM-FND/pull/11)
- **分支与隔离工作树**：`codex/issue-10-cirm-v2-loramoe`（独立工作树 `D:\course_files\mentor_group\graduate_paper\cirm-issue-10`，主仓 `experiments` 未改动）
- **核心代码执行提交（Execution SHA）**：`ce1116b81ae6ebdaf409bda2e6b69f187389874a`
- **封存计划提交（Plan Lock SHA）**：`3f3df1d`（`reports/issue-10/run_plan.json` SHA-256：`c7d299f0d783f637c2dfdece4182e2d8b0413a65293bad32bd6d8b3c0801993e`）
- **用户授权来源**：用户 2026-12-15 批准按 Issue #10 执行 Stage 0（10 runs，预算 ≤ 4 GPU 小时，`launch_and_handoff`），并于训练停机后批准执行核验、锁定目标评测、根因对比与 GitHub 留痕。
- **验证状态**：
  - 进程/锁核验：无残留 Python 进程，`LOCK_HELD=False`，`active=null`，终态标记 `BUDGET_STOPPED`。
  - 产物核验：8/10 项（4 对完整配对折）`status=completed`，全部 `best.pt` SHA-256 与 manifest 一致，独立全量重加载核验 8/8 项 `source_val_reload_max_abs_logit_diff == 0.0`；12 项 CPU 单元测试通过。
  - 预算结账：预检（`262.8s`）+ 源训练（`13,839.1s`）在 **3.9172h / 4.00h** 处正常触发 `BUDGET_STOPPED`（预留 5 分钟安全余量）；第 9 项 `en3/politifact S0_plain` 完成 6 个 epoch 后安全退出（保留 `last.pt`），第 10 项未启动；随后 8 项锁定目标评测耗时 `568.8s`（`0.1580h`），端到端 GPU 总计 **4.0752h**，未在未经用户授权前启动超时续训。

## 核心结论摘要

详细表格与逐折诊断见 [stage0_summary.md](../../../reports/issue-10/stage0_summary.md) 与 [stage0_results.json](../../../reports/issue-10/stage0_results.json)：

1. **新基座 `S0_plain`（`cirm_v2_s0_plain_v1`）全面超越历史微调 CIRM 并大幅突破 En-3 历史瓶颈**：
   - `en3/gossipcop`：**51.29% Macro-F1**（相对微调 CIRM 27.00% **+24.29pp**，相对冻结 CIRM 35.69% **+15.60pp**，超过历史最佳微调 BiGRU 46.38% **+4.91pp**），且四个词数长度区间的预测假率与 logit 均值几乎完全齐平（长度混杂已消除）。
   - `en3/covid`：**73.56% F1 / 80.48% AUROC**（相对微调 CIRM 65.26% **+8.30pp**，高于微调 PlainMoE 69.60% 与微调 ERM 70.41%，AUROC 超过冻结 CIRM 80.25%）。
   - `weibo21/disasters`（**82.41%**）与 `weibo21/finance`（**86.33%**）两难折均值达 **84.37%**，未引入 MoE/VREx/反事实约束前已高于历史微调 CIRM（80.78%，**+3.59pp**）、微调 ERM（83.94%）与微调 PlainMoE（84.28%；其 9 折均值为 85.20%）。
2. **关键负结果：`S0_deconf`（`cirm_v2_base_deconf_v1`）在全部 4 折目标 Macro-F1 上均低于 `S0_plain`**（`-0.38pp / -2.70pp / -3.09pp / -21.91pp`）：
   - **主因（阈值漂移）**：未零中心化的绝对先验偏移 $\delta_d = \log\frac{\tilde{\pi}_d}{1-\tilde{\pi}_d}$ 在负均值源域组合（如 `en3/gossipcop` 中 `covid -1.25`、`politifact +0.07`）上将 $\ell_{\text{inv}}$ 整体推向正侧，叠加有效温度冻结在 `8.0` 的 `LogitNorm` 压缩类间距 2.1×–2.9×，导致 `gossipcop` 预测假率暴涨至 **89.4%**、偏置差诊断达 **+28.11pp**（而 AUROC 反而 **+0.65pp**、oracle F1 **+0.46pp**，证明损失 100% 源于全局正漂移）。
   - **次因（捆绑改动导致部分折 AUROC 下降）**：`weibo21/finance`（`-1.75pp` AUC）与 `en3/covid`（`-1.54pp` AUC）提示小源域欠采样 + 高倍域等权放大 + 硬限幅余弦头会削弱部分折的表征区分度。
3. **Stage 1 直接修订**：
   - 以 **`S0_plain`（`cirm_v2_s0_plain_v1`）** 为 Stage 1 基座，弃用未零中心化 `prior_adjust` 与硬限幅 `LogitNorm(s=8)`；
   - 在 `S0_plain` 上构建 **方案 B（Transformer 上层内部 GMoE 式域无关 LoRA-MoE 推理专家）+ 仅源域高域区分词掩码反事实不变性（`L_cf_mask`，直击 GossipCop 文风/领域词捷径）+ VREx 域风险方差惩罚**，并单独消融极轻校准正则。

## 归档与证据路径

- 锁定清单：`reports/issue-10/stage0_target_lock.json`
- 结果汇总：`reports/issue-10/stage0_results.json`、`reports/issue-10/stage0_summary.md`
- GPU 账本快照：`reports/issue-10/stage0_gpu_ledger.json`
- 变体登记：`CIRM-FND/variants/registry.yaml`（`cirm_v2_s0_plain_v1`、`cirm_v2_base_deconf_v1`，`default_promotion: not_in_scope`，未修改 `champion.yaml`）
- 逐运行清单与预测：`reports/issue-10/issue-10_s0_*/{run_manifest.json,metrics_source_val.json,metrics_target_test.json,learning_curve.jsonl,predictions_source_val.jsonl,predictions_target_test.jsonl}`
- 权重状态：8 份源选 `best.pt` 与 `en3/politifact S0_plain` `last.pt` 保留在本地 `outputs/issue-10/`（未入 Git 备份）。
- 说明：本次属于 `codex/issue-10-cirm-v2-loramoe` 分支证据归档，未触动主分支与 `CURRENT_STATE.md` / `HANDOFF_CURRENT.md` 快照。
