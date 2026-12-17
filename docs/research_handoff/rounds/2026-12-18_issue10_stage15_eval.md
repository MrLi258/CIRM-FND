# Issue #10 Stage 1.5 完整评测、跨阶段归因与 Stage 2 定型记录（2026-12-18）

- **Issue / Draft PR**: [Issue #10](https://github.com/MrLi258/CIRM-FND/issues/10) · [Draft PR #11](https://github.com/MrLi258/CIRM-FND/pull/11)（分支 `codex/issue-10-cirm-v2-loramoe`）
- **核心执行 SHA**: `c21ebf481b44d073b3a855710bb4fc1309238d30`（封存计划提交 `f955675bd0b8e67c8a92e661afb954119fb5e86a`，`run_plan.json` SHA-256 `3d4e1281bfcabe4c...`）
- **预算与完成边界**: 授权预算 `4.50h`，实际训练 + 预检耗 **`4.4175h`**（完成 **9/10 项完整收敛**，第 10 项 `en3/politifact V2_causal_ortho` 于 `ep 3` 触发 `BUDGET_STOPPED` 并保留源选 `best.pt` 与 `last.pt`）；锁定目标域评测与机制诊断耗 **`709.9s`（`0.1972h`）**，总计 `4.6147h`。全部 10 项（含 ep 3 临时最佳）均通过新鲜重载核验 `reload_max_abs_logit_diff == 0.0`、词嵌入最大变化 `0.0`、零专家塌缩（`effE = 3.70–3.94 / 4.00`）。

## 1. 核心结果摘要（详见 `reports/issue-10/stage15/stage15_summary.md`）

- **Weibo21 三难折均值 (`entertainment + disasters + finance`)**:
  - Stage 1 `M1_loramoe`（冻结骨干）仍保持第一：**`84.09%` / `92.88%`**（`M2_cfmask` 3 折 AUROC 最高 **`93.26%`**，其中 `disasters = 84.83% / 93.66%` 创项目历史新高）。
  - Stage 1.5 `V1_llrd_moe`（全 12 层解冻 LLRD + L2-SP）：**`83.60%` / `92.85%`**（源验 +2.0pp 但目标 -0.48pp，ECE 恶化，证实 93M 解冻引发源域过拟合）。
  - Stage 1.5 `V2_causal_ortho`：`82.89% / 92.35%`——**中文双字词典反事实成功修复 `finance`**（从 Stage 1 `-2.12pp` 转为 `+0.25pp`：`84.85% → 85.10%`，`cfFlip` 降为 `1.02%`），但同捆的 LISA 跨域流形 Mixup 压低 `disasters` 假类 logit 导致掉分（`-1.69pp`）。
- **En-3 难两折 (`gossipcop + politifact`)**:
  - **`en3/politifact` 重大突破**：`V1` 达 **`51.10% F1 / 65.25% AUROC`**（`+13.45pp` AUROC over Stage 1 `M1`），`V2* (ep3)` 达 **`50.35%* F1 / 66.01% AUROC`（`oracle F1 = 65.05%`）**，`ortho_w cos²` 暴降 **97%**（`0.1528 → 0.0043`），`l_real` 从 `+2.93` 拉回 `+0.32`！
  - **`en3/gossipcop` 过拟合警示**：仅 2 个小源域时全 12 层解冻（93M）在 3 个 epoch 即将源验 AUROC 拟合至 `98.78%`，导致目标 AUROC 从冻结骨干 `M1` 的 `69.80%` 回落至 `64.53% / 61.10%`（`V2` 的 `ortho_w` 仍比 `V1` 提升 `+3.38pp` F1）。

## 2. 跨阶段定论与 Stage 2 定型建议（`cirm_v2_final_loramoe_v1`）

综合 Stage 0（10 runs）+ Stage 1（17 runs）+ Stage 1.5（10 runs）共 **37 项零泄露实证**：
- **保留**：严格冻结 RoBERTa 全 12 层基础权重；上 8 层（`layers 4..11`）方案 B 内部 LoRA-MoE（`E=4, Top-2, r=12`）+ 注意力 `(q, k, v, o)` AnchoredLoRA（`r=8`，温和 `adapter_drop=0.10, tr=0.01`）；高精度 `cjk_bigram` / 去停用词 `en_subword` 25% 联合 R-Drop 反事实掩码；轻量 `ortho_w=0.5`（ep 1 后预热）；Source-Val Top-3 Model Soup。
- **永久剔除**：未居中先验偏移 + LogitNorm（Stage 0 `S0_deconf` 5/5 负结果）、全 12 层 93M 基础权重解冻（Weibo21 与 `gossipcop` 过拟合）、中文单字 Top-400 掩码（误伤 `finance`）、LISA 跨域流形 Mixup（模糊非凸假新闻边界）。
- **推荐下一步（待用户批准）**：启动 **Stage 2 Phase A（12 runs：Weibo21 全 9 折 + En-3 全 3 折，seed 2021，冻结骨干快 2× 仅需 ~3.0–3.5 GPU 小时）**，直接实测全 9 折 Weibo21 是否跨过 `≥ 86.0%` 与全 3 折 En-3 真实表现，且无缝复用作 3-seed（36 runs）的首个种子。

## 3. 归档证据路径
- `reports/issue-10/stage15/performance_lock.json`
- `reports/issue-10/stage15/run_plan.json`
- `reports/issue-10/stage15/stage15_target_lock.json`
- `reports/issue-10/stage15/stage15_results.json`
- `reports/issue-10/stage15/stage15_summary.md`
- `reports/issue-10/stage15/stage15_gpu_ledger.json`
- `CIRM-FND/variants/registry.yaml`（已登记 `cirm_v2_llrd_loramoe_v1`、`cirm_v2_causal_ortho_v1`，`champion.yaml` 保持不变）
