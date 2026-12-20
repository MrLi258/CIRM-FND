# Issue #10 Stage 2 Phase A 全 12 折产物核验、锁定目标评测、机制诊断与扩种决策记录（2026-12-18）

- **Issue / Draft PR**: [Issue #10](https://github.com/MrLi258/CIRM-FND/issues/10)（`task_revision: 4`） · [Draft PR #11](https://github.com/MrLi258/CIRM-FND/pull/11)（分支 `codex/issue-10-cirm-v2-loramoe`）
- **变体与谱系**: `variant_id = cirm_v2_final_loramoe_v1`（`parent_variant = cirm_v2_causal_ortho_v1`，融合 Stage 1 冻结骨干注意力锚定与 Stage 1.5 高精度反事实词典 + `ortho_w=0.5` + Top-3 Source-Val Soup，剔除 93M 全层解冻与 LISA Mixup）
- **执行与计划身份**:
  - 训练执行代码 SHA（`execution_code_ref`）：`46efe8fde77811aa95ccb20a5be15ab3c68c4cb5`
  - 远端封存计划提交：`1320238afd53ee3682594dde8a9cb33e1a1babe6`
  - 锁定 `run_plan.json` SHA-256：`a2c097f05426bf2043400fb23b781639d9fda6bb94bd1ef7a47dbe93c17576b0`
  - 授权来源：用户于 2026-12-18 选择方案 A 启动 Stage 2 Phase A（12 runs, seed 2021, 预算 `4.00h`），并于训练终端结束后直接指令唤醒执行产物核验、锁定目标评测、机制诊断、基线对比、`86%` 门槛分析、归档及扩种决策。

---

## 1. 全部 12 项训练产物与队列终态核验（12/12 通过）

- **队列与进程核验**：训练队列（PID `31276`）于 `2026-12-18T11:27:43+08:00` 启动、于 `2026-12-18T14:17:30+08:00` 正常落盘 `TRAINING_COMPLETE`（无活动 Python 进程，`BUDGET_STOPPED=False`，`FAILED=False`，12/12 项均为 `retries=0` 一次完成）。
- **GPU 与磁盘预算结账**：
  - 预检（含两次中止探针计费 `230s`）+ 正式 12 项源训练累计耗 GPU **`10528.02s`（`2.9244h`）**；
  - 一次性锁定目标域评测 + 全量 12 折机制诊断耗 GPU **`1032.02s`（`0.2867h`）**；
  - Stage 2 Phase A 端到端累计耗 GPU **`11560.04s`（`3.2111h / 4.00h` 授权上限）**，新增资产约 `0.45 GiB`（上限 `15.0 GiB`），磁盘空闲 `~96.3 GiB`（底线 `25.0 GiB`）。
- **逐项权重与零泄露核验**：12/12 项 `best.pt`（每项 `32.69 MB`，`retained_local`）SHA-256 与 `run_manifest.json` 完全一致；12/12 项 `embeddings_param_max_delta == 0.0`、`lora_param_max_delta ∈ [0.0121, 0.0157]`；训练期与评测期两次独立新建模型重载全量 `source_val` 均满足 **`reload_max_abs_logit_diff == 0.0`**。Weibo21 有 5/9 折（`entertainment, education, health, military, society`）在 `source_val` 上严格优于单轮最佳并采纳 Top-3 Soup，En-3 3/3 折保持单轮最佳。

| `run_id` | 选模来源 | 源验域等权 F1 (%) | 目标 F1 (%) | 目标 AUROC (%) | `best.pt` SHA-256 前 12 位 | `reload_diff` |
|---|---|---:|---:|---:|---|---:|
| `issue-10_s2a_weibo21_disasters_Final_s2021_r01` | `ep4` (single) | 87.54 | **83.05** | 92.04 | `312d09714c33` | `0.0` |
| `issue-10_s2a_weibo21_finance_Final_s2021_r01` | `ep5` (single) | 89.10 | **83.01** | 92.83 | `e5ff82a1f73f` | `0.0` |
| `issue-10_s2a_weibo21_entertainment_Final_s2021_r01` | `Soup[5,6,4]` | 87.93 | **82.24** | 91.69 | `2129d7767f00` | `0.0` |
| `issue-10_s2a_weibo21_education_Final_s2021_r01` | `Soup[4,5,6]` | 89.42 | **84.05** | 92.13 | `b9f568fac17f` | `0.0` |
| `issue-10_s2a_weibo21_health_Final_s2021_r01` | `Soup[6,5,4]` | 89.21 | **80.85** | 92.45 | `7fc662cdac28` | `0.0` |
| `issue-10_s2a_weibo21_military_Final_s2021_r01` | `Soup[6,4,5]` | 89.76 | **85.49** | 90.93 | `1ea9c12e7e2a` | `0.0` |
| `issue-10_s2a_weibo21_politics_Final_s2021_r01` | `ep6` (single) | 88.13 | **84.61** | 93.65 | `02e7dea7be1c` | `0.0` |
| `issue-10_s2a_weibo21_science_Final_s2021_r01` | `ep6` (single) | 89.42 | **83.22** | 93.56 | `740ec134194b` | `0.0` |
| `issue-10_s2a_weibo21_society_Final_s2021_r01` | `Soup[5,4,6]` | 88.57 | **86.17** | 93.54 | `e7c8a19aff0e` | `0.0` |
| `issue-10_s2a_en3_gossipcop_Final_s2021_r01` | `ep5` (single) | 91.29 | **27.66** | 68.25 | `5afbcdb0bc5a` | `0.0` |
| `issue-10_s2a_en3_covid_Final_s2021_r01` | `ep4` (single) | 83.26 | **74.10** | 82.31 | `84342d593d56` | `0.0` |
| `issue-10_s2a_en3_politifact_Final_s2021_r01` | `ep4` (single) | 82.58 | **57.63** | 65.99 | `e0a7296fa68a` | `0.0` |

---

## 2. 核心发现、基线对比与 `86.0%` 门槛未突破归因

1. **Weibo21 全 9 折未突破 `86.0%`（实测 `83.63%` F1 / `92.54%` AUROC，距 `86.0%` 差 `-2.37pp`）**：
   - 相对全部**冻结截断**基线稳定领先：胜过冻结 `CIRM-FND`（`82.57%`）**`+1.06pp`**（7/9 折胜出）、冻结 `PlainMoE`（`81.78%`）**`+1.85pp`**、冻结 `MDFEND`（`80.17%`）**`+3.47pp`**、冻结 `ERM`（`76.39%`）**`+7.24pp`**。
   - 相对**微调全文**基线处于中游偏下：落后历史 9 折最高基线微调 `PlainMoE`（`85.20% / 93.41%`）**`-1.56pp`**、微调 `EANN-Text`（`85.02%`）**`-1.39pp`**、微调 `CIRM-FND full`（`83.89%`）**`-0.26pp`**；且在相同三难折（`ent+dis+fin`）上低于冻结骨干 Stage 1 `M1_loramoe`（`82.77%` vs `84.09%`，**`-1.32pp`**）。
   - **直接事实归因**：为在 `4.0h` 内跑完 12 折，Stage 2A 将 Weibo21 设为 `max_epochs=6, adapter_lr=1.5e-4`（每折仅 `234–324` 步，余弦学习率在 ep 6 归零），同时叠加 `R-Drop 0.40 + CF-Mask + ortho_w 0.5`。而 Stage 1 `M1_loramoe`（`max_epochs=20, lr=2.0e-4`）在 `564–700` 步（`ep 12–14`）才达到最佳源验（均值 `90.67%` vs Stage 2A `88.19%`）。更新步数被砍去 55%–65% 导致零初始化适配器明显欠拟合（4/9 折在 `ep 6/6` 硬上限才达单轮最高源验分）。
2. **En-3 全 3 折排序大幅跃升（平均 AUROC `72.18%`），两折创纪录、一折受径向阈值偏移制约**：
   - **`en3/politifact`（`57.63% F1 / 65.99% AUROC`）**：刷新 CIRM 全系历史最高 F1（较微调 CIRM **`+12.40pp`**、较冻结 CIRM **`+5.16pp`**、较 Stage 1 `M1` **`+12.15pp`**、较 Stage 1.5 `V1` **`+6.53pp`**），`ortho_w` 将 `l_real` 拉回 **`-0.03`**。
   - **`en3/covid`（`74.10% F1 / 82.31% AUROC`）**：刷新全仓库所有模型历史最高 AUROC（`82.31%` > 冻结 `PlainMoE` `81.06%` / 冻结 `CIRM` `80.25%` / 微调 `CIRM` `76.08%`）。
   - **`en3/gossipcop`（`27.66% F1 / 68.25% AUROC`，诊断 `oracle F1 = 62.86%`）**：排序能力相比微调 CIRM（`57.34%`）提升 **`+10.91pp`**，但双源域 `ortho_w` 仅能约束单一域间差分方向，未能消除新娱乐域在垂直共性轴上的整体正偏移（`l_real=+2.03, l_fake=+2.91, pf=91.2%`），致使三折平均 F1 为 `53.13%`（较微调 CIRM `45.83%` **`+7.30pp`**，较冻结 CIRM `54.44%` `-1.31pp`）。
3. **机制诊断全面成立**：12/12 折零专家塌缩（目标 `effE = 3.67–3.95 / 4.00`，4 专家逐一敲除平均 logit MAE `0.204–0.356`）；源验高精度词典反事实翻转率仅 `0.44%–2.96%`（路由 JS `≤ 0.0001`）；`ortho_w cos²` 稳定在 `0.0071–0.0280`；相对 `drop_adapters` 冻结基底，12/12 折目标 AUROC 与 11/12 折目标 F1 均取得净正收益。

---

## 3. 扩种决策与归档清单

- **是否追加 `seed 2022 + 2023`**：**不追加**。预声明 `≥ 86.0%` 准入线未满足（差 `-2.37pp`），且已识别出 `max_epochs=6` 短预算欠拟合与 `gossipcop` 径向 OOD 偏移两项明确混杂/瓶颈；立即节省 ~6.5 GPU 小时预算，待用户决定是否先执行 `≤ 2.0h` 靶向修正验证或按现有最佳收敛配方收尾。
- **默认模型晋升**：`not_in_scope`，`CIRM-FND/champion.yaml` 保持不变。
- **归档证据路径**：
  - `reports/issue-10/stage2a/run_plan.json` · `performance_lock.json` · `launch_lock.json`
  - `reports/issue-10/stage2a/stage2a_target_lock.json`
  - `reports/issue-10/stage2a/stage2a_results.json`
  - `reports/issue-10/stage2a/stage2a_summary.md`
  - `reports/issue-10/stage2a/stage2a_gpu_ledger.json`
  - `reports/issue-10/stage2a/issue-10_s2a_*/{run_manifest.json,metrics_source_val.json,metrics_target_test.json,predictions_source_val.jsonl,predictions_target_test.jsonl,learning_curve.jsonl,source_domain_lexicon.json,steps.jsonl,worker.log,worker_identity.json}`
  - `CIRM-FND/variants/registry.yaml`（已登记 `cirm_v2_final_loramoe_v1`）
