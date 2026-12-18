# `cirm_v2_full_v1`（Issue #10 Stage 1 `M3`：完整 CIRM-FND v2 候选）

- **Attempt**: `issue-10` (Stage 1, `M3_full`)
- **Parent Variant**: `cirm_v2_cfmask_v1`（溯源 `cirm_v2_loramoe_anchor_v1` → `cirm_v2_s0_plain_v1` → `proposed_v1`）
- **Role**: 在 `M2` 基础上严格单因素叠加退火 VREx 域风险方差惩罚与轻度校准正则，形成 Stage 1 完整候选架构。

## 相对 `cirm_v2_cfmask_v1` 的精确增量
1. **退火 VREx 域风险方差惩罚（`vrex_weight=0.50`, epochs 1–3 线性预热）**：在 1:1 平衡域采样批次上惩罚各源域任务风险方差 `β(t)·Var_d(R_d)`，防止模型靠死记单一简单源域降低整体损失而牺牲其他域泛化。
2. **无偏移轻校准正则（`label_smoothing=0.02`, `logit_l2=1e-4`）**：针对 Stage 0 `S0_plain` 过置信（`logit_sd=7.1–8.6`）做温和压缩，严禁使用 Stage 0 已证伪的未零中心化先验偏移与硬限幅 `LogitNorm(s=8)`。
