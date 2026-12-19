# `cirm_v2_cfmask_v1`（Issue #10 Stage 1 `M2`：`M1` + 源域高域区分词掩码反事实不变性）

- **Attempt**: `issue-10` (Stage 1, `M2_cfmask`)
- **Parent Variant**: `cirm_v2_loramoe_anchor_v1`（溯源 `cirm_v2_s0_plain_v1` → `proposed_v1`）
- **Role**: 在 `M1` 基础上严格单因素叠加真实文本层反事实因果干预，直击 `en3/gossipcop` 与 `en3/politifact` 剩余的领域词汇/主题实体捷径。

## 相对 `cirm_v2_loramoe_anchor_v1` 的精确增量
1. **仅源域类内分层域词典（零目标域泄露）**：仅基于 `source_train` 计算类内分层域区分对数几率 `0.5·score(D|Y=0) + 0.5·score(D|Y=1)`，选出 Top-400 个高域区分词（如医学/政治/娱乐主题实体词），保护跨领域通用的真假线索词；词典哈希与 Top-40 明文记录于运行清单供人工审计。
2. **可微反事实预测与路由不变性**：
   - 每批按域分层抽取 25% 子批构建反事实掩码视图 `x^cf`（以 `p=0.45` 将高域区分词替换为 `[MASK]`，单块掩码上限 35%，不碰特殊 token），同时对 30% 主批次施加轻度 `p=0.10` 掩码；
   - 最小化对称温度缩放预测 KL（`λ_cf_pred=0.30, T=2.0`）与 MoE 文档级路由 JS 散度（`λ_cf_route=0.10`），强迫域无关推理专家的路由与判别独立于领域主题词。
