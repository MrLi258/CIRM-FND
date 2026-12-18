# `cirm_v2_s0_plain_v1`（Issue #10 Stage 0 对照基座）

- **Attempt**: `issue-10` (Stage 0)
- **Parent Variant**: `proposed_v1`
- **Role**: 最小根因剥离对照组（`S0_plain`），隔离“冻结 RoBERTa + 全层 LoRA + 多层融合 + 长度不变分层跨块注意力 + Cosine LR”的基座表现，与 `cirm_v2_base_deconf_v1`（`S0_deconf`）严格配对。

## 结构与目标
- **编码器**：锁定原中/英文 RoBERTa 权重冻结；底层 0–5 层保持 `eval + no_grad`（保护底层词法/句法 OOD 几何且消除冗余反向计算），上层 6–11 层的 `q,k,v,o` 与 FFN 注入零初始化 `LoRA (r=24, alpha=48, dropout=0.1)`；
- **表示与池化**：上 6 层 `LayerNorm` 标量混合 → 510-token 块内 Query Attention Pooling → 1 层 Cross-Chunk Self-Attention + 文档级 Attention Pooling；
- **分类头与训练**：标准 `LayerNorm → Dropout → Linear(768, 1)`，普通 BCE（无先验偏置、无 Label Smoothing、原 1:1 硬域平衡采样、无 EMA/Soup）。
- **推理契约**：纯正文零样本单条推理，不读取领域 ID 或目标域统计，固定 `0.5` 阈值。
