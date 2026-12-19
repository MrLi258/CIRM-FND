# `cirm_v2_loramoe_anchor_v1`（Issue #10 Stage 1 `M1`：方案 B 预训练锚定内部 LoRA-MoE）

- **Attempt**: `issue-10` (Stage 1, `M1_loramoe`)
- **Parent Variant**: `cirm_v2_s0_plain_v1`（溯源 `proposed_v1`）
- **Role**: 严格隔离验证“方案 B Transformer 内部域无关推理 LoRA-MoE + 预训练几何锚定”相对于 Stage 0 `S0_plain` 的单因素净收益。

## 结构与机制
1. **底层保护与注意力轻适配**：底层 0–5 层冻结且保持 `eval + no_grad`；上层 6–11 层注意力仅对 `query / value` 注入低秩共享 LoRA（`r=8, alpha=16`），`key / output` 保持预训练权重不动。
2. **方案 B 域无关推理 LoRA-MoE（GMoE 风格）**：上层 6–11 层 FFN（`intermediate.dense`、`output.dense`）注入 `E=4` 个域无关推理 LoRA 专家（`r=12, alpha=24, Top-2` 稀疏激活），采用 Cosine Router + 训练期高斯探索噪声（`0.1`）+ DropExpert（`p=0.10`）+ Switch 负载平衡（`λ_bal=0.01`）+ 专家子空间正交正则（`λ_orth=0.01`）。专家设计目标为域无关真假推理线索分工，严禁按新闻领域划分专家。
3. **预训练几何锚定（应对 Stage 0 `en3/politifact` 暴露的双源域表征扭曲）**：
   - **随机适配器丢弃（Stochastic Adapter DropPath, `p=0.25`）**：训练期以 25% 概率跳过上层 LoRA/LoRA-MoE 增量（零额外前向开销的在线 WiSE-FT 几何锚定），强迫跨块聚合与分类头在冻结预训练表征和适配表征上同时准确；
   - **尺度不变相对信任域正则（`λ_tr=0.05`）**：约束 `mean(||Δh||² / (||sg(h_base)||² + 1e-4))`，抑制双源域上的表征漂移。
4. **推理契约**：纯正文单条零样本推理（`do(D)`，固定 `0.5` 阈值，无领域 ID 或目标域统计）。
