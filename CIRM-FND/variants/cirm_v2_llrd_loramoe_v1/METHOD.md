# `cirm_v2_llrd_loramoe_v1`（Issue #10 Stage 1.5 `V1_llrd_moe`：全 12 层 LLRD + L2-SP 锚定 + 上 8 层方案 B LoRA-MoE + R-Drop）

- **Attempt**: `issue-10` (Stage 1.5, `V1_llrd_moe`)
- **Parent Variant**: `cirm_v2_loramoe_anchor_v1`（溯源 `cirm_v2_s0_plain_v1` → `proposed_v1`）
- **Role**: 直接解决 Stage 1 暴露的“底层 0–5 全冻结 + `adapter_drop=0.25` 导致 Weibo21 8 源域欠适配（`finance` AUROC 落后全微调 PlainMoE 2.0pp）”瓶颈，在不放弃预训练几何保护的前提下释放全 12 层表征能力。

## 结构与机制
1. **词嵌入冻结 + 全 12 层分层学习率衰减（LLRD）+ L2-SP 预训练权重锚定**：词嵌入严格冻结以保护未见领域词表几何；编码器 0–11 层基础权重以 `base_top_lr=2.0e-5, llrd_decay=0.85` 温和解冻，同时通过 L2-SP 正则 $\lambda_{\text{sp}} \cdot 10^4 \cdot \text{mean}((\theta_{\text{enc}}-\theta_0)^2)$（`λ_sp=0.05`）软锚定预训练几何，取消 Stage 1 过重的 `adapter_drop=0.25`。
2. **方案 B 上 8 层（`layers 4..11`）内部 GMoE 域无关推理 LoRA-MoE**：16 个 FFN LoRA-MoE 模块（`E=4, Top-2, r=12, alpha=24`，学习率 `1.5e-4`），Cosine Router + DropExpert `0.10` + Switch 负载均衡 `0.01` + 专家子空间正交 `0.01`；融合上 8 层 `MultiLayerMix` + 长度不变分层跨块注意力 + 线性分类头。
3. **R-Drop 一致性 + Source-Val Top-3 Model Soup**：25% 域分层子批（Weibo21 每步 32 条 / En-3 每步 16 条）执行第二随机前向（含 Dropout 与 DropExpert），施加对称预测 KL（`0.40, T=1.5`）与路由 JS（`0.10`）；训练后仅当 Top-3 源验 Soup 在 `source_val` 上严格优于单轮最优权重时采纳。
4. **推理契约**：纯正文单条零样本推理（`do(D)` 固定 `0.5` 阈值，零目标域访问）。
