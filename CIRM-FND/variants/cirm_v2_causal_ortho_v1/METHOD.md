# `cirm_v2_causal_ortho_v1`（Issue #10 Stage 1.5 `V2_causal_ortho`：`V1` + 精准二字词/实体反事实 + 分类头域均值正交 + LISA 同类跨域流形 Mixup）

- **Attempt**: `issue-10` (Stage 1.5, `V2_causal_ortho`)
- **Parent Variant**: `cirm_v2_llrd_loramoe_v1`（溯源 `cirm_v2_loramoe_anchor_v1` → `cirm_v2_s0_plain_v1` → `proposed_v1`）
- **Role**: 在 `V1` 全 12 层 LLRD + LoRA-MoE 基础上，单因素叠加三项针对 Stage 1 诊断结论的精准因果/几何修正：根治中文单字掩码误伤、消除 En-3 “窄源真簇 vs 广域 OOD 判假”正偏移。

## 相对 `cirm_v2_llrd_loramoe_v1` 的精确增量
1. **高精度源域词典反事实掩码（修复 Stage 1 中文单字误伤）**：严格仅从 `source_train`（SHA-256 校验 `source_train.ids`）抽取类内分层域对数几率 $\ge 1.2$ 的领域项——中文使用 **相邻双汉字域二元组（Top-150，如地震/股市/医保/导弹）**，绝不单独掩码通用单字（市/工/女/车）；英文使用 **Top-200 去停用词长度 $\ge 3$ 实体子词**。直接作用于 25% 域分层第二视图，零额外前向开销地联合实现 R-Drop + 文本层反事实不变性。
2. **分类头超平面域均值差正交正则（$\mathcal{L}_{\text{ortho-}w}$, `1.0`）+ 类条件 Logit 均值对齐（`0.05`）**：使用仅源域的 EMA+批次融合类-域质心 $\mu_{d,y}$，仅约束线性分类权重 $w$ 正交于类内域均值差 $\mu_{d,y}-\mu_{d',y}$（不压缩其余 767 维表示空间，不引入任何全局阈值偏置），消除未见域真新闻因域风格偏移而被整体推向正侧的崩盘。
3. **LISA 同类跨域流形 Mixup（`mixup_weight=0.25`, $\text{Beta}(0.4, 0.4)$）**：仅对同标签不同源域的文档表示 $z_{\text{inv}}$ 做线性插值并监督，撑开真新闻流形凸包，消除“源真新闻簇外的未见域文本默认判假”的不对称性。
