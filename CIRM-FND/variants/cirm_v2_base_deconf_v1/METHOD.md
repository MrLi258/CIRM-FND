# `cirm_v2_base_deconf_v1`（Issue #10 Stage 0 去混杂基座）

- **Attempt**: `issue-10` (Stage 0)
- **Parent Variant**: `cirm_v2_s0_plain_v1`（溯源 `proposed_v1`）
- **Role**: 验证核心根因假设（`S0_deconf`）——在不增加额外对抗/MMD 损失的前提下，通过后门域先验去混杂、LogitNorm 校准、阻尼域采样与 EMA/Top-3 源验 Soup 解决 En-3 崩盘与 Weibo21 校准损失。

## 相对 `cirm_v2_s0_plain_v1` 的精确增量
1. **多域精确先验 Logit Adjustment**：仅从 `source_train` 计算各源域平滑假率 $\tilde{\pi}_d=(1-\epsilon)\pi_d+0.5\epsilon$ 与偏置 $\delta_d=\log\frac{\tilde{\pi}_d}{1-\tilde{\pi}_d}$，训练期用 $\ell_{\text{train}}=\ell_{\text{inv}}+\delta_d$；验证与目标推理执行 `do(D)` 干预，仅使用 $\ell_{\text{inv}}$ 与固定 `0.5` 阈值；
2. **LogitNorm 余弦温度分类头 + Label Smoothing ($\epsilon=0.05$)**：$\ell_{\text{inv}}(z)=s\cdot\frac{w^\top\text{LN}(z)}{\|w\|_2\|\text{LN}(z)\|_2}+b$（$s\in[1,20]$），消除 logit 爆炸；
3. **阻尼域采样（$\gamma=0.5$）+ 域等权损失**：避免小源域（如 PolitiFact 493 条）32× 过采样死记，同时在损失层保持各源域等权；
4. **EMA（decay=0.995）+ Top-3 Source-Val Model Soup**：仅当 Soup 在 `source_val` 上严格优于单轮最优 EMA 权重时采用。
