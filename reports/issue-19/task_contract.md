# Issue #19 · Revision 1 · M3–M5

Codex transcription of the 2026-12-22 instruction “可以，实验按照你推荐的来” and ordinary merge request. Gemini engineering specification SHA256 538eb855282cbc9654a812160dc4f280931460539ccb529393dd4cbb3e6622e5 follows verbatim. Base f7fc769baf9485a6635b1821e8bf2b8b1bfc2500. Phase 0 completed in #16–18. Scientific motivations below remain hypotheses. Weibo21 is exploratory after previous target inspection.

Implementation choices for this revision
- Retain A0 BCE smoothing and logit regularization, Stage 2B dual-view BCE and symmetric prediction KL, single natural pool. FT_ERM uses plain BCE. PS and midpoint ramp from zero at epoch 1 to full strength over epoch 2. Use raw pre-normalization auxiliary branches for decorrelation. Initialize final gate weights to zero.
- Train FT_ERM with FP32 master weights and BF16 autocast. Rank, average and reload BF16 snapshots, retaining optimizer moments for one epoch-boundary recovery. The business stress document comes from source_val and is used only in discarded preflight. No validation rows enter formal training or the lexicon.
- Use archived positive temperature fit [0.25,10]. Tie-break LOSO by minimum absolute shift then smaller signed shift. Compare full against each other cell, also each calibrated variant against its zero shift. Pair samples within folds, no multiplicity correction. Target access requires all 51 source locks and a separate invocation after wake-up.
- Stop on missing identity, invalid numerical results, resource cap or exhausted retry. No automatic promotion. Source-only console, no online monitoring after launch receipt.

---

# CIRM-FND v3（方向 1 第二步）：仓库归档收口与中英双语异构取证-主子空间校准《工程书》

> [!IMPORTANT]
> **治理与双模型执行边界（`COLLABORATION.md v0.4`）**
> - **方案设计与公式契约**：山海（Antigravity Gemini / `SCI-Skills 5.0.2`，严格只读）
> - **执行者**：Codex（`gpt-6.3-astra`，`reasoningEffort: high`，T3 独立工作树 `isolation: "worktree"`）
> - **用户明确授权范围**（2026-12-22）：
>   1. **先做 `main` 收口**：以 `--merge` 普通合并提交（禁用 `--squash` / `--rebase`）将 `Issue #15 Stage A`（[PR #16](https://github.com/MrLi258/CIRM-FND/pull/16)，head `f320af7da1ebf3aff602d4533dd1dece7d371aca`）与 `FineFake` 数据入库脚本分支（`origin/codex/finefake-data-prep`，`46f16ec66b961c95ac35ad997c23648fc2cfac3f`）合入 `main`，保持 `CIRM-FND/champion.yaml` 字节级不变，刷新交接文档并关闭 `Issue #15`；
>   2. **从干净的最新 `origin/main` 启动第二步 `CIRM-FND v3`**：建立新 GitHub Issue，完成实现、门禁测试、长文显存预检，并在禁用 `QuickEdit` 的独立可见 Windows 终端启动 **51 项中英双语队列（`Weibo21` 9 折 × 3 组 = 27 项 + `FineFake` 6 折 × 4 组 = 24 项）**，验证真实训练步后执行 `launch_and_handoff` 交还。

---

## 0. Phase 0：`main` 分支普通合并收口规范（前置必做）

1. **合并顺序与历史保护**：
   - 将 [Draft PR #16](https://github.com/MrLi258/CIRM-FND/pull/16)（`codex/issue-15-step1-ablation`）转为 Ready 并以 `--merge` 普通合并并入 `main`，保留真实训练执行提交 `cd4b88fd6da631dbc6baf3c02101fc87e53a63f0`、启动提交 `cc95d9cd9e9611cf09d1179fd16dbcaec1a7dcaa` 及 4 个 `arch/cirm_v2_ablation_*-r1` 固定标签；
   - 为 `codex/finefake-data-prep`（`46f16ec66b961c95ac35ad997c23648fc2cfac3f`）创建 PR 并同样以 `--merge` 普通合并并入 `main`；
   - 更新 `docs/research_handoff/{DECISIONS.md, OPEN_QUESTIONS.md, JOURNAL.md}`，在 `scripts/refresh_research_handoff.py` 中增补 `Issue #15 Stage A` 摘要段落（当 `reports/issue-15/stage_a/stage_a_summary.json` 存在时自动渲染），指定 `--asset-root D:\course_files\mentor_group\graduate_paper\experiments` 刷新 `CURRENT_STATE.md` / `HANDOFF_CURRENT.md` / `evidence.json`；
   - **严禁改动 `CIRM-FND/champion.yaml`**，**严禁触碰受保护的本地 `D:\course_files\mentor_group\graduate_paper\experiments` 工作区及既有权重目录**；
   - 向 `Issue #15` 回写收口提交 SHA 并关闭 `Issue #15`，远端读回最新 `origin/main` 完整提交 SHA（记为 `NEW_MAIN_SHA`）。（注：如遇夜间 GitHub TLS 瞬时抖动，执行最多 3 次 5 秒退避重试并核实远端 `git ls-remote`）。

---

## 1. 科学假设与谱系身份（契约第 1 项）

- **`sci_skills_stage`**：`M3–M5`（核心方法定型、双语验证与消融闭环）
- **`base_commit`**：Phase 0 远端核验通过后的最新 `origin/main`（`NEW_MAIN_SHA`）
- **核心科学假设（直接建立在 `Issue #15 Stage A` 实测证据之上）**：
  1. **结构假设（H1 · 异构三粒度取证替代同构 FFN MoE）**：同构 4-Expert FFN `LoRA-MoE` 因对称结构与负载均衡退化为均匀平均（`effE ≈ 3.99/4`，`A1 − A0 = -0.280pp`）。将其剔除并在冻结+单路高秩 LoRA 主干（`A0`）之上构建**非对称三粒度取证专家（`HMG-Forensic`：中层去主题均值局部显著伪影支路 $E_{\text{lex}}$ + 全层全局命题语义支路 $E_{\text{sem}}$ + 深层四段式导语-正文叙事偏移支路 $E_{\text{disc}}$）与反事实不变门控**，可在更快吞吐下获得真实的非均匀取证分工与跨域增益；
  2. **几何与校准假设（H2 · 解耦主子空间正交 + 域等权中点锚定 + 留一源域零点校准）**：`A3` 证明精准反事实掩码可将未见域排序推至 `93.405%` AUROC，但全配对带编码器反传的 `ortho_w`（`G1`）虽修复零点偏移却误伤 `-0.783pp` AUROC。采用**截断编码器梯度的方差加权 Top-$3$ 主干扰子空间正交（`PS-Ortho`）+ 域等权类中心中点截距锚定（`Midpoint-Anchor`）+ 纯源验证留一源域门控零点/温度联合校准（`LOSO-Cal`）**，可在保住高 AUROC 的同时消除未见域决策边界偏移。
- **登记变体谱系**：
  - `cirm_v3_hetero_forensic_only_v1`（代号 `V3_hetero`，父版本 `cirm_v2_ablation_a0_plain_lora_r32`）
  - `cirm_v3_ps_ortho_loso_only_v1`（代号 `V3_debiased`，父版本 `cirm_v2_ablation_a0_plain_lora_r32`）
  - `cirm_v3_full_forensic_cal_v1`（代号 `V3_full`，父版本 `cirm_v2_b32_anchored_r16_v1`）
  - `baseline_ft_erm_fulltext_v1`（代号 `FT_ERM`，英文 `FineFake` 全参数微调全文基线）

---

## 2. 文件修改白名单（契约第 2 项）

仅在基于 `NEW_MAIN_SHA` 的独立任务分支 `codex/issue-<N>-cirm-v3-bilingual` 中新增以下文件（复用 `issue10` / `issue15` 公共只读组件，严禁修改 `issue10/*`、`issue15/*`、`CIRM-FND/champion.yaml` 或共享 `data/` 资产）：
- `cirm_v3/__init__.py`
- `cirm_v3/model.py`
- `cirm_v3/calibration.py`
- `cirm_v3/plan.py`
- `cirm_v3/preflight.py`
- `cirm_v3/runner.py`
- `cirm_v3/console.py`
- `cirm_v3/eval_bilingual.py`
- `scripts/launch_cirm_v3_console.ps1`（如有需要，与 `issue15` 同构独立启动器）
- `tests/test_cirm_v3.py`
- `reports/issue-<N>/task_contract.md` 及 `reports/issue-<N>/bilingual/*`

---

## 3. 数学公式、张量形状与梯度路径契约（契约第 3 项）

### 3.1 编码器主干（砍除同构 4-Expert FFN MoE）
- 对 `V3_hetero`、`V3_debiased`、`V3_full` 及英文 `A0`：12 层预训练 `RoBERTa`（中文 `hfl/chinese-roberta-wwm-ext`，英文 `FacebookAI/roberta-base`）原始权重与词嵌入 **100% 冻结**（`requires_grad=False`, `embeddings.eval()`）；仅在 `Layers 4..11`（共 8 层）的自注意力 `(query, key, value, output.dense)` 注入 `AnchoredLoRALinear(r=16, alpha=32.0, dropout=0.1)`，在 FFN `(intermediate.dense, output.dense)` 注入**单路** `AnchoredLoRALinear(r=32, alpha=64.0, dropout=0.1)`（`tr_weight=0.0, bal_weight=0.0, orth_weight=0.0`）。
- 对英文 `FT_ERM`：不注入 LoRA，解冻全部 12 层编码器与词嵌入（`encoder_lr = 2e-5`，顶层聚合与分类头 `head_lr = 2.5e-4`，`weight_decay = 0.01`，`grad_checkpointing = True`，`encoder_token_budget = 2048`）。
- 对英文 `G1`：保持 `Issue #10 Stage 2C` 锁定实现（上 8 层 4-Expert Top-2 FFN `LoRA-MoE(r=16)` + `en_subword` Top-200 `CF-Mask` + 全配对 `ortho_w=0.3`，开启执行层 `grad_checkpointing = True, encoder_token_budget = 2048` 防 59 窗口长文溢出）。

### 3.2 异构三粒度取证聚合模块（`HMG-Forensic`，用于 `V3_hetero` 与 `V3_full`）
设每个分窗文本块经 `Layers 4..11` 输出 8 层隐状态列表 $[H_4, \dots, H_{11}]$（每项 $\in \mathbb{R}^{B_c \times T \times 768}$，有效位置掩码 $M \in \{0,1\}^{B_c \times T}$）：

1. **支路 1 — 全局命题语义专家 $E_{\text{sem}}$（与 `A0` 完全同构锚定）**：
   - $X_{\text{sem}} = \text{MultiLayerMix}_8([H_4 \dots H_{11}])$ $\to$ 块内 `QueryAttentionPool` 得块表征 $c_{\text{sem}} \in \mathbb{R}^{B_c \times 768}$ $\to$ 文档级 `CrossChunkAggregator` 得 **$z_{\text{sem}} \in \mathbb{R}^{B \times 768}$**。
2. **支路 2 — 中层去主题均值局部伪影专家 $E_{\text{lex}}$（`Layers 4..7`）**：
   - $X_{\text{mid}} = \text{MultiLayerMix}_4([H_4, H_5, H_6, H_7]).\text{float}() \in \mathbb{R}^{B_c \times T \times 768}$；
   - 显式减去块内有效 token 均值（剥离静态领域/主题背景）：
     $$\bar{x}_{\text{mid}} = \frac{\sum_t M_t X_{\text{mid}, t}}{\max(1, \sum_t M_t)}, \qquad \tilde{X}_{\text{mid}} = X_{\text{mid}} - \bar{x}_{\text{mid}}$$
   - 高锐度显著池化（$\tau_{\text{sharp}} = 0.5$）：$a_{\text{lex}} = \text{softmax}\big(\text{Scorer}_{\text{lex}}(\tilde{X}_{\text{mid}}) / 0.5\big)$（无效位置填 $-10^9$），得块级局部伪影向量 $c_{\text{lex}} = \sum_t a_{\text{lex}, t} \tilde{X}_{\text{mid}, t} \in \mathbb{R}^{B_c \times 768}$；
   - 跨块通过 `QueryAttentionPool` + 残差瓶颈投影 `LN -> Linear(768, 768)` 得 **$z_{\text{lex}} \in \mathbb{R}^{B \times 768}$**。
3. **支路 3 — 深层四段式导语-正文叙事一致性专家 $E_{\text{disc}}$（`Layers 8..11`）**：
   - $X_{\text{deep}} = \text{MultiLayerMix}_4([H_8, H_9, H_{10}, H_{11}]).\text{float}()$；
   - 将每个块内有效长度 $L_i = \sum_t M_{i,t} \ge 1$ 的连续 token 按 `seg_id = floor(4 * pos / L_i)` 划分为 $S = 4$ 个有序叙事子段（若超短块某子段计数为 0，则安全回退填充该块整体均值 $\bar{x}_{\text{deep}, i}$，彻底杜绝除零与 NaN），每个块仅向桶外输出紧凑张量 $U_{\text{chunk}} \in \mathbb{R}^{B_c \times 4 \times 768}$；
   - 对具有 $C_b \ge 1$ 个块的文档 $b$，展平为 $K_b = 4 C_b \ge 4$ 个全篇有序叙事段 $U_b \in \mathbb{R}^{K_b \times 768}$，提取三组跨段不一致特征（FP32）：
     - **导语-正文偏移**：$\Delta_{\text{lead}} = U_b[0] - \frac{1}{K_b - 1}\sum_{k=1}^{K_b-1} U_b[k]$
     - **相邻段落跳变**：$\Delta_{\text{adj}} = \frac{1}{K_b - 1}\sum_{k=0}^{K_b-2} |U_b[k+1] - U_b[k]|$
     - **全篇叙事离散度**：$\sigma_{\text{seg}} = \sqrt{\frac{1}{K_b}\sum_{k=0}^{K_b-1} (U_b[k] - \bar{U}_b)^2 + 10^{-6}}$
   - 经瓶颈网络 `LN(2304) -> Linear(2304, 384) -> GELU -> Dropout(0.1) -> Linear(384, 768)` 输出 **$z_{\text{disc}} \in \mathbb{R}^{B \times 768}$**。
4. **锚定取证门控与防塌缩/去冗余正则**：
   - 各支路独立归一化：$\hat{z}_e = \text{LN}_e(z_e)$，$e \in \{\text{sem}, \text{lex}, \text{disc}\}$；
   - 门控网络 `Linear(2304, 192) -> GELU -> Dropout(0.1) -> Linear(192, 3)`（末层 bias 初始化为 `[+0.6931, 0.0, 0.0]`，使初始门控权重为 `[0.50, 0.25, 0.25]` 稳固锚定在 $E_{\text{sem}}$）：
     $$g = [g_{\text{sem}}, g_{\text{lex}}, g_{\text{disc}}] = \text{softmax}(\text{logits}_g) \in \mathbb{R}^{B \times 3}, \qquad z_{\text{inv}} = g_{\text{sem}}\hat{z}_{\text{sem}} + g_{\text{lex}}\hat{z}_{\text{lex}} + g_{\text{disc}}\hat{z}_{\text{disc}}$$
   - **严禁使用强迫均匀 `[1/3, 1/3, 1/3]` 的 Switch 损失**；仅施加：
     - **最低熵防饿死下界**（`gate_floor_weight = 0.02`）：$\mathcal{L}_{\text{floor}} = \text{ReLU}\big(\log(2.1) - H(\bar{g})\big)$，其中 $\bar{g} = \frac{1}{B}\sum_b g_b$，$H(\bar{g}) = -\sum_{e=1}^3 \bar{g}_e \log(\bar{g}_e + 10^{-8})$（只要有效专家数 $\ge 2.1$ 即为 `0` 惩罚，允许非对称专精！）；
     - **辅助取证支路去相关**（`forensic_orth_weight = 0.02`）：对批中心化后的 $\tilde{z}_{\text{lex}}, \tilde{z}_{\text{disc}}$ 惩罚平均余弦平方 $\frac{1}{B}\sum_b \cos^2(\tilde{z}_{\text{lex}, b}, \tilde{z}_{\text{disc}, b})$；
     - 在开启双视图（`V3_full`）时，对主视图与反事实掩码视图的 `doc_gates` $g$ 施加路由不变性损失 $\mathcal{L}_{\text{cons\_route}} = D_{\text{JS}}(g_{\text{clean}} \,\|\, g_{\text{cf}})$（权重 `0.05`）。

### 3.3 解耦主子空间正交（`PS-Ortho`）+ 域等权中点锚定（`Midpoint-Anchor`）+ `LOSO-Cal`（用于 `V3_debiased` 与 `V3_full`）
1. **严格截断编码器梯度更新 EMA 质心**：
   - 使用 **`out.h_norm.detach()`**（FP32）按 `momentum = 0.95` 更新源域×类别 EMA 质心 $\mu_{d, y} \in \mathbb{R}^{768}$（**`detach()` 确保正交与中点正则仅优化分类超平面 $(w, b)$，0 梯度回传扭曲编码器特征空间，完整保住 `CF-Mask` 的高 AUROC！**）。
2. **方差加权 Top-$3$ 主干扰子空间正交（`PS-Ortho`，权重 `ps_ortho_weight = 0.25`，第 1 轮后线性开启）**：
   - 对每个类别 $y \in \{0,1\}$，对当前已有 EMA 质心的源域集合 $D_y$（$|D_y| \ge 2$）计算类内域偏移行向量 $\Delta_{d, y} = \mu_{d, y} - \frac{1}{|D_y|}\sum_{d' \in D_y}\mu_{d', y}$，拼成矩阵 $M \in \mathbb{R}^{m \times 768}$（`detach` 状态）；
   - 在 FP32 下对小 Gram 矩阵 $G = M M^\top \in \mathbb{R}^{m \times m}$ 调用 `torch.linalg.eigh(G)`，取最大的 $r = \min(3, m)$ 个且特征值 $\lambda_j > 10^{-6}$ 的主分量，恢复单位主干扰轴 $u_j = \frac{M^\top v_j}{\sqrt{\lambda_j}}$（`detach`）：
     $$\mathcal{L}_{\text{PS-ortho}}(w) = \frac{\sum_{j=1}^{r} \lambda_j (\hat{w}^\top u_j)^2}{\sum_{j=1}^{r} \lambda_j + 10^{-6}}, \qquad \hat{w} = \frac{w}{\max(\|w\|_2, 10^{-6})}$$
3. **域等权类中心中点截距锚定（`Midpoint-Anchor`，权重 `midpoint_weight = 0.05`，第 1 轮后线性开启）**：
   - 对同时拥有真假 EMA 质心的源域 $d \in D_{\text{pair}}$，计算平均域中点 $\bar{m} = \frac{1}{|D_{\text{pair}}|}\sum_{d \in D_{\text{pair}}} \frac{\mu_{d,0} + \mu_{d,1}}{2}$（`detach`）：
     $$\mathcal{L}_{\text{mid}}(w, b) = \left(\frac{w^\top \bar{m} + b}{\max(\|w\|_2, 10^{-6})}\right)^2$$
4. **选模后纯源域留一域自验证零点与温度联合校准（`LOSO-Cal`，位于 `cirm_v3/calibration.py`）**：
   - 训练期与选模期仍严格按 `source_val` 原始 `domain_macro_f1`（阈值 `0.5`，平局比 `-bce`）选出 `best.pt`（从 `single_epoch / top3_soup / top5_soup` 择优）；
   - 在锁定 `source_lock.json` 阶段（`allow_target=False`），仅使用 `source_val` 的预测 logits $z$ 与源域标签：
     1) 先拟合正温度 $T_{\text{src}} > 0$（最小化 `source_val` NLL）；令缩放后源域 logits 为 $\tilde{z} = z / T_{\text{src}}$；
     2) 对 `V3_debiased` 与 `V3_full`，在网格 $\mathcal{G}_\tau = \text{linspace}(-0.60, +0.60, 121)$（步长 `0.01`）上执行 **留一源域交叉验证（LOSO-CV）**：对每个源域 $d \in \{1 \dots K_s\}$，在其余 $K_s - 1$ 个源域上最大化正则化域等权 Macro-F1 $\frac{1}{K_s-1}\sum_{d' \neq d}\text{MacroF1}_{d'}(\tilde{z} \ge \tau) - 0.01\,\tau^2$ 得 $\tau^{(-d)}$，并在留出的伪未见源域 $d$ 上评测 $\text{MacroF1}_d(\tilde{z} \ge \tau^{(-d)})$；
     3) **自验证安全门**：仅当 $K_s$ 个留出源域的平均 LOSO Macro-F1 严格优于默认零阈值（$\overline{\text{F1}}_{\text{LOSO}} > \overline{\text{F1}}_{\tau=0} + 0.0005$）时，才在全量 $K_s$ 个源域上按同一正则化目标锁定 $\tau_{\text{src}}$；否则自动锁定 $\tau_{\text{src}} = 0.0$！
     4) 测试期零样本校准后 logit 定义为 $z_{\text{cal}}(x) = \frac{z(x)}{T_{\text{src}}} - \tau_{\text{src}}$，判定规则 $\hat{y} = \mathbb{I}[z_{\text{cal}}(x) \ge 0]$（同时在 `metrics_target_test.json` 中并列记录未平移 `tau=0` 的原始指标，实现零额外训练成本的校准净收益拆解！）。

---

## 4. 锁定 51 项中英双语运行矩阵（契约第 4 项）

全部运行固定 `seed = 2021, split_seed = 2021, batch_size = 32, sampler_gamma = 0.0 (single-pool natural sample_mean)`：

### 第一板块：中文 `Weibo21` 全 9 折（`weibo21_lodo_v1`，共 `9 × 3 = 27` 项，直接配对复用已归档的 `A0, A1, A2, A3, G1`）
公共日程与 `Issue #10/#15` 完全一致：`max_epochs=24, patience=6, min_delta=0.0005, cosine_epochs=18, warmup_ratio=0.08, min_lr_ratio=0.05, adapter_lr=2.5e-4, encoder_token_budget=4096, long_checkpoint_tokens=6000`。按每折 `V3_hetero -> V3_debiased -> V3_full` 顺序排列：
1. **`V3_hetero`**：`A0` 单路主干 + `HMG-Forensic` 三粒度取证专家（单视图 BCE，`enable_view2=False, ps_ortho_weight=0.0, midpoint_weight=0.0, use_loso_tau=False`）；
2. **`V3_debiased`**：`A0` 单路主干 + 标准 `A0` 聚合 + `cjk_bigram` Top-150 `CF-Mask`（25% 子批，`cons_pred=0.15`）+ `PS-Ortho (0.25)` + `Midpoint-Anchor (0.05)` + `LOSO-Cal`；
3. **`V3_full`**：`A0` 单路主干 + `HMG-Forensic` 三粒度取证专家 + `cjk_bigram` `CF-Mask`（`cons_pred=0.15, cons_route=0.05`）+ `PS-Ortho (0.25)` + `Midpoint-Anchor (0.05)` + `LOSO-Cal`。

### 第二板块：英文 `FineFake` 全 6 折（`finefake_lodo_v1`，共 `6 × 4 = 24` 项）
公共日程：`max_epochs=16, patience=5, min_delta=0.0005, cosine_epochs=14, warmup_ratio=0.08, min_lr_ratio=0.05`（约 `320 步/轮 × 16 轮 = 5,120 步`）。按每折（`business, conflict, entertainment, health, politics, society`）`FT_ERM -> A0 -> G1 -> V3_full` 顺序排列：
1. **`FT_ERM`**：全参数解冻 `roberta-base`（`encoder_lr=2e-5, head_lr=2.5e-4, grad_checkpointing=True, encoder_token_budget=2048`）+ 标准全文层级池化 + 单视图 BCE；
2. **`A0`**：100% 冻结 `roberta-base` + 上 8 层单路 LoRA (`r_attn=16, r_ffn=32`) + 标准全文层级池化 + 单视图 BCE（`encoder_token_budget=4096, long_checkpoint_tokens=4096`）；
3. **`G1`**：`CIRM-FND v2` 完整版（上 8 层 4-Expert Top-2 FFN `LoRA-MoE(r=16)` + `en_subword` Top-200 `CF-Mask` + 全配对 `ortho_w=0.3`，`grad_checkpointing=True, encoder_token_budget=2048`）；
4. **`V3_full`**：`CIRM-FND v3` 完整版（冻结 `roberta-base` + 单路 LoRA + `HMG-Forensic` + `en_subword` Top-200 `CF-Mask` + `PS-Ortho` + `Midpoint-Anchor` + `LOSO-Cal`，`encoder_token_budget=4096, long_checkpoint_tokens=4096`）。

---

## 5. 前置门禁测试与资源预算约束（契约第 5–7 项）

1. **`pytest` 门禁（`tests/test_cirm_v3.py`）**：
   - 验证 `V3_* / A0 / G1` 的 12 层底座与词嵌入零漂移（`emb_delta == 0.0, base_encoder_max_delta == 0.0`），以及 `FT_ERM` 全层梯度正常流动；
   - 验证 `HMG-Forensic` 在极短块（2–3 tokens）、单块文档（`C=1`）与超长多块文档（`C=59`）下输出有限、无 NaN、初始门控为 `[0.50, 0.25, 0.25]` 且 `doc_gates` 完整写入源验与目标预测记录（修复 Stage A 丢弃目标域路由诊断的缺憾）；
   - 验证 `PS-Ortho` 与 `Midpoint-Anchor` 对 `h_norm` 的梯度严格为 `0`（完全 `detach`），且仅对 `classifier.linear.{weight, bias}` 产生有限梯度；
   - 验证 `LOSO-Cal` 严格阻断 `target_test` 访问，且当合成源域无统一偏移时自动回退 $\tau_{\text{src}} = 0.0$。
2. **GPU 显存与极端长文预检（`<= 900s` GPU 预算）**：
   - 在 `Weibo21/disasters` 上对 `V3_hetero, V3_debiased, V3_full` 各跑 2 步训练；
   - 在 `FineFake/business` 上**强制将全集最长 59 窗口（29,919 tokens）源域文档选入第 1 个预检 batch**，对 `FT_ERM, A0, G1, V3_full` 各跑 2 步前向+反传+优化步，确认峰值分配显存稳居 `< 14.5 GiB`（零 WDDM 共享内存换页）后彻底丢弃预检权重！
3. **存储与预算护栏**：
   - 新增存储上限设为 `22 GiB`（保留 `25 GiB` 空闲磁盘底线）；`FT_ERM` 检查点以 `bfloat16` 保存并在新鲜重载测试中使用一致精度确保 `reload_max_abs_logit_diff == 0.0`；单项正常 `completed` 且 `best.pt` 通过新鲜重载校验后，记录 `last_sha256` 并清理该项仅供中途断点恢复的 `last.pt`（将全 51 项总检查点体积压控制在 `~3.2 GiB` 以内；若中途异常中断则完整保留 `last.pt` 供 `max_retries_per_run = 1` 断点恢复）。
   - GPU 总预算上限：训练含预检 **`129,600s`（`36.0h`）** + 唤醒后一次性评测 **`7,200s`（`2.0h`）** = `136,800s`（`38.0h`）。
   - 独立可见终端：通过 `Explorer -> conhost` 启动禁用 `QuickEdit` 的可见控制台，5 分钟内确认第 1 项跑过 `step >= 10` 后写妥 `launch_receipt.json`，推送分支并在新 Issue 留档远端启动回执后立即结束本轮交还（`launch_and_handoff`）。
4. **预声明评价与晋升边界**：
   - 主评价指标：`Weibo21` 9 折域等权 Macro-F1 与 `FineFake` 6 折域等权 Macro-F1（20,000 次样本配对 Bootstrap + 精确折级符号翻转检验，同时对 `FineFake` 输出 `fine_grained_label 0..5` 细粒度造假类型召回率拆解与三支路取证门控权重分布）；
   - 本轮启动与评测默认归档为 Draft PR，`champion.yaml` 是否更新留待中英双语全部 51 项评测完成后由用户拍板。
