# Issue #22 · M5 · task_revision 1

[Codex 接手转录] task_revision 1 · M5 · launch_and_handoff · base b2c2c20d719a4be676e59e386599cb20a6f8f52e。2026-12-23 用户回复“选项1”同意普通合并 #20、停止改架构并补齐英文基线和三个训练种子。以下为山海工程书与执行委托中的有限配置，非用户逐字指令。独立分支 codex/issue-22-finefake-table-completion，工程书与验收见 reports/issue-22/task_contract.md。

finefake_lodo_v1，固定 split_seed=2021，B32，六折 business/conflict/entertainment/health/politics/society。先跑 V3_debiased 6 项，再按折跑 EANN_Text、MDFEND、PlainMoE、VREx、GroupDRO 30 项，均 seed 2021。随后 2022、2023 各 18 项 FT_ERM/A0/G1。只读绑定 #19 的 24 项。源选、16 轮上限、耐心 5。59 窗口预检 6×2 步，峰值 <14.5 GiB，重载差为零，1200s 内。含预检 194400s，评测另限 7200s，新增 20 GiB，空闲下限 25 GiB，每项最多一次恢复。门禁不通过即停。独立可见终端，禁 QuickEdit，首项满 10 步交还。用户再次唤起后才锁定全部源拟合、一次目标评测、统计与归档。已观察目标不作独立确认，不晋升，Draft PR 待审。

工程书原件 SHA-256 b565890e4b22dbe8414bfa4ea0d2c517ad8b0f5e9f90d7e825a0b029cfe63f64。下附原文，Phase 0 已由 #20、#21 普通合并完成。仅新增白名单文件，沿用 #19 模型及封存的五项基线。以六折域等权 Macro-F1 为主，报告各法与 FT_ERM 的配对差及 G1 对 A0，不按目标结果调参。区间跨零或跨种子方向不一致时保留不确定性。固定模型样本重采样不代表训练方差，检验未校正。按失败、超限或完成停止。断电恢复在无存活 worker 时按本次 live 时间加 30 秒结算，上限为当前时刻和截止时间，缺失可靠时间则保守计费。正式训练不混用预检的 source_val 长文。归档包括失败和负结果，默认不变。

在本工作树使用锁定环境 python -B -m pytest tests/test_finefake_completion.py，依次运行 python -B -m finefake_completion.preflight、提交实现、python -B -m finefake_completion.plan、提交封版、发布草稿，再执行 powershell -NoProfile -ExecutionPolicy Bypass -File scripts/launch_finefake_completion_console.ps1。再次唤起并核实终态后才运行 python -B -m finefake_completion.eval_completion --after-user-resume。

---

# FineFake 英文主表基线补齐与 3-Seed 确认（CCF-B / 硕士大论文实验封顶）《工程书》

> [!IMPORTANT]
> **治理与双模型执行边界（`COLLABORATION.md v0.4`）**
> - **方案设计与源码审计**：山海（Antigravity Gemini / `SCI-Skills 5.0.2`，严格只读）
> - **代码实现与独立终端队列执行**：Codex（`gpt-6.3-astra`，`reasoningEffort: high`，T3 独立工作树 `isolation: "worktree"`）
> - **用户明确授权范围**（2026-12-23 选择 `选项1`）：
>   1. **Phase 0（`main` 普通合并收口）**：以 `--merge` 普通合并（禁用 `--squash` / `--rebase`）将 `Issue #19`（[Draft PR #20](https://github.com/MrLi258/CIRM-FND/pull/20)，head `4c2936fa7dabbf026371f5961a7400061973e435`）并入 `main`，保持 `CIRM-FND/champion.yaml` 字节级不变，刷新研究交接总账并关闭 `Issue #19`；
>   2. **Phase 1（英文 `FineFake` 主表基线补齐与 3-Seed 最终确认）**：不改主模型架构，从最新 `origin/main` 切出新任务分支，完成 **72 项 `FineFake` 6 折 LODO 封顶矩阵**（5 个经典跨域/多域基线 + `V3_debiased` 轻量无路由版 + `FT_ERM / A0 / G1` 的 `seed 2022, 2023` 三种子补齐），跑通 59 窗口极端长文预检后在禁用 `QuickEdit` 的独立可见终端启动队列并执行 `launch_and_handoff` 交还。

---

## 0. Phase 0：`Issue #19` 普通合并收口规范

1. 将 [Draft PR #20](https://github.com/MrLi258/CIRM-FND/pull/20) 转为 Ready 并以 `--merge` 普通合并并入 `main`，完整保留执行提交 `e2b212e058d337c4334ac9e84ae44c0380dac93b`、封版提交 `25039c7e8771faaf324f496fb9107e8c343d4137` 及 4 个 `arch/*` 固定标签；
2. 更新 `docs/research_handoff/{DECISIONS.md, OPEN_QUESTIONS.md, JOURNAL.md}`（如实记录 `Issue #19` 中 `H1` 外挂异构头被证伪、`V3_debiased` 轻量去偏有效、`FineFake` 6 折双语验证通过，以及正式停止模型结构搜索、转入英文基线与 3-seed 主表封顶的决定），扩展 `scripts/refresh_research_handoff.py` 纳入 `Issue #19` 摘要段落，以 `--asset-root D:\course_files\mentor_group\graduate_paper\experiments` 刷新 `CURRENT_STATE.md` / `HANDOFF_CURRENT.md` / `evidence.json` 并通过普通合并 PR 并入 `main`；
3. 确认 `CIRM-FND/champion.yaml` SHA-256 仍为 `dc0043f0d58c6e6064aa2916792790d0d0020cc835e7227d9f7c9b91caa95d1c`，向 `Issue #19` 回写合并 SHA 后关闭 `Issue #19`，远端读回最新 `origin/main` SHA（记为 `NEW_MAIN_SHA`）。

---

## 1. 科学目标与谱系身份（契约第 1 项）

- **`sci_skills_stage`**：`M5`（CCF-B 与硕士学位论文双语主表对称补全及跨种子确认）
- **`base_commit`**：Phase 0 收口后的 `origin/main`（`NEW_MAIN_SHA`）
- **核心验证目标**：
  1. **主表基线对称性（对标 `Weibo21` `finetune_fulltext_v1` 全文微调基线群）**：在 `FineFake` 6 折 LODO（`seed=2021, B=32`）上检验五大经典范式——域对抗 `EANN-Text`（KDD'18）、多域门控专家 `MDFEND`（CIKM'21，`unseen_mean_domain=True`）、无域 ID 外部多专家 `PlainMoE`、风险外推 `V-REx`（ICML'21）与最坏域分布鲁棒 `GroupDRO`（ICLR'20），连同无路由轻量去偏版 `V3_debiased`；
  2. **跨种子稳定性（对标 `Weibo21` `Stage 2C` 3-Seed 确认）**：固定 `split_seed=2021`，在 `FineFake` 6 折上补跑 `FT_ERM`、`A0`、`G1` 的训练种子 `2022` 与 `2023`（只读复用 `Issue #19` 已核验的 `seed=2021` 18 项结果，构成 `3 模型 × 6 折 × 3 种子 = 54 项` 完整三种子均值 ± 样本标准差对比）。

---

## 2. 文件修改白名单（契约第 2 项）

仅在基于 `NEW_MAIN_SHA` 的独立任务分支 `codex/issue-<N>-finefake-table-completion` 中新增以下文件（严禁修改 `issue10/*`、`issue15/*`、`cirm_v3/*`、`finetune_fulltext/*`、`reports/dual_domain_20261112/runtime_source/*`、`CIRM-FND/champion.yaml` 或共享 `data/`）：
- `finefake_completion/__init__.py`
- `finefake_completion/baselines.py`
- `finefake_completion/plan.py`
- `finefake_completion/preflight.py`
- `finefake_completion/runner.py`
- `finefake_completion/console.py`
- `finefake_completion/eval_completion.py`
- `scripts/launch_finefake_completion_console.ps1`
- `tests/test_finefake_completion.py`
- `reports/issue-<N>/task_contract.md` 及 `reports/issue-<N>/completion/*`

---

## 3. 模型、采样、精度与检查点重载契约（契约第 3 项）

### 3.1 五大全文微调经典基线（`EANN_Text, MDFEND, PlainMoE, VREx, GroupDRO`）
严格复用仓内 `finetune_fulltext/{encoding,heads}.py` 与封存下游源码 `reports/dual_domain_20261112/runtime_source` 的数学定义（保持与 `Weibo21` `finetune_fulltext_v1` 100% 同构）：
- **全文分窗编码器**：`OnlineEncoder`（`FacebookAI/roberta-base`，`dtype="bfloat16"`, `token_budget=2048`，训练期每微批启用 `checkpoint(use_reentrant=False)`，不截断任何正文 token）；
- **下游头与目标函数（`num_domains = 5`）**：
  - `EANN_Text` (`model_id="eann_text"`): `TextCNN(768)` $\to$ `mlp(320, 384, 1)` + `0.1 * scale * CE(domain_head(GRL(z)), d)`；
  - `MDFEND` (`model_id="mdfend"`, `unseen_mean_domain=True`): 注意力池化 + `domain_embedding(d)`（源域取 `0..4` 嵌入；测试期 `d=-1` 自动取 5 个源域嵌入均值 `weight.mean(0)`）路由 5 个线性卷积 `TextCNN` 专家 + `BatchNorm1d(384)` MLP 分类头，纯 BCE 目标；
  - `PlainMoE` (`model_id="plain_moe"`): 正文 `mean_pool` 路由 5 个 `TextCNN(768)` 专家 + `Linear(320, 1)`，纯 BCE 目标；
  - `VREx` (`model_id="vrex"`, `backbone="erm"`): `mean_pool` + `Linear(768, 1)`，域等权源风险均值 `+ scale * Var_d(R_d)`（`unbiased=False`）；
  - `GroupDRO` (`model_id="groupdro"`, `backbone="erm"`): `mean_pool` + `Linear(768, 1)` + 注册 buffer `log_q`（$\eta=0.01$ 指数更新最坏源域权重）；
- **平衡源域采样与日程**：
  - 统一采用 5 源域平衡采样器 `BalancedSampler`（`batch_size = 32`，每批固定覆盖全部 5 个源域 `[7, 7, 6, 6, 6]` 轮转余数，**杜绝 `VREx / GroupDRO` 出现空域 `NaN`**）；
  - 优化器：fused `AdamW`（编码器 `encoder_lr = 2e-5`，下游头 `lr = 3e-4`，`weight_decay = 0.01` 排除 `ndim < 2` / `bias` / `norm`，`grad_clip = 1.0`）；`max_epochs = 16, patience = 5`；`warmup_epochs = 1, ramp_epochs = 2` 控制 `scale` 从 `0 -> 1` 线性爬升；
- **零误差快照与 Buffer 保存硬契约（防 `MDFEND BatchNorm1d` 重载失配！）**：
  - 五个经典基线均按 `Weibo21` `finetune_fulltext` 口径采用 `single_epoch` 源验证选模（`source_val` 原始 `domain_macro_f1` 优先，平局取较小 `bce`）；
  - `snapshot_state_dict(model)` **必须同时保存全部参数与全部 `named_buffers()`**（如 `MDFEND` 的 `BatchNorm1d.running_mean / running_var / num_batches_tracked` 和 `GroupDRO` 的 `log_q`）：其中 `encoder.*` 浮点参数存为 CPU `bfloat16`（单模型仅 `~248 MiB`），`head.*` 参数与全部 buffers 保持原始 `float32 / int64` 精度；每轮源验证前先将量化后快照拷入模型评测完再恢复 FP32 主权重继续训练，从而保证新鲜实例重载 `best.pt` 时 **`reload_max_abs_logit_diff == 0.0`**！

### 3.2 `V3_debiased`（`seed=2021`）与 `FT_ERM / A0 / G1`（`seeds=2022, 2023`）
- **完全复用 `cirm_v3` 已锁定实现与超参数**：
  - `V3_debiased` (`seed=2021`): `cirm_v3.plan.config("V3_debiased", fold, "finefake")`（若 `cirm_v3.plan.EN` 未列 `V3_debiased`，在 `finefake_completion/plan.py` 中构造与 `cirm_v3` 逐字段一致的 `FineFake V3_debiased` 配置：`max_epochs=16, patience=5, cosine_epochs=14, encoder_token_budget=4096, long_checkpoint_tokens=4096, cf_mode="en_subword", cf_lexicon_top_k=200, ps_ortho_weight=0.25, midpoint_weight=0.05, use_loso_tau=True`）；
  - `FT_ERM, A0, G1` (`seed in {2022, 2023}`): 与 `Issue #19` 对应 `seed=2021` 配置**除 `seed`（`2022` / `2023`，内部采样器与 `cf_rng = seed + 2027` 随 `seed` 派生，`split_seed` 恒定 `2021`）外其余所有字段 100% 逐字相同**！

---

## 4. 锁定 72 项运行矩阵与排序策略（契约第 4 项）

全部运行基于 `finefake_lodo_v1`（`split_seed = 2021`，6 折顺序 `business, conflict, entertainment, health, politics, society`），按以下三段有序排列：
1. **第一段（`[1..6]`, `6` 项，`seed=2021`）**：`V3_debiased` 全 6 折（预计 `~3.0h`，率先补齐双语无路由去偏消融行）；
2. **第二段（`[7..36]`, `30` 项，`seed=2021`）**：按折成组运行五大经典基线 `EANN_Text -> MDFEND -> PlainMoE -> VREx -> GroupDRO`（预计 `~11.5h`，跑完即拥有完整的 `seed=2021` 10 模型英文大表）；
3. **第三段（`[37..72]`, `36` 项，`seeds 2022 & 2023`）**：先跑完 **`seed = 2022` 全 18 项**（6 折 × `[FT_ERM, A0, G1]`），再跑完 **`seed = 2023` 全 18 项**（6 折 × `[FT_ERM, A0, G1]`）（预计 `~21.8h`，连同只读复用的 `Issue #19` `seed=2021` 18 项，完整锁定 54 项 3-Seed 确认矩阵）。

---

## 5. 前置门禁测试、预算护栏与评价边界（契约第 5–7 项）

1. **单元测试门禁（`tests/test_finefake_completion.py`）**：
   - 验证五大基线前向/反向梯度正常，`MDFEND` 在 `d = -1`（未见目标域）下准确回退至 5 源域均值嵌入且 `BatchNorm1d` 快照重载 `reload_max_abs_logit_diff == 0.0`；
   - 验证 `GroupDRO` `log_q` 随训练步单调更新并随 `best.pt / last.pt` 精确恢复；验证 `BalancedSampler` 在 `B=32, num_domains=5` 下每批每域样本数 $\ge 6$；
   - 验证 `V3_debiased` 冻结底座零漂移（`emb_delta == 0.0, base_encoder_max_delta == 0.0`），以及断电恢复时 `GPULedger` 基于 `live.json` 最后时间戳（`+30s` 缓冲）精准结算中断阶段耗时、不虚扣关机空档时间。
2. **59 窗口极端长文 GPU 预检（`<= 1,200s` GPU 预算）**：
   - 在 `FineFake/business` 上强制将 `29,919` tokens（`59` 窗口）最长文档放入第 1 批（仅用于丢弃权重的压力测试），对 `EANN_Text, MDFEND, PlainMoE, VREx, GroupDRO, V3_debiased` 共 6 类新增运行路径各执行 2 步训练 + 新实例快照重载校验，确认峰值分配显存 `< 14.5 GiB` 且 `reload_max_abs_logit_diff == 0.0` 后彻底清理预检权重。
3. **资源预算与 `launch_and_handoff` 约束**：
   - 训练含预检总 GPU 上限：**`194,400s`（`54.0h`）**（较实测预估 `~36.3h` 留足 `+17.7h` 安全裕度）；唤醒后一次性目标评测上限：**`7,200s`（`2.0h`）**；`max_retries_per_run = 1`；
   - 本轮新增存储上限：**`20.0 GiB`**（`25.0 GiB` 空闲底线；单项 `completed` 且 `best.pt` 重载核验通过后清理 `last.pt`，全部 72 份 `best.pt` 合计约 `11.8 GiB` 本地完整保留）；
   - 独立可见终端：通过 `Explorer -> conhost` 拉起禁用 `QuickEdit` 的可见控制台，验证第 `[1/72]` 项 `step >= 10` 且 `target_once.lock == 0` 后发布远端启动回执并立即交还。
4. **唤醒后一次性评测与统计汇总**：
   - 72 项全部 `TRAINING_COMPLETE` 后，先锁定 72 项 `source_lock.json`（全方法拟合源域温度 $T_{\text{src}}$，`V3_debiased` 额外经自验证安全门拟合 $\tau_{\text{src}}$），再排他认领 `target_once.lock` 一次性评测 `target_test`；
   - 合并只读复用的 `Issue #19` `seed=2021`（`FT_ERM, A0, G1, V3_full` 24 项），产出完整的 **`FineFake` 10 方法主表 + `FT_ERM / A0 / G1` 三种子（`mean ± sample SD` 与 3-seed 概率集成单列）确认表 + 细粒度造假类别 (`0..5`) 拆解 + 20,000 次配对 Bootstrap 与 64 种折级符号翻转显著性检验**，交付 Draft PR 待审，不自动修改 `champion.yaml`。
