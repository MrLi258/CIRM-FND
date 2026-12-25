# 已确认的研究和运行决定

## 2026-12-25　Issue #22 FineFake 留一域归档与收单

用户在主会话明确要求“ok，如果Issue#22的任务完成了就把对应的PR和issue都合并结束吧”。核验[修订 1](../../reports/issue-22/task_contract.md)和[训练与终评账本](../../reports/issue-22/completion/training_receipt.json)后，将 [PR #23](https://github.com/MrLi258/CIRM-FND/pull/23) 以普通合并（`--merge`）纳入 main，合并提交 `5e7fa96a6c14b502b0960a6c964466d317ddfbf3`。按完成处理 [Issue #22](https://github.com/MrLi258/CIRM-FND/issues/22)。

FineFake 六折共 96 个模型，新增 72 项，复用 #19 的 24 项。[三训练种子单模型域等权 Macro-F1](../../reports/issue-22/completion/completion_summary.md)（均值 ± 样本标准差）为 G1 76.862 ± 0.486% > A0 76.328 ± 0.312% > FT_ERM 75.476 ± 0.317%。目标域此前已观察，均值排序仅作探索性描述。保留 [champion.yaml](../../CIRM-FND/champion.yaml) 的 `proposed_v1`（`metadata_only`），晋升 G1 须另有明确决定。未授权新实验。

## 2026-12-23　Issue #19 双语评测与英文补表

用户于 2026-12-23 回复“选项1”，普通合并 #20，停止架构搜索，保留现有 champion。下一轮只补 FineFake 六折经典基线、无路由 V3_debiased 及 FT_ERM/A0/G1 的 2022、2023 训练种子。已观察目标仅用于探索及跨种子稳定性分析。

Weibo21 的 V3_hetero 比 A0 低 0.979 个 Macro-F1 百分点，反驳本次 H1 增益预期。轻量 V3_debiased 验证了无路由方案的可行性，但相对 A3 的 F1 提高 0.747 个百分点、AUROC 下降 1.180 个百分点，未满足联合判据。FineFake 六折迁移评测完成，A0 比 FT_ERM 高 0.940 个百分点，折级精确 p=0.4375，单种子不足以确认稳定优势。

## 2026-12-22　Issue #15 Stage A 与 FineFake 六主题准备

用户批准以普通合并保留 Stage A 与 FineFake 历史，保持 champion.yaml 不变。PR #16 合并于 500220c9f4ad20be54b379cf43d636c75f8a1249，PR #17 合并于 c6f93a57745360306500e57bb6f3ec7945b68316。Stage A 训练执行 cd4b88fd6da631dbc6baf3c02101fc87e53a63f0，四个版本标签指向 cc95d9cd9e9611cf09d1179fd16dbcaec1a7dcaa。
Weibo21 单种子九折 G1 比 A0 域等权 Macro-F1 高 0.804 个百分点，折级双侧 p=0.214844。专家包单独增益未确立。下一轮从合并后 main 启动 v3 双语单种子比较，中文结果仍属探索。

## 2026-12-20　Issue #10 归档合并入 main 与收单

用户于 2026-12-20 选择“路线A吧”（Codex 转录，Issue #10 修订 6、续训修订 2 收尾），批准按 #11 → #13 → #14 顺序用普通合并提交将归档纳入 `main`，保留执行 SHA 和固定 `arch/*` 标签，在本机刷新交接快照，远端核验后回执并关闭 [Issue #10](https://github.com/MrLi258/CIRM-FND/issues/10)。

G1 在参考 Weibo21 目标域结果后入选，九折三种子单模型域等权 Macro-F1 为 85.552% ± 0.718%，未达到预设的 86% 门槛。三种子概率集成单列。Stage 2C 登记为 `default_promotion: not_promoted`，沿用 `champion.yaml` 的 `proposed_v1`（`legacy_default_unranked`，`metadata_only`），运行入口不变。下方“待用户决定”为当时记录。

## 2026-12-20　Issue #10 Stage 2C（修订 6，续训修订 2）

用户于 2026-12-20 选择选项 A，授权 PolitiFact 尾程追加 2,700 秒并直通评估和归档。G1 完成 Weibo21 九折三种子与 En-3 三折单种子。Weibo21 域等权单模型 Macro-F1 为 85.552% ± 0.718 个百分点，只有 2021 达到 86%。概率集成 86.038% 单列。保留 Stage 2B 的 G2 源选记录，G1 多种子证据限于探索后的稳定性。默认晋升待用户决定，未改 champion 或运行入口。[执行回传](rounds/2026-12-20_issue10_stage2c_eval.md)。

## 2026-12-19　Issue #10 Stage 2B（修订 5）

源域锁定 G2 的目标域等权 Macro-F1 为 85.43%，Accuracy 为 86.85%。G1 分别为 86.20% 和 87.53%。主候选 86% 门槛判定 NOT_PASSED，双候选总评 PARTIAL。按用户再唤起指令保留两组全部 18 个源选 best 和结果。维持 G2 主候选身份，禁止用本次目标表现回选。当前单种子探索证据仅用于归档，未授权自动扩种、合并或修改默认模型。[本轮回传](rounds/2026-12-19_issue10_stage2b_eval.md)。

## 2026-12-18　Issue #10 Stage 2 Phase A（12 折 seed 2021）完成锁定评测归档，决定暂不追加另两个种子

用户在 2026-12-18 选择推荐方案 A 启动 Stage 2 Phase A（`task_revision=4`，核心执行 SHA `46efe8fde77811aa95ccb20a5be15ab3c68c4cb5`，封存计划提交 `1320238afd53ee3682594dde8a9cb33e1a1babe6`），并在独立训练终端完成后直接指令唤醒后处理：“继续 Issue #10 Stage 2 Phase A，核验全部 12 项训练产物，执行锁定目标域评测与机制诊断，对比历史基线，分析是否突破 86%，并归档结果、决定是否追加另外两个种子”。

- **12/12 项训练与锁定评测完成边界**：离线队列一次完成全部 12 项源训练（`TRAINING_COMPLETE`，0 重试，耗 GPU `2.9244h`），后处理完成一次性目标锁定评测与机制诊断（耗 `1032.0s` = `0.2867h`，端到端总计 **`3.2111h / 4.00h`**）。12/12 项 `best.pt` SHA-256、词嵌入零漂移（`emb_delta == 0.0`）及新鲜重载（`reload_max_abs_logit_diff == 0.0`）全部通过核验。
- **`86.0%` 门槛核验与核心发现**：
  - **Weibo21 全 9 折未突破 `86.0%`**：域等权目标 Macro-F1 = **`83.63%`**（AUROC **`92.54%`**，样本加权 `83.87%`），距 `86.0%` 差 **`-2.37pp`**；超越全部冻结基线（较冻结 CIRM `82.57%` `+1.06pp`、较冻结 PlainMoE `81.78%` `+1.85pp`），但低于历史 9 折最高基线微调 `PlainMoE`（`85.20%`，`-1.56pp`）及 20-epoch 冻结骨干 Stage 1 `M1_loramoe`（同三难折 `82.77%` vs `84.09%`，`-1.32pp`）。代码与训练曲线证据确认主因为 4h 预算压缩将 Weibo21 截断为 `max_epochs=6`（仅 `200–324` 步，为 Stage 1 选模步数 `564–700` 步的 35%–45%）+ `adapter_lr=1.5e-4` + `R-Drop 0.40`，造成零初始化冻结适配器源域欠拟合（三难折源验 F1 较 `M1` 低 `-2.48pp`，4/9 折在 `ep 6/6` 硬上限才达单轮峰值）。
  - **En-3 全 3 折排序创新高而 `gossipcop` 仍受径向 OOD 偏置限制**：三折平均 AUROC 达 **`72.18%`**（较冻结 CIRM `+3.57pp`、较微调 CIRM `+10.07pp`），其中 **`en3/covid` 达 `82.31%` AUROC / `74.10%` F1（全仓全模型最高 AUROC）**，**`en3/politifact` 达 `57.63%` F1 / `65.99%` AUROC（CIRM 全系最高 F1，`l_real` 拉回 `-0.03`）**；但 `en3/gossipcop`（`68.25%` AUROC、`62.86%` oracle F1）因双源域外径向正偏置（`l_real=+2.03, pf=91.2%`）固定阈值 F1 为 `27.66%`，使三折平均 F1 为 `53.13%`。
  - **机制核验通过**：12/12 折零专家塌缩（目标 `effE = 3.67–3.95/4`，4 专家逐一敲除均非零响应）、源验高精度词典 CF 翻转率仅 `0.44%–2.96%`、`ortho_w cos²` 压至 `0.0071–0.0280`，且 12/12 折目标 AUROC 相对 `drop_adapters` 冻结基底均为正收益。
- **扩种与晋升决定**：按预声明准入条件（Weibo21 全 9 折 `≥ 86.0%` 才扩跑 3-seed），**决定不对当前 6-epoch 截断版 `cirm_v2_final_loramoe_v1` 追加 `seed 2022 + 2023`**（避免浪费 ~6.5 GPU 小时重复测量短预算欠拟合状态）。变体已完整归档至 [registry.yaml](../../CIRM-FND/variants/registry.yaml)，`champion.yaml` 保持不变，Draft PR #11 待评审。详见 [Stage 2A 评测报告](../../reports/issue-10/stage2a/stage2a_summary.md) 与 [本轮回传](rounds/2026-12-18_issue10_stage2a_eval.md)。

## 2026-12-18　Issue #10 Stage 1.5 完成评测归档并收敛 Stage 2 候选配方

在独立工作树 `codex/issue-10-cirm-v2-loramoe`（Draft PR #11）完成 Stage 1.5（9/10 项完整收敛 + 1 项 `en3/politifact V2` 于 ep 3 触发 4.50h 预算硬停；10/10 项全量重载 `reload_diff == 0.0`、零专家塌缩 `effE = 3.70–3.94/4`）。跨 Stage 0 / Stage 1 / Stage 1.5 共 37 项实训形成明确归因结论：
- **不采纳全 12 层 93M 基础权重解冻**：Weibo21 三折源验 +2.0pp 但目标 Macro-F1 低于冻结骨干 Stage 1 `M1`（`83.60%` vs `84.09%`）且 ECE 恶化；小源域 `en3/gossipcop` 目标 AUROC 从 `69.80%` 降至 `64.53%`。
- **采纳高精度双字/实体反事实词典 + 分类头域正交 $\mathcal{L}_{\text{ortho-}w}$ + Source-Val Top-3 Soup，永久剔除 LISA 流形 Mixup**：中文双字词典修复 `finance` 单字误伤（`-2.12pp → +0.25pp`）；`ortho_w` 将 `politifact` 推至 `66.01%` AUROC / `51.10%` F1（`V1`）新高并压降 5 折 `cos²` 18%–97%；LISA Mixup 因假新闻流形非凸导致 `disasters` 与 `gossipcop` 排序掉点。
- 两项变体（`cirm_v2_llrd_loramoe_v1`、`cirm_v2_causal_ortho_v1`）已登记至 [registry.yaml](../../CIRM-FND/variants/registry.yaml)，`champion.yaml` 不变。Stage 2 融合方案（`cirm_v2_final_loramoe_v1`：冻结基础权重 + 上 8 层 `(q,k,v,o)` LoRA + 方案 B FFN LoRA-MoE + 精准 CF-Mask + 轻量 `ortho_w` + Top-3 Soup）保持 `proposed`，待用户批准后启动全 9+3 折实测。详见 [Stage 1.5 评测报告](../../reports/issue-10/stage15/stage15_summary.md) 与 [本轮归档](rounds/2026-12-18_issue10_stage15_eval.md)。

## 2026-12-19：启用山海（Antigravity Gemini / SCI-Skills 5.0.2）—Codex 双模型科研协作规范（v0.4）

用户在 2026-12-19 本地 T3 Code 会话中明确批准将 `SCI-Skills 5.0.2`（山海）与现有 GitHub 实验留档体系融合为 `v0.4`，并指定双模型明确分工：“后续出方案写工程书我会让 antigravity 的 gemini 去做，然后具体代码的编辑执行我会让 codex 去做，也就是让两个不同类型的大模型有一个明确的分工，利用好他们各自的优势”，同时拍板先基于 `main` 落盘 `v0.4` 规范 PR，暂不动 `cirm-issue-10` 工作树。本段由 Antigravity Gemini（山海）起草工程书转录，由 Codex 在独立文档分支实施交付。

- **双模型写权限隔离**：Antigravity Gemini（山海 / `SCI-Skills 5.0.2`）承担 `M1–M7` 文献一手核验、方案设计、可执行《工程书》撰写、实验差异与统计评审及论文写作规划，对实验代码、配置与训练队列保持只读；Codex 承担独立 worktree 代码/配置编辑、门禁测试、有限吞吐预检、独立可见终端 `launch_and_handoff` 训练启动、锁定评测与全版本 PR 归档。两者的方案或评审均不自动构成用户计算或合并授权。
- **单一权威总账**：继续以 GitHub（`MrLi258/CIRM-FND`）、`docs/research_handoff/`、`CIRM-FND/variants/registry.yaml` 与 `reports/` 为唯一科研与实验总账；不建立 `.sci-skills/` 平行实验台账，并将 `.sci-skills/` 加入 `.gitignore`。`M6–M7` 论文图表、表格与声明必须硬绑定已归档 `run_manifest.json` 与远端核验 commit SHA。
- **执行细节延续与微调**：延续 `v0.3` 全部授权边界、`launch_and_handoff` 节奏与负结果必归档规则；在 [EXECUTION_POLICY.md](EXECUTION_POLICY.md) `v1.1` 中固化《工程书》前置门禁核验及 Windows 独立可见终端禁用 `QuickEdit` 模式要求。
- **本次发布边界**：本次仅为纯治理文档更新（基准 `21e4f97458aa2fc87081b13d2ed598b32b0f8479`），不授权任何新 GPU 训练或探针计算，不触碰 `cirm-issue-10`（Draft PR #11）及主目录未提交历史快照，不修改 `champion.yaml` 或模型源码，也不伪造 `CURRENT_STATE.md` / `HANDOFF_CURRENT.md` 刷新时间。

## 2026-11-19　Issue #6 科学评审呈现修订

采纳首次评审的逐槽收敛标记修正与分折解释。冻结契约及机器判定继续作为本次科学证据，修订后的报告和交付说明提交 PR #7 第二次复审。[评审及逐项答复](rounds/20261118_issue-6_conditional-mmd/response.md)

## 2026-11-19　Issue #6 修订 1 有限尝试收尾

两折四组均按锁定的源选 best 完成验收。中文 R3 相对 R0 满足三处表征和任务保留的探索性门槛，同时目标 Macro-F1 从 0.8167 降至 0.7835。中文 R2 对 R1、R3 对 R2 均为 `not_supported`。英文三项均为 `inconclusive`。这些逐折结果连同未收敛槽位和失败记录归档。默认晋升为 `not_in_scope`，研究 PR 保持 Draft，待评审。[最终报告](../../reports/issue-6/final/report.md)

## 2026-11-18：Issue #6 类别条件MMD完整有限尝试已定稿

用户在本次网页研究会话明确要求按固定提交 `c88f7bf306ea63ae93adf4cf850f369a8cf957d9` 的 SESSION_PROMPTS 第3节完整指令建立新任务，并直接授权实现、必要检查、有限吞吐预检、指定训练、预声明诊断、分析与全版本归档。由ChatGPT代理转录；精确消息时分未知。授权来自本次用户消息，不来自旧模板发布，也不继承旧Issue剩余预算。

- 新任务为 [Issue #6](https://github.com/MrLi258/CIRM-FND/issues/6)，task_revision=1；完整数学、梯度、初始化、运行矩阵、判据、预算和停止条件见 [固定任务契约](../../reports/issue-6/task_contract.md)。默认旧D独立双映射，R0/R1/R2/R3，仅Weibo21 disasters与En-3 covid、train/split seed2021。
- 最多8项新正式训练（R0/R2/R3两折六项及最多两项匹配R1）；B32严格匹配优先复用旧D，更大B或实质不同公共配方在预留槽内补匹配R1。每折预检≤8候选/20分钟、B32/64/128/256；完整逻辑批可微MMD。
- 每项≤20epoch/patience5、最多一次同科学配置恢复；GPU总48小时，工程分配前置/训练44小时、后处理4小时；用户探针上限512槽/CPU8小时，本轮具体锁定480槽；新增资产20GiB、free25GiB加保存余量。
- 采用launch_and_handoff：本地完成实现/检查/预检/离线准备，在独立可见终端验收真实训练开始后立即交还；用户再次唤起后继续原授权诊断、锁定目标评价、分析和归档。队列不依赖Codex/GitHub持续在线，不能以日志窗口代替实际独立driver。
- 本网页阶段只发布Issue/契约和研究草稿PR，未启动本地训练、未核验当前本机资源或权重。新PR不自动合并，默认不晋升；旧#3/#4和全部证据保留。未来模板变化不扩大本次用户上限。


## 2026-11-18：吞吐优先与独立训练启动后交接（v0.3）

用户在当前网页会话新增两项要求，原话节选：“实验运行的越快越好，不管是通过提高训练batch还是一些其他方法”；“codex把代码实现并且把实验跑起来之后告诉我即可，后续我观察独立终端中的实验进度完成之后我再唤醒codex进行后续工作”；并要求“在开启新会话之前先把这些约定好并调整相应的提示词”。本段由 ChatGPT 代理转录，精确用户消息时分未知，不补造。

- 后续新任务默认采用吞吐优先和 `launch_and_handoff`。一次 Issue 仍承载整轮；Codex 完成实现、必要检查、预算内预检和离线准备，验证独立可见终端中的真实训练开始后结束响应。用户再次唤起后核验状态，继续原范围后处理，不按阶段重复审批。
- 本地每轮源验证、早停、日志、best/last、预算与有限恢复仍自动执行。队列不依赖 Codex/GitHub 持续联网；独立日志窗口不能代替独立训练驱动，不能夸大启动验证范围。
- 在每个新任务明确的有限预检候选和总预算内，允许自主优化微批/token budget/数据路径及逻辑 batch；用端到端吞吐、整轮成本和长文压力选择，不以显存占满为目标。
- 同折比较统一公共配方。下方较早记录的“R1优先复用”依然适用于匹配配置；本次新增要求允许在未来任务预留匹配R1槽位，因提速换了逻辑batch/公共配方时补匹配对照，旧B32结果保留。整批MMD不能替换成微批独立MMD的梯度累积。
- 协作规范更新至v0.3；新增 [EXECUTION_POLICY.md](EXECUTION_POLICY.md)、[SESSION_PROMPTS.md](SESSION_PROMPTS.md)，同步根规则、任务/结果模板和接续入口。数字预算包是未来用户可发送的建议模板，不是本次已运行或继承旧预算。
- 本次仅文档发布；旧Issue #3已关闭、PR #4已归档合并，默认不变。新的MMD Issue仍留到用户下一会话，不训练、不拟合探针、不迁移旧进程，不更新生成快照时间。

## 2026-11-18：旧尝试归档收尾，MMD 留待新会话

用户在当前网页会话认可类别条件MMD作为主要替换方向，并随后要求：“ok，按照你建议的安排先处理旧的Issue和PR”，新的Issue切换会话后操作。此处由ChatGPT代理转录；用户精确消息时分未核验，不补造。本次按已验收旧尝试的归档合并与完成关闭处理，依据该最新收尾指令；原研究评审本身不提供合并授权。原修订1实验契约及证据不回溯改写，新增收尾范围在Issue追记修订2。

- 原[研究评审](https://github.com/MrLi258/CIRM-FND/pull/4#pullrequestreview-5950429609)的归档验收通过，暂无必须补算项；中文机制不支持、英文有限探索支持及路由/探针/单seed等限制保留。归档与默认晋升分开，champion及原执行入口不变。
- MMD改变核心损失，R3还改变约束覆盖范围，应作为后继研究尝试另开一个Issue；R0–R3及实现/训练/分析集中于同一新Issue，不逐阶段拆单。
- R1应复用同一解耦器的类别条件GRL结果：双映射对应D，mask对应C；需核验manifest和资产，不能默认重训或用无条件GRL冒充唯一严格对照。R0先核验是否有匹配结果，R2/R3为新候选。
- 新实验配置、超参数、诊断与总预算仍待下一会话定稿；方向认可不等于未列明计算已获许可。本次不创建新研究Issue，不训练、不改本地队列、不晋升默认。
- 接续材料及科学建议见[下一会话入口](rounds/20261118_issue-3_closeout/NEXT_SESSION.md)。最终交付/合并SHA和完成状态以Issue #3远端收尾回执为准；本次不伪造生成快照刷新。

## 2026-11-18：用户恢复联网，继续完成 Issue #3 收尾

用户直接指令“恢复联网了，请你继续监控并完成后续任务”撤销夜间暂停助手轮询的安排；原完整授权、八项运行和预算不变。今晨读取本地终态，有限计算已于02:27+08:00正常完成，8项训练/诊断/目标全部齐备，无恢复。因此继续保存结果审计、分析、图表、全版本归档及PR/Issue交付，不重新启动计算。实测源/诊断/目标三审计与保护检查通过；中文机制not_supported、英文exploratory_support并伴单专家路由集中，均保留。科学判断是本轮证据解读，不转录为用户批准新实验或默认晋升。最终引用见[本轮回传](rounds/20261117_issue-3_dual_conditional/response.md)，阶段和离线历史不回溯改写。

## 2026-11-17 夜间：Issue #3 停止在线轮询，本地有限流程继续

用户在当前本地会话说明寝室夜间会断网，提出实验跑完后再唤醒 Codex 完成全部余下任务。按此执行：停止反复在线监控，保留已启动的有限本地驱动；原八项及诊断/评价授权和全部预算不变，不暂停/终止训练，不新增第二个驱动、系统服务、定时任务或后台同步。再次唤醒时先核对实际进程、持久化状态、恢复次数和预算，再在原授权内完成后处理与交付。

23:48+08:00 实测驱动仍属 Codex app-server 的进程树；本次未宣称其在应用关闭后独立存活，也未为迁移它而中断当前训练。已说明保留应用和机器运行、计算本身使用本地资产、断网后助手不具备实时异常观察能力。详细状态和再次接手顺序见 [OFFLINE_HANDOFF.md](rounds/20261117_issue-3_dual_conditional/OFFLINE_HANDOFF.md) 与 `reports/issue-3/offline_handoff.json`。这不是研究取消、预算扩展或整轮完成决定。

## 2026-11-17：Issue #3 完整有限尝试已由本地用户指令接手

用户在本地 Codex 会话明确要求：“请接手并执行 MrLi258/CIRM-FND 的 Issue #3”，并要求按清单连续推进实现、CPU/梯度检查、真实数据 smoke、固定八项训练、最佳权重诊断、统一目标评价、分析、全版本归档与 PR。授权由本次用户直接指令提供；Issue 中先前的 ChatGPT 代理转录与本次直接指令分开记录。任务契约见 [Issue #3](https://github.com/MrLi258/CIRM-FND/issues/3)，修订 1，基准 `c483208d46bef1f2e6d46e8f4fa29020b446d766`；冻结接手正文见 [task_contract.md](../../reports/issue-3/task_contract.md)。

- 只执行 A/B/C/D（互补 mask／独立映射 × 无条件／类条件内容域头）在 Weibo21 disasters、En-3 covid 的八项配置；train/split seed 2021、逻辑 B32、微调全文独立分窗、encoder BF16／下游 FP32。关闭反事实构造、路由／预测一致性及专门化目标；A 为 disentangled_moe 语义，不是旧 full。
- 48 GPU 小时包括 smoke、正式训练、提取、评价与恢复；新资产上限 20 GiB、空闲底线 25 GiB 加原子保存余量；每项 smoke 最多 20 steps、正式最多 20 epoch／patience 5、同配置恢复最多一次。源域探针拟合在 Issue 限定清单内已授权，无搜索。
- 已在独立 `codex/issue-3-dual-conditional` worktree 接手；旧训练工作树、终端、队列及检查点不改。旧队列仍占用时记录 `waiting_for_resource`，先完成 CPU 工作，不抢占。
- 全部方法、失败及负结果归档；不增加 seed／折／其他基线，不自动合并、不改 champion 或旧执行入口。两个目标域已被观察，结果为探索性单 seed 证据。
- 阶段转换不重复请示；新增研究建议保持 proposed。后续完成情况以 `reports/issue-3/` 的实际证据及远端回读提交为准，授权不等于训练已执行。

同日本轮执行中，用户进一步明确：“旧的训练进程我已经停掉了……我现在把资源释放给你了”，并表示其他基线需要时再继续。Codex 于 12:30（+08:00）只读核验旧 Python 队列／worker 已退出后，直接进入原授权的真实 smoke；停止旧任务由用户完成，Codex 未终止或删除旧任务／检查点。该资源释放不扩大八项清单、seed、折、时间或存储预算，也不授权自动重启旧基线。

更新日期：2026-11-17（北京时间）。以下记录现有任务的决定和结果使用边界，不代表批准新的实验。

| 已确认的决定 | 交接约定 |
|---|---|
| 专家的研究目标是跨领域通用判别 | 不把五个专家按领域预分配或命名；路由熵、门控权重和聚类只描述行为，不能证明已形成语义能力。 |
| 比较冻结截断版和微调全文版 | 保留原配置、结果和归档；后者允许编码器更新且不截断正文，按编码器窗口分段拼接。两版变更叠加，不能单独归因。 |
| 先覆盖 seed 2021，完整模型优先 | 新版先跑完整 CIRM-FND，再消融，最后基线和参考对照。其他种子的已有结果和可续训状态保留；暂不调度补跑。单种子结果不宣称跨种子稳定。 |
| 允许为吞吐测试增大 batch 和内部并行 | 用实测吞吐和长文显存压力筛选，不把占满显存当作指标。改动逻辑 batch 时单列配置、检查点身份和结果；已开始的作业按其原逻辑 batch 续训。 |
| 正式训练在独立可见终端运行 | 关闭 Codex 不应中止独立终端。若终端退出或电脑重启，核验没有重复进程及最近完整检查点，再续跑；状态文件中的旧 `running` 不等于仍有进程。 |
| 后续与网页版 ChatGPT 只通过 GitHub 交接 | 使用 MrLi258/CIRM-FND 的已推送提交和明确证据路径。旧会话与 Page 仅保留为历史。网页评审须实际写入仓库且经核验后才算回传；只读访问不意味着能够写回或控制本地 Codex。 |

## 评价与记录口径

- 既有协议用源验证域等权 Macro-F1 选模，平局比较源验证 BCE，再选更早的权重；二分类默认阈值 0.5。留出目标域不能参与训练、早停、供体、选阈值或超参数。已有目标结果可以描述错误，但由这些结果启发的新方案仍是探索。
- 报告保留训练种子、协议、实际 batch、输入规则和结果来源。尤其新版部分折换了 B192/B256，不能把混合 batch 的对比当作固定 batch 消融。别名 `routing_consistency` 与 `no_specialization` 共用实际配置，不算额外独立证据。
- 正式结果使用源验证选出的 best；`live.json` 是最后记录的单批训练诊断，不是 best 前向或全程均值。机制核对要标明最佳权重、样本范围、执行精度，以及是原联合训练域头还是独立探针。

来源与入口：[单种子队列说明](../../reports/finetune_fulltext_20261113/README.md) · [新版大 batch 配置](../../reports/finetune_fulltext_20261113/batch_ceiling_track_20261114/campaign.json) · [基线自动调优说明](../../reports/finetune_fulltext_20261113/baseline_tuning_20261114/README.md) · [启动与续跑入口](../../START_FINETUNE_FULLTEXT.cmd) · [完整事实审计](../../output/cirm_chatgpt_handoff_20261116/CIRM-FND_架构实验与机制分析_20261116.md)。

## 2026-11-17：GitHub 协作规范 v0.2 生效

用户先确认“一次 Issue 完成整轮模型尝试、保留所有架构历史、主入口保持当前推荐模型”的修订，随后明确要求：“ok，感觉目前这个流程和规则设计挺不错的，请你把上述内容按照你说的整理后写入到github项目中吧”。本段由 ChatGPT 代理转录，发布任务见 [Issue #1](https://github.com/MrLi258/CIRM-FND/issues/1)；不将代理账号或标签本身当作用户授权。

- 采用 [COLLABORATION.md](COLLABORATION.md) v0.2 及 [任务](TASK_TEMPLATE.md)、[回传](RESULT_TEMPLATE.md)模板。一次有限研究尝试可包括设计、实现、检查、已授权诊断与训练、分析、归档和条件晋升；范围内阶段衔接不再重复申请授权。
- 权限由用户指令、允许动作、运行清单与预算共同限定；单个任务类型不限制只能做一个阶段。超出原范围时只补充新增部分的决定，不阻塞其他已授权工作。
- 所有方法版本及负结果、失败保留谱系、代码身份与证据。归档和成为默认模型分开判断，可以在同一 Issue/PR 完成；main 保留历史与稳定入口。
- 本次新增 [版本登记](../../CIRM-FND/variants/registry.yaml) 和 [默认记录](../../CIRM-FND/champion.yaml) 仅为元数据初始化。既有 proposed_v1 沿用原位置，不代表最优、不变更 loader 或正在执行的模型；历史运行身份仍按实际 manifest 和封存依赖核验。
- 日常交付默认使用任务分支和 PR，同步修订 [GIT_BACKUP.md](../../GIT_BACKUP.md) 的旧直推说明；用户已有合并授权可以在验收后直接完成交付，不引入逐阶段审批。
- 本次授权是协作制度发布与轻量登记，未批准新训练、GPU 诊断、队列改动或新的模型晋升评比。旧独立训练工作区和已保存资产保持原样。
- 只修改 GitHub 规则/文档时保留生成快照的原时间。本次不在缺少本机最新资产的环境伪造 CURRENT_STATE、HANDOFF_CURRENT 或 evidence 刷新；后续在实际实验环境中维护事实材料时再按规则生成。

现有目标已被观察后的方法选择须标为探索；独立确认需要此前未参与设计/选择的数据和事先锁定的协议。协作规则不要求现在重跑全部基线或自动扩充种子。


## 2026-11-18　Issue #6 本机执行口径

用户直接唤起本地执行修订 1。R1 复用由锁定的逐折公共配方、采样、初始化、源码语义与旧 best 重载共同决定。启动时由 Explorer 创建真正执行训练的可见终端，验收真实源训练首步后交还；终端退出后由用户再次唤起。固定契约与两折实测以 reports/issue-6 为准。

同折各组按实测公共配方执行。Weibo21 使用 B256、encoder/downstream token 预算 4096/8192，计入新 R1 后整折估时最短。En-3 使用 B32、2048/4096，严格匹配复用旧 D。第一个中文 R0 smoke 的分项梯度检查触及显存上限，保留两次预留步和阶段计费；修正诊断后重放同批、同 dropout 并分别释放计算图，正式优化仍对完整逻辑批一次反传。预检源码和正式源码身份均保存在本轮运行清单中。
