# OpenResearch 接入与 ChatGPT—Codex 协作补充规范

**制定日期：2026-11-19（Asia/Shanghai）**  
**范围：CIRM-FND 接入第二阶段——正式整理协作制度；不代表本机集成、运行或实验已完成。**  
**权威交接仓库：`MrLi258/CIRM-FND`，默认分支 `main`。**

本文是 [COLLABORATION.md](COLLABORATION.md) v0.3 的补充，不创建平行科研总账，不修改 [EXECUTION_POLICY.md](EXECUTION_POLICY.md) 的吞吐优先、独立终端、启动后交还偏好。项目的实际任务授权、研究证据与历史归档仍以仓库已有规范、具体 Issue 和已核验资产为准。本文件发布**不授权**新实验、模型改造、GPU 训练、独立探针拟合、云计算实例、自动循环搜索或默认模型晋升。

## 1. 角色分工与单一交接渠道

| 参与者 | 默认职责 | 权限边界 |
|---|---|---|
| 用户／项目负责人 | 确定科学问题、明确任务矩阵和计算预算、必要的合并／晋升决策 | 用户明确指令及已授权任务决定范围 |
| ChatGPT 网页研究评审 | 审阅研究假设、方法、对照、公平性、机制与统计证据 | 审阅意见不是计算授权 |
| OpenResearch | 文献发现、历史证据审计、实验树规划、实验过程视图与候选方案建议 | 初期仅分析和规划；后续能否调度计算取决于明确授权及本地执行验收 |
| Codex 本地执行者 | 代码实现、验证、已授权的训练启动与用户再次唤起后的后处理 | 沿用有限预算与 `launch_and_handoff` |
| GitHub | 唯一正式的跨会话科研交接、任务授权引用、版本记录和证据交付渠道 | 不代表本机实时状态，也不提供本地 GPU |

OpenResearch 中选择 `OpenAI Codex` 作为底层 Agent 时，OpenResearch 是外层科研编排与本地项目界面，**不是**额外独立且自动取得科研授权的执行者。无论 AI 以哪一界面运行，均遵守同一 `AGENTS.md`、Issue、任务修订与资源上限。不得由一个 Agent 的建议、评论或生成的 Issue 字段冒充用户批准，亦不得由多个 Agent 互相应答触发无界研究循环。

`orx` 本地数据库、实验树、聊天、日志和工作区可供操作与分析，但不自动成为 GitHub 的正式交接或全部训练资产备份。重要结论仍应通过现有 Issue/PR、`reports/`、`docs/research_handoff/rounds/` 和远端已核验提交 SHA 交付；无网络时记录为本地待同步，不声称已发布。

## 2. 接入旧仓库：先只读核验，不重建历史运行

1. 确认 OpenResearch 指向原有的真实 Git 仓库和正确工作区；核对 `git status`、分支、HEAD、可访问的本地资产及活动训练 worktree。不要为了接入而切换、拉取、重置、清理或修改活动训练目录。
2. 先阅读 `AGENTS.md`、[研究入口](README.md)、[稳定背景](BACKGROUND.md)、[当前状态](CURRENT_STATE.md)、[决策](DECISIONS.md)、[待解决问题](OPEN_QUESTIONS.md)、[版本索引](../../CIRM-FND/variants/registry.yaml) 和 [实验总账](../../reports/EXPERIMENT_INDEX.md)。历史日期记录与实时进程状态不可混淆。
3. 另核对 [PR #8](https://github.com/MrLi258/CIRM-FND/pull/8) 的**实时分支及合并状态**。其中 `reports/openresearch_20261119/analysis.md`、`runs.csv` 的存在仅在实际读取该分支后才成立；未合并时不得说它们已经进入 `main`。已有索引的复用、等价别名与比较槽位不得重复计数。
4. 已有 `result.json`、manifest、checkpoint 和报告作为**历史证据**引用；未经实际在 ORX 内执行的旧作业不得登记为新的 `orx run`，不得伪造 ORX 运行时长、资源消耗、实验节点或复现实验成功。仅按实际核验的证据列出缺失数据、权重和本地路径。
5. 本阶段不创建 ORX 实验节点、不发起 `orx exp run`、不自动导出／发布项目、不修改模型文件。若某项本地操作可能创建分支、工作树、进程或远程共享，须先检查其效果并受具体授权约束。

## 3. 身份映射：不把 ORX ID 替换现有研究 ID

| 现有身份（权威） | ORX 可选辅助身份 | 保存规则 |
|---|---|---|
| GitHub Issue / `task_revision` | ORX 项目／实验任务引用 | 一个 Issue 可覆盖若干 ORX 节点；无须强制一比一 |
| `attempt_id` | 实验组或节点关联 | 保持原有限研究尝试身份、授权与停止条件 |
| `variant_id` / `parent_variant` | ORX 节点与父节点 | 方法谱系以 `variants/registry.yaml` 为准；两种树的父子关系未必相同 |
| 项目 `run_id` / `retry_id` | ORX experiment ID、run ID（实际存在时） | 记录交叉引用、重试关系；禁止将一份复用结果冒充新训练 |
| `execution_code_ref`、resolved config、资产哈希 | ORX 节点分支、固定运行命令、运行日志 | 真实执行来源与配置仍以 run manifest 和封存依赖核对 |
| 结果证据和 `delivery_commit` | ORX 本地日志／视图 | 结果发布以 GitHub PR、文件路径及远端读回确认 |

记录 ORX ID 时同时写 `orx_project_id`、`orx_experiment_id`、`orx_run_id`（仅适用的非空值）、`orx_branch`、`orx_local_evidence`、`orx_status_at_observation` 与观察时间。没有核验的字段使用 `null`／`not_verified`，绝不为历史训练补造 ORX ID。

## 4. 双 Git 工作流与不可改写的实验节点

官方 ORX 以本地 Git 实验分支（常见为 `orx/<slug>`）、本地数据库和独立工作区保存实验。一旦一次运行回答节点的假设，该 ORX 节点及其分支视为冻结；失败或负结果也保留，不在冻结节点上编辑、rebase 或覆盖历史。新假设通过子节点；运行前的 provisional 节点仍须符合 ORX 自身修复规则。

CIRM-FND 继续使用**独立的 GitHub 任务分支 → PR → 审阅／受权合并**。ORX 节点分支不是自动进入 `main` 的交付分支；要采纳成果，先在不影响已运行节点与活动训练目录的安全工作树中整理到任务分支，明确来源提交、冲突处理与必要验证，再按现有 PR 流程归档。不把 ORX 分支合并／变基成新训练发生过的证据。

同一分支只能由自己的工作树安全持有。Codex 工作树、ORX 会话工作树和旧训练工作树不可相互切换、重置或覆盖；如果存在并行执行者，应先核对任务归属、Git branch 和锁定的运行计划，再进行任何写入。

## 5. 训练命令、实验树与可比性

ORX 原生实验树要求同一树内节点**继承完全固定的 run command 和环境**，变量通过节点的已提交代码／配置发生，而不是不断修改启动参数或临时环境变量；已回答的节点冻结。这是原生 ORX 对照成立的前提，不代表已有 CIRM-FND 的多协议队列能直接塞进一棵树。

CIRM-FND 具有中文 Weibo21 与英文 En-3、LODO 与已知域、冻结截断与微调全文等不同实验协议。未来若授权 ORX 正式执行，只能为**严格可比且固定的协议／运行入口**建立隔离实验树或经审阅的固定分发入口；对照必须匹配 split、seed、逻辑 batch、分窗、编码器、精度、dropout、更新预算和 checkpoint 选择。逻辑 batch 改动、R1 配对与完整逻辑批 MMD 梯度遵从 [EXECUTION_POLICY.md](EXECUTION_POLICY.md)，不能为符合 ORX 固定命令形式而偷偷改变训练语义。

ORX 默认推荐的“下钻到优胜分支”是工具的实验树组织方式，不代替科研论证和本项目批准的有限假设集合。不能因暂时目标 Macro-F1 更高就自动选择下一轮方向，更不得拿已观察目标域结果做未申明的反复选模。

## 6. 计算、联网与退出边界

未在明确的 Issue、用户原指令或批准的任务集合中规定的计算（包括 GPU、CPU 探针、云实例、附加 seed／折、数据抓取及额外预算），OpenResearch 不得自动启动。

**默认正式训练执行者仍为已验收的 Codex 独立可见终端队列。** 不能假设 ORX 的 `exp run/wait/wake`、内置 watcher、在线会话或云计算默认满足本项目的 `launch_and_handoff`。在第三阶段实际集成测试之前，OpenResearch 只读分析／提出规划，不托管或持续轮询正式训练。

若未来单独授权 ORX 发起正式计算，必须先实测：真实训练驱动是否独立于聊天／应用在线会话、断网后是否能继续、锁定的任务清单与停止条件、独立保存的源验证／早停／best/last/checkpoint、恢复幂等性、资源冲突与最坏预算。启动验收后交还用户，再次唤起再做批准范围内的后处理；实际验证不足时准确报告，提供离线启动方案，而非宣称训练已开始或自动恢复。

## 7. 隐私、分享和远程同步

仓库为私有研究项目；`orx project share`、`--publish`、云计算实例、第三方模型端点、日志／artifact 上传等可能转移代码、实验记录、配置或数据。**未得到明确的分享与传输授权不得公开或上传**，即使工具能生成分享链接也不代表可对外发布。继续遵守 `.gitignore` 与 [GIT_BACKUP.md](../../GIT_BACKUP.md) 对原始新闻、权重、checkpoint、缓存、环境和凭据的限制。

不得自动把本地 OpenResearch 数据库当作 GitHub 的更新源，不建立未授权的定时推送、跨会话监听、后台同步或 Agent 相互循环调用。GitHub 发布失败时保留本地记录并明确待同步；未经实际远端读回，不报告“已交接”。

## 8. 第三阶段的独立验收门槛

进入任何自动实验前必须逐项达到：

- [ ] 已核验本机 OpenResearch 项目所指仓库、分支、工作树和活动训练进程；不破坏既有资产
- [ ] 已从 GitHub 实际读取规范、当前任务及 PR／证据版本，确认旧 run 与 ORX 新 run 不混淆
- [ ] 选定一个有限、可证伪的科学假设；列明原用户授权、固定比较组、seed／折、预算、停止条件
- [ ] ORX 运行命令与环境在同一树内固定，已提交配置与执行身份可审计，且符合项目比较协议
- [ ] 已实测断网独立性、真实启动、日志／best/last、错误停止、恢复与资源隔离；未验证则继续使用 Codex 原有本地启动模式
- [ ] GitHub 任务分支／PR、ORX branch 和项目 `variant_id`／`run_id` 的交叉引用及远端交付方式均明确
- [ ] 数据和分享边界满足私有仓库要求，未授权时不启用公开分享或云端上传

这些是未来获授权研究的前置验收，不因本文合并而自动成立。

## 参考资料

- OpenResearch 官方 [CLI 概览](https://github.com/alphaXiv/OpenResearch/blob/main/SKILL.md)、[创建项目与节点](https://github.com/alphaXiv/OpenResearch/blob/main/agent-skills/orx-create/SKILL.md)、[Git 实验树规则](https://github.com/alphaXiv/OpenResearch/blob/main/agent-skills/orx-git/SKILL.md)。
- 本项目 [AGENTS.md](../../AGENTS.md)、[协作规范](COLLABORATION.md)、[执行约定](EXECUTION_POLICY.md)、[任务模板](TASK_TEMPLATE.md)、[结果与评审模板](RESULT_TEMPLATE.md)、[科研历史入口](README.md)。

官方 CLI/界面会随版本变化；在真实运行前以**本机安装版本的帮助、实际操作效果**为准，不用本文替代实测。
