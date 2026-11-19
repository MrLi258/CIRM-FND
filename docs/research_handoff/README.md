# CIRM-FND 研究档案与 GitHub 协作

## 2026-11-19：OpenResearch 协作接入（第二阶段规则）

新增 [OpenResearch 接入补充规范](OPENRESEARCH_INTEGRATION.md)：以现有 GitHub 任务、历史结果、变体索引和真实 run manifest 为唯一权威研究交接，OpenResearch 的 ORX 本地实验树只作为辅助。当前阶段为规则文档接入，尚未在本机验收 ORX 自动计算、断网独立性、历史证据映射或分享边界，**不因本说明发布而运行实验**。

已有 [PR #8](https://github.com/MrLi258/CIRM-FND/pull/8) 包含历史实验分析及索引；读取时先核验其当前分支／合并状态，未合并内容不得假定已在 `main`。若不同 PR 同时修改此目录，应按远端实际差异审阅后整合，不覆写另一项任务。


## 最新执行约定与直接接续（2026-11-18）

用户新增要求已形成 [实验执行约定](EXECUTION_POLICY.md)：有限预检后选择实测更快的配置，独立可见终端启动验收后交还，用户再次唤起才做约定后处理。实际训练队列须独立，源验证/早停/保存自动运行，助手不实时监督。下一会话直接使用 [三段提示词](SESSION_PROMPTS.md)。本次只改规则/模板，未创建MMD新Issue、未启动计算。

旧 Issue #3 已按 completed 关闭，PR #4 已合并，归档合并 SHA 为 `99b34a6d4ca3fdb36b8f9ba3453abb619527813d`；默认模型未晋升。科学结论和下一轮MMD背景仍见下面旧轮接续材料。

## 最新接续：Issue #3 收尾与 MMD 下一会话（2026-11-18）

旧四格尝试已通过研究归档验收。用户要求先处理旧 Issue/PR，下一会话再处理类别条件 MMD 新 Issue。请先读[收尾与下一会话入口](rounds/20261118_issue-3_closeout/NEXT_SESSION.md)，再读 [Issue #3 最新回执](https://github.com/MrLi258/CIRM-FND/issues/3) 和 [PR #4](https://github.com/MrLi258/CIRM-FND/pull/4) 的实际状态。归档合并不代表默认模型晋升；R1优先复用，MMD的新矩阵和预算尚待新任务定稿。以下旧阶段记录和生成快照保留原证据时间。

Codex 和网页版 ChatGPT 后续通过 [MrLi258/CIRM-FND](https://github.com/MrLi258/CIRM-FND) 交接任务、代码、研究证据和评审。默认分支为 `main`，每轮用**远端已核验的提交 SHA 及该提交内的文件路径**定位资料。

## 新会话从哪里开始

Issue #3 已完成固定8项训练、8项最佳权重诊断与8项目标评价，2026-11-18恢复联网后已审计并整理终态。先读[最终回传](rounds/20261117_issue-3_dual_conditional/response.md)和[交付记录](rounds/20261117_issue-3_dual_conditional/delivery.md)，按远端核验的SHA定位证据；不要重启本轮计算。[夜间离线交接](rounds/20261117_issue-3_dual_conditional/OFFLINE_HANDOFF.md)仅保留为历史快照。

先读根目录 [AGENTS.md](../../AGENTS.md) 和本目录的 [协作规范 v0.3](COLLABORATION.md)，再读 [当前状态](CURRENT_STATE.md)、[已确认决策](DECISIONS.md) 与 [待解决问题](OPEN_QUESTIONS.md)。接手具体工作时读对应 Issue 的当前修订、最新评论和指定证据版本；不要把历史任务或候选建议自动变成执行清单。

**一个 Issue 可以承载一次完整、有限预算的研究尝试**：方案、实现、验证、已授权的诊断与训练、分析、归档，以及符合预先条件时的默认模型晋升。无需按 implementation/training 拆单，也不在已授权阶段之间重复请求许可。

## 固定入口

| 内容 | 用途 |
|---|---|
| [正式协作规范](COLLABORATION.md) | 授权、完整尝试、执行边界、归档、晋升与远端验收 |
| [OpenResearch 接入补充](OPENRESEARCH_INTEGRATION.md) | 第三方研究编排的只读接入、ORX 节点／run 映射、Git 安全与自动计算前置门槛 |
| [执行约定](EXECUTION_POLICY.md) / [新会话提示词](SESSION_PROMPTS.md) | 有限吞吐预检、独立离线队列、启动后交接及再次唤起 |
| [任务契约模板](TASK_TEMPLATE.md) | Issue 的目标、允许动作、运行清单、预算和停止条件 |
| [结果与评审模板](RESULT_TEMPLATE.md) | 实际执行身份、证据、结论、失败、采纳与发布状态 |
| [方法版本与架构历史](../../CIRM-FND/variants/README.md) | 每次架构尝试及父版本、完整源码与资产保留规则 |
| [版本登记](../../CIRM-FND/variants/registry.yaml) / [默认推荐项](../../CIRM-FND/champion.yaml) | 保存历史与记录当前入口；目前仅为元数据，未改变 loader |
| [当前状态](CURRENT_STATE.md) | 已保存进度、可比结果、证据版本和来源时间 |
| [稳定背景](BACKGROUND.md) | 研究目标、真实架构和训练协议 |
| [已确认决策](DECISIONS.md) | 用户意图与已经采用的研究、运行原则 |
| [待解决问题](OPEN_QUESTIONS.md) | 未验证机制、候选验证顺序及判据 |
| [本轮精简交接](HANDOFF_CURRENT.md) | 根据已保存证据生成的自包含背景；与最新决策一起读 |
| [渠道配置](route.json) | GitHub 路由、协作入口和已停用的历史渠道 |
| [维护日志](JOURNAL.md) | 路由、制度、交付核验与评审采纳事件 |
| [分轮记录](rounds/) | 历史回执与各轮经 GitHub 保存的长评审 |
| [原始实验总账](../../reports/EXPERIMENT_INDEX.md) | 协议、配置及原始结果入口 |
| [2026-11-17 微调全文运行归档](../../reports/finetune_fulltext_20261113/completed_records_20261117/README.md) | 完成运行的实际配置、指标和元数据哈希 |

完整的 2026-11-16 证据快照保存在 [交接包目录](../../output/cirm_chatgpt_handoff_20261116/)。新事实进入新记录，保留历史快照。归档不要求分数提高；失败、负结果和未晋升的方法同样保存。

## 日常维护与状态边界

出现重要结果、代码/协议变化或用户更正时，先核对真实源码和已保存资产，更新稳定背景、决策与问题。**在实际本地实验环境中**，确认输入证据可用后运行：

```powershell
.venv/Scripts/python.exe scripts/refresh_research_handoff.py
```

脚本读取已保存的进度与报告，生成当前状态、精简交接和证据摘要；不访问 GPU、不启动训练、不发送消息、不自动提交。进度来源时间、结果快照时间和整理时间分别记录；文件里的 `running` 不代表已核验进程。

纯 GitHub 规则/文档修改不应在缺少本机最新数据的环境中伪造“已刷新”。此时保留 `CURRENT_STATE.md`、`HANDOFF_CURRENT.md` 和 `evidence.json` 的原内容/时间，在 `JOURNAL.md` 记录制度变化，并以最新稳定文档为规则入口。后续拥有本地事实材料的会话再按需刷新；不能仅修改时间戳制造新进度。

工作期间使用任务分支与 PR 交付，见 [备份与发布规则](../../GIT_BACKUP.md)。新工作用独立 worktree，维护文档不干扰既有训练终端、队列、依赖或 checkpoint。

## 网页端读取和评审回传

用户可用 Issue/PR 编号唤起下一次会话，无须复制整份报告。网页版读取指定提交下的规则、`HANDOFF_CURRENT.md` 和最新决策，再按当轮问题读取原始证据。访问私有仓库需要真实权限；链接本身不授予访问权，也不会自动唤醒本地 Codex 或训练队列。

评审和执行结果通过 Issue/PR 回传；长内容可保存为 `rounds/<日期与主题>/review.md` 等文件，并记录所评审/执行的 SHA、证据路径、实际访问范围和限制。写入后回读远端，核验存在才标记“已回传”。只有只读权限时，明确无法写回，由获授权且有能力的执行者补入；不把聊天回复当作已发布记录。

Codex 对评审逐项说明“接受 / 部分接受 / 待验证 / 不采纳”及理由。已有任务授权范围内的修复和后续阶段继续完成，超出范围的建议保留为 proposed；模型意见不自动成为实验事实或训练许可。

当前流程由用户明确唤起并在活动会话中执行，不承诺后台轮询或无人值守同步。旧原生会话、研究 Page 与回执保留为历史，不作为后续发送、拉取或更新渠道。
