# 研究交接维护日志

## 2026-12-25　Issue #22 留一域归档与收单

按用户完成后合并收单的指令，普通合并 #23 至 `5e7fa96a6c14b502b0960a6c964466d317ddfbf3`。保留执行 `f196b7e39696f95186aa9dec14258b9576742d49`、五个标签指向的封版 `06c26f595ae3826e72f799d3ff3df3f7db6587e4` 和[双语归档](../../reports/issue-22/completion/completion_summary.md)（证据提交 `da4ae16a9decc818baebcedc992b44872acbc05a`）。独立工作树按 96 个运行 ID 复核 FineFake 统计并刷新摘要。旧队列本地副本仅 175/226，沿用已发布的 183/226 及原时间、摘要，未重读主工作树进度。未晋升，未重跑训练或目标评测。

## 2026-12-23　Issue #19 双语评测与英文补表

普通合并 #20 至 ded21aa06a0c259f54c23f1db068f3c5193b6b0e，保留执行 e2b212e058d337c4334ac9e84ae44c0380dac93b、封版 25039c7e8771faaf324f496fb9107e8c343d4137 与四个对应 arch 标签。51 项双语评测及中断恢复记录见 [归档](../../reports/issue-19/bilingual/bilingual_summary.md)。按用户选项 1 停止架构搜索，转入英文补表，不晋升。独立工作树读取本机旧资产并刷新摘要，旧队列状态与本轮分列。

## 2026-12-22　Issue #15 Stage A 与 FineFake 六主题准备

Codex 按用户普通合并指令读回 PR #16 和 #17 的双亲提交。Stage A 已完成 36 项并复用 9 项 G1，见 [评测](../../reports/issue-15/stage_a/stage_a_summary.md)。[FineFake 审计](../../reports/data_audits/finefake_lodo_v1_audit.md)保留 15,283 篇唯一文本，六主题 finefake_lodo_v1，seed 2021。business 的 59 窗最长文本位于源验证集，仅可在丢弃权重的资源预检中使用。由只读资产根和任务树归档刷新交接，旧队列进度单列。

## 2026-12-20　Issue #10 归档合并入 main 与收单

按用户“路线A吧”授权，依次通过 #11、#13、#14 归档，保留 v0.4 规范、各阶段记录、执行 SHA 和固定标签。核对 Stage 2C 的 30 项结果后，由隔离工作树读取本机旧资产与树内 `confirmation.json`，刷新当前状态、精简交接和证据摘要。G1 未晋升，未训练或复评。最终合并 SHA 与收单状态见 [Issue #10 回执](https://github.com/MrLi258/CIRM-FND/issues/10)。

## 2026-12-20　Issue #10 Stage 2C（修订 6，续训修订 2）

按选项 A 完成修订 2 尾程，核验前 20 项和原始 PolitiFact 断点共 66 个摘要未变，21 个目标认领均晚于源锁。训练与评测账本合计 76,509.43 秒。复用 Stage 2B 九项后共 30 项。证据提交 e418a32fb1fce63402f559e35103a99fe51723cb 已回读，Draft PR #14。仅在 Stage 2C 隔离工作树维护人工入口，该树不具备主目录完整实时输入，保留 CURRENT_STATE.md、HANDOFF_CURRENT.md 与原时间戳，未运行跨目录刷新。[执行回传](rounds/2026-12-20_issue10_stage2c_eval.md)。

## 2026-12-19　Issue #10 Stage 2B（修订 5）

按 main e8f4e68 的 v0.4 / v1.1 完成再接手，训练和预检 32,671.41 秒，评估与诊断 760.64 秒。源域锁定 G2 的目标域等权 Macro-F1 为 85.43%，Accuracy 为 86.85%。G1 分别为 86.20% 和 87.53%。主候选 86% 门槛判定 NOT_PASSED，双候选总评 PARTIAL。核对 18 项单次认领和源重载，归档代码、配对对照和负结果，权重仅保留本地。任务树没有主目录的完整实时汇总输入，本次按工程书只更新人工入口，保留 CURRENT_STATE.md 与 HANDOFF_CURRENT.md 及原时间戳。[本轮回传](rounds/2026-12-19_issue10_stage2b_eval.md)。


## 2026-12-19：双模型协作规范 v0.4 落地（Gemini 工程书 + Codex 执行交付）

- 依据用户 2026-12-19 直接指令，完成 `SCI-Skills 5.0.2`（山海 / Antigravity Gemini）与 Codex 双模型分工及 GitHub 单一总账治理规范升级（`COLLABORATION.md v0.4`、`EXECUTION_POLICY.md v1.1`），同步更新 `AGENTS.md`、`TASK_TEMPLATE.md`、`RESULT_TEMPLATE.md`、`SESSION_PROMPTS.md`、`README.md`、`route.json`、`DECISIONS.md`、`GIT_BACKUP.md` 与 `.gitignore`（加入 `.sci-skills/`）。
- 本次任务由 Antigravity Gemini（山海）只读审计后撰写工程书，由 Codex 在基于 `21e4f97458aa2fc87081b13d2ed598b32b0f8479` 新建的独立文档 worktree 中实施编辑、核验并提交 PR；未修改主工作区历史未提交文件，未触碰 `cirm-issue-10`（Draft PR #11）等既有实验工作树。
- 本次为纯规范/文档维护，未访问 GPU、未启动训练或探针计算、未改动模型代码或 `champion.yaml`。按规则保留 `CURRENT_STATE.md`、`HANDOFF_CURRENT.md` 及历史证据原时间戳，未运行刷新脚本、不伪造本地快照更新。最终 PR 与交付 SHA 在推送远端读回后的回执中记录，不在本文预填自身未来 SHA。

## 2026-11-18：新MMD研究Issue #6与固定任务契约

- 按用户本次直接授权创建Issue #6并定稿task_revision 1；基准与指定提示词均为c88f7bf306ea63ae93adf4cf850f369a8cf957d9。旧Issue #3实际closed/completed，PR #4 merged，归档SHA 99b34a6d4ca3fdb36b8f9ba3453abb619527813d；只引用原证据，不重启。
- 已读取最新规则/科学接续、原证据快照173f30d34a2badfb033baf883913fc771f27cd6f中的计划/两个D manifest/探针协议/回传，并核对旧D源码及实际执行c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0；原评审仍绑定70933389e2a4da39a58e8cfc381ec36aa8808218。
- 新增reports/issue-6/task_contract.md及本轮接续入口；明确五带宽固定核、完整逻辑批MMD、480预声明探针槽、两折至多8新训练、全部GPU48小时与CPU8小时、吞吐优先和启动即交还。不以代理字段制造授权，不自动合并/晋升。
- 这次仅GitHub研究任务/文档发布；没有本机GPU访问、训练启动、运行测试或当前权重存在性核验。CURRENT_STATE、HANDOFF_CURRENT、原evidence及历史实验/源码/权重索引保持原样。新契约固定提交和PR及远端全文读回结果在Issue #6交付回执记录，不在本文件预填自身提交SHA。
- 本地Codex由用户之后以Issue #6显式唤起，继续同一任务分支和主要研究PR；没有建立自动监视、轮询或同步服务。


## 2026-11-18：执行偏好落地与新会话指令更新

- 用户要求实验阶段尽可能提速，以及Codex启动独立训练后停止在线监督、待用户再次唤起收尾。新增EXECUTION_POLICY与SESSION_PROMPTS，协作规范升级v0.3并同步AGENTS、两个模板及入口。
- 明确有限source-only性能预检、同折公共配方、更大batch时匹配R1、整批MMD梯度语义、真正独立驱动、离线资产、短启动验收和幂等再接手。仅提出新任务的建议预算包，当前未创建MMD研究Issue或启动本机计算。
- 读取基准main `99b34a6d4ca3fdb36b8f9ba3453abb619527813d`、旧规则及相关原始启动审计。Issue #3 的可见窗口只是日志查看器，实际driver曾在Codex会话内；本次没有把旧证据改写成已验证独立。
- 本次仅在GitHub文档范围维护；保留模型/损失/脚本/配置/manifest/预测/权重索引和champion，未访问本地GPU或实时进程。CURRENT_STATE、HANDOFF_CURRENT及其他生成快照不刷新，不伪造本地时间。
- 交付PR、提交/合并SHA及远端逐文件核验结果在本次文档PR回执记录；不在本文预填自身未来SHA。

## 2026-11-18：研究评审后的归档收尾与新会话交接

- 用户要求先处理旧Issue #3/PR #4，将MMD新Issue留到下一会话。ChatGPT按最新收尾指令准备归档合并、完成关闭与交接导航；最终实际状态和完整SHA在Issue/PR收尾回执远端读回后记录，不预填未来SHA。
- 已读取PR与Issue当前状态、全部评审及讨论入口；研究评审覆盖70933389，证据173f30d3、实际执行c6a344cc。归档通过、无必须补算项，默认不晋升；不重启已完成计算。
- 收尾前只读比对显示原champion、CIRM model/loss、finetune_fulltext/common/封存依赖及原启动入口未改；未返回CI/check运行，不称CI通过。当前未见未解决inline review。
- 新增[下一会话入口](rounds/20261118_issue-3_closeout/NEXT_SESSION.md)，更新README/DECISIONS/OPEN_QUESTIONS人工维护导航。仅补文档，原代码、配置、manifest、预测、归档标签、旧response与生成CURRENT_STATE/HANDOFF_CURRENT/evidence均保留。
- 新Issue尚未创建。保存类别条件MMD候选公式、R0–R3、R1复用、文献与待定预算；不把方向认可或原预算余量转为新训练许可。本次未访问本地GPU/权重/终端，不宣称新实时状态。

## 2026 年 11 月 18 日

- **最终证据远端读回**：`173f30d34a2badfb033baf883913fc771f27cd6f` 已推送；6个完整目录树834个blob逐路径匹配，29关键文件全文读取，4个arch标签仍为24a，PR head匹配、draft未合并。准确路径/hash见 `reports/issue-3/remote_readback_final_evidence.json`；后续delivery提交与最终Issue回执见[交付记录](rounds/20261117_issue-3_dual_conditional/delivery.md)，不把报告提交当执行c6。

- 用户恢复联网后继续原任务。实际exec回收exit0；driver终态02:27:47+08:00，32闭合会话、49876.6092秒（13.8546/48小时）、active=null。8正式/8诊断/8目标，0恢复；84轮、28270更新。未重启计算或旧基线。
- 今晨保存证据的CPU审计：source8×20、diagnostics444槽位/112干预/80专家对、target8/8全部通过；执行资产294项检查和79保护项通过。444 probe全部有结果，59中文线性触达迭代上限并收敛警告，未额外拟合。全部8best本地保留，未备份，完成后的last按既定策略清理。
- 四格实际结果和机制解释见[最终回传](rounds/20261117_issue-3_dual_conditional/response.md)与完整机制分析。中文B目标F1最高、D机制不支持；英文D目标F1最高且probe判据支持，但AUROC并非最高且路由几乎全落expert2，未证明多专家互补。单seed、容量/优化轨迹与源聚合限制均保留。
- 更新四METHOD/registry和人审入口，使用真实本地保存元数据刷新handoff。图表在独立CPU环境生成，未升级共享训练环境；绘图hash和视觉检查归档。最终远端snapshot/delivery、PR及Issue读回凭证另存于交付记录，未合并或改champion。

## 2026 年 11 月 17 日

- **23:48 夜间离线交接**：用户因寝室将断网要求结束持续在线轮询，之后唤醒 Codex 完成剩余收尾。既有 driver/worker 保持运行；七项正式完成、英文 D 第 4 轮 step1910、诊断/目标均 0/8；保守约 11.2115/48 小时、新资产约 5.2417/20 GiB、可用约 81.3893 GiB。记录进程父链与本地 `local_files_only` 资产加载，未承诺退出 Codex 后存活，未迁移或重启进程。接手续记见 [OFFLINE_HANDOFF.md](rounds/20261117_issue-3_dual_conditional/OFFLINE_HANDOFF.md)，快照见 `reports/issue-3/offline_handoff.json`；本条不把计算或研究标记为完成。

- **Issue #3 本地接手与隔离实现**：用户直接要求执行修订 1 完整尝试；从远端核验的 `c483208d46bef1f2e6d46e8f4fa29020b446d766` 创建独立 `codex/issue-3-dual-conditional` worktree，已在 Issue 留接手回执。四种方法、有限执行器、诊断与分析代码已实现；CPU 检查共 41 个用例通过，28 项两折输入哈希匹配，实际源域 tokenizer 覆盖核验通过。
- **实际资源阻塞**：只读进程观察确认旧 `run_finetune_fulltext_seed2021.py` 队列和 `250_en3_mermaid_gossipcop_2021` worker 仍活动；实际 smoke CLI 在 CUDA 前返回 `waiting_for_resource`。本轮 GPU 0 秒，真实 smoke／正式／best 诊断／目标评价均 0/8，不能据代码与合成测试宣称实验完成或机制成立。详见 [本轮状态](../../reports/issue-3/attempt_status.json) 和 [回传](rounds/20261117_issue-3_dual_conditional/response.md)。
- **保护与预算**：79 个受保护源码／旧 best 对象哈希及原工作树 HEAD 再核对一致；旧进度文件可由原队列正常变化。本轮保存约 54 MiB 配对初始化、采样顺序和轻量报告，旧数据／预训练权重只读复用，未将本轮 checkpoint 称为已有。实施策略在原 48 小时内预留 2 小时收尾，46 小时停止优化器工作；不额外增加资源。champion、旧入口和历史快照保持原样，不自动合并或启动其他基线。
- 本轮在实际本机环境使用独立工作树的 refresh 脚本和显式只读 `--asset-root` 刷新交接，区分旧队列快照与 Issue #3 的未训练状态。远端交付 SHA 在推送回读后的 Issue 回执记录；没有后台轮询、同步或自动续跑服务。

- **12:30 资源释放后继续**：用户表示已自行停止旧训练进程，将 GPU 交给本轮；只读进程核验无旧 Python 队列，RTX 5060 Ti 16 GiB 空闲余量充足。开始固定八配置真实 smoke，先前 waiting_for_resource 是带时间的历史状态，不是本轮结束。后续训练、诊断与结果继续进入同一 [Draft PR #4](https://github.com/MrLi258/CIRM-FND/pull/4)。未自动重启旧基线。

- **13:02 正式阶段快照**：八项 smoke 已全部通过后，固定计划锁定正式 `execution_code_ref=c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`。中文 A 完成 8 轮/1600 步，best 为第 3 轮/600 步，源验证域等权 Macro-F1 为 0.9014255725；B 完成 11 轮/2200 步，best 为第 6 轮/1200 步，为 0.9181643792。两者恢复均为 0，best 重载差均为 0，本地 best 哈希及保存预测的 CPU 重算审计通过。此刻 C 正在运行，未进行目标评价或真实 best 探针；源验证差值不能代替机制或目标泛化结论。完成后的本轮 last/optimizer 按明示策略清理，全部 best 保留，旧权重未动。证据见 `reports/issue-3/source_result_audit.json`、逐运行 manifest 与 `attempt_status.json`；这些是阶段快照，最终状态待后续实际结果。

- **13:28 中文四格全部完成（阶段证据）**：Weibo21 disasters A/B/C/D 均完成源域选模训练，正式矩阵为 4/8。A/B/C/D 的 best 轮分别为 3/6/10/8，实际训练总轮为 8/11/15/13，总步为 1600/2200/3000/2600，恢复均为 0；源验证域等权 Macro-F1 分别为 0.9014255725/0.9181643792/0.9144659876/0.9072226129。四项 best 本地路径/hash 已核对且只读源结果审计通过；本轮完成后的 last/optimizer 按策略清理。13:28:40+08:00 状态观察显示英文 A 运行中，B/C/D 待执行，真实 best 诊断和目标评价仍为 0/8。正式执行 SHA 仍为 `c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`，架构提交/标签仍为 `24a074827142b07f5736f021a8289a01406a12d6`。本次只整理 `normalized_results.json`、`asset_status.json`、`attempt_status.json` 与 `source_result_audit.json` 已保存事实，未重跑历史 CPU 检查或访问 GPU，未改运行源码、manifest、队列和默认模型。阶段 [response](rounds/20261117_issue-3_dual_conditional/response.md) 明确区分 best 轮和总轮、源成绩和未执行目标；最终回传待后续完成。

- **15:45 英文 A 完成（阶段证据）**：En-3 covid A 完成源域选模训练，正式矩阵为 5/8，中文四格及其 13:28 历史记录保留。英文 A best 为第 2 轮/1020 步，实际训练 7 轮/3570 步，源验证域等权 Macro-F1 为 0.8195420428961684，恢复 0 次，重载源预测最大差为 0。best SHA-256 为 `6663d0d55aebc2c50ef0e5a71406ea9de3beedc486610167c9135f39baedbfe2`，本地保留且 hash 匹配，未称已备份；本轮 last/optimizer 在 best 核验后按策略清理。15:45:41+08:00 观察显示英文 B 运行中、C/D 待执行；best 机制诊断和目标评价仍为 0/8。五项已完成源结果的只读 CPU 审计通过。正式执行 SHA 仍为 `c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`，架构提交/标签仍为 `24a074827142b07f5736f021a8289a01406a12d6`；本阶段证据提交 SHA 待主执行者推送回读后另记。此次只根据已保存的 normalized_results/asset_status/attempt_status/source_result_audit 更新阶段 response、验证摘要后续计数和交接；未重测历史 CPU 检查、未修改运行源码/manifest/registry、未触碰运行进程或 GPU。

- **19:23 英文 B 完成（阶段证据）**：En-3 covid B 于 19:22:02+08:00 完成源域选模训练，正式矩阵为 6/8，保留中文四格与英文 A 的先前阶段记录。B best 为第 6 轮/3060 步，实际训练 11 轮/5610 步，源验证域等权 Macro-F1 为 0.8321255199727855、BCE 为 0.3832406751904293，恢复 0 次，重载源预测最大差为 0。best SHA-256 为 `65c96ed9a934234d7d4f3379a620f16885a4eef11110b590232f6c84b575673b`；六项已完成 best 均为 `retained_local`、`backed_up=false`，本轮 last/optimizer 在 best 核验后按策略清理。19:23:01+08:00 源结果审计对六项各 20 条检查均通过；B 产生所选权重的最后一次更新 `s(t)=1`，英文 A 仍为 `s(t)=0.5`，不能将该末次系数当整个训练期间的常量。英文 B−A 的源域等权 Macro-F1 点差为 +1.2583 个百分点，仅作单 seed 源验证观测；B 为双映射/无条件版本，不是 D，不作显著性或胜者判断。19:22:59+08:00 进程观察显示英文 C 已于 19:22:03+08:00 启动，D 未执行；best 机制诊断与目标评价仍为 0/8。19:23 状态记录保守累计预算 24433.6036 秒、新增资产约 2.660 GiB、磁盘空闲约 83.994 GiB。正式执行 SHA 保持 `c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`，架构提交/标签保持 `24a074827142b07f5736f021a8289a01406a12d6`；最近已远端回读的报告/工具提交为 `b3c9b2d5d86bc65966da08689968b5d9db4cdeca`，凭证为 `reports/issue-3/remote_readback_reporting_tools.json`，其覆盖此前五项完成而非本次六项结果。本次仅根据已保存 normalized_results/asset_status/attempt_status/source_result_audit 和 B manifest 更新 [response](rounds/20261117_issue-3_dual_conditional/response.md) 与本日志；未重跑 CPU 检查、未修改运行源码/config/manifest/registry、未触碰进程或 GPU。六项阶段证据的新提交由主执行者推送回读后另记；剩余 C/D、八项 best 诊断与统一目标评价仍按原范围继续，最终交付待后续完成。

- **22:22 英文 C 完成（阶段证据）**：En-3 covid C 于 `2026-11-17T22:21:14.597514+08:00` 完成源域选模训练，固定矩阵为 7/8。C best 为第 4 轮/2040 步，实际训练 9 轮/4590 步，源域等权 Macro-F1 为 0.8422665456225815、BCE 为 0.38529584113548565，恢复 0 次，重载源预测最大差为 0。C 的样本整体 Macro-F1 为 0.8106662949685954，低于 A 的 0.820092433132066；C 域内 gossipcop/politifact Macro-F1 为 0.8055087010012607/0.8790243902439024。聚合口径方向不同，不笼统称源任务全面提高。best SHA-256 为 `f8d515e277f94e48cf7f5b351c3f7739d14b16effac6270db60dbd5a23248847`；七项 best 均 `retained_local`、`backed_up=false`，完成项 last/optimizer 已按核验后策略清理。C 正式训练闭合会话 10749.6421 秒、处理 token 220437165、峰值 allocated 显存 4.8175 GiB，时间含 CPU/源验证/IO。22:22:05+08:00 源结果审计对七项各 20 条检查通过，C best 末次更新 `s(t)=1`，英文 A 仍为 0.5；22:22:17+08:00 既定 79 个保护对象核验通过。22:22:18+08:00 的进程观察显示英文 D 已开始，其首个正式调用记录为 22:21:21.489487+08:00、retry_id=0；best 诊断和目标评价仍为 0/8。状态快照累计预算 35186.2724 秒、新增资产约 3.289 GiB、磁盘空闲约 83.339 GiB。新增索引 `numerical_trajectory_audit.json` 保留 A/C 首轮零辅助项数值分歧的限定观察与未知来源，不据此新增重跑或归因；`execution_ref_byte_audit.json` 记录 33 源码/8 配置/固定 probe protocol 与正式 c6 的原字节匹配。正式执行 SHA 保持 `c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`，架构标签保持 `24a074827142b07f5736f021a8289a01406a12d6`；最近已读回的是六项阶段 `91ccef5f9c0d8f206a57911023d5eb3ea6908d98`（`remote_readback_six_runs.json`），本次七项快照仍待发布。此次仅依据保存证据更新 response、本日志与 validation_summary 后续计数，保留早期阶段历史，未重测历史 CPU 用例、未启动模型/目标审计、未动运行代码/配置/registry/METHOD/进程或 GPU。最终交付待 D、全部 best 诊断、统一目标评价及归档完成。

- **协作规范 v0.2 发布任务**：[Issue #1](https://github.com/MrLi258/CIRM-FND/issues/1) 记录本次用户明确授权及验收。新增正式协作规范、任务/结果模板和架构历史元数据；更新 AGENTS、研究入口、渠道说明与备份默认流程，使完整尝试可在同一 Issue 连续完成。
- 本次只登记既有 proposed_v1 为未评比的沿用入口，不接入运行时加载器，不发起模型晋升评比。负结果、失败和父版本都纳入后续归档规则。
- 本次是 GitHub 文档与元数据工作，未访问本机 GPU、终端或队列，未启动实验。保留 CURRENT_STATE、HANDOFF_CURRENT、evidence 及历史结果原字节；现存进度仍是其原时点的磁盘快照。远端发布与回读结果以 Issue 关联 PR 的最终提交回执为准。

- 按用户最新决定，后续 Codex 与网页版 ChatGPT 的研究交接全部通过 [GitHub 仓库](https://github.com/MrLi258/CIRM-FND)，默认分支 `main`。用远程已核验的提交 SHA 和其中的证据路径交接；后续评审与决策保存于仓库。网页版若只有只读权限，等待有权限的人员通过 GitHub 保存评审，不假设自动回写。
- 停止原生会话发送、拉取评审和旧研究 Page 维护。旧会话、Page 和实际回执作为历史保留，见 [route.json](route.json) 与 [首轮记录](rounds/20261116_initial_handoff/)。
- 补充 [已完成微调全文运行的轻量归档](../../reports/finetune_fulltext_20261113/completed_records_20261117/README.md)：176 条运行记录、175 个 seed 2021 作业，逐文件保留原始字节哈希；索引指标取自 target_metrics，使用 0–1 数值。当前进度是磁盘快照，未核验实时进程。
- 同步前完成 8 项 CPU 测试、训练队列 dry-run、两条大 batch 轨道哈希检查，以及合成输入的并行/分窗核对。检查未使用 GPU、没有启动训练或改变队列。刷新档案不代表已推送，实际远程版本以 GitHub 提交记录为准。

## 2026 年 11 月 16 日

- 用户授权建立并维护固定研究档案与可替换评审会话工作流。
- 找到现有 ChatGPT 项目 `ThinkThesisModelFrame`；用户明确选择“CIRM-FND实验起步”并要求发送本次交接。
- 研究事实以已完成实验和实际源码为准；历史完整包继续保留，当前档案单独维护。
- 在线页面和首次消息的实际交付状态以 `route.json`、`rounds/` 中的工具回执为准。

- 已创建私有在线页 https://chatgpt.com/space/page_e02ffbab2b6c8191b94657ccf1e50ba7 ，正文与三个附件引用已回读，附件大小和 SHA-256 与本地一致；未检查网页视觉排版。
- 本次完整报告与聚焦评审请求已由原生发送工具接受，目的会话显示 active；最近完成历史仍是旧轮次，新的回答及消息全文回读待取回。未重发。
- 本地刷新脚本实际执行成功；已核验四组协议标签、文档链接、UTF-8、证据哈希和 ZIP CRC。没有修改训练代码、配置或运行终端。

- 用户询问回复可见性时，已通过原生 read_thread 取回本轮完整评审，确认发送内容出现在目标会话，状态 completed。评审存入 rounds/20261116_initial_handoff/review.md，等待本地逐项核验；未采纳为事实或启动训练。

## 2026-11-18　Issue #6 本地接手

本地 Codex 按用户直接指令接续 task_revision 1，固定契约提交为 `4ece8b6068bd1d6127cfbae1edca2c8b34f8fba4`，基准规则为 `c88f7bf306ea63ae93adf4cf850f369a8cf957d9`。首次读取时 Issue 为 open、评论数为 0，PR #7 为 Draft。接手回执已在 Issue 读回（评论 6973540069）。新 worktree 为 `cirm-issue-6`。两折源资产和本地 encoder、旧 D 初始化和最佳权重的实测记录见 `reports/issue-6/offline_assets.json`。Explorer 独立窗口的无训练试验见同目录 `console_independence_probe.json`。正式训练状态以当轮回执为准。

## 2026-11-18　Issue #6 中文 R1 状态文件中断与恢复核验

17:49:31 的本机日志记录 Windows 拒绝将 live.json.tmp 原子替换成 live.json。R0 已完成，R1 的首次尝试完成了 74 个有限优化步；第 50 步的 last/best 和 AdamW、采样、早停、RNG 身份已在 CPU 核验。原失败和账本保存在 reports/issue-6/recovery_r1/before。用户在终端结束后再次唤起，本轮按原契约 9.3 使用 R1 的一次同配置恢复。运行层提交 cc5141680f050e0958589099e584fc839a23a1fd 处理 Windows 状态发布冲突；训练数学、配方、原执行与计划身份固定。实际重启状态以本轮独立回执为准。
## 2026-11-19　Issue #6 正式训练结束

用户再次唤起后核验了 03:41:07 +08:00 的终端完成标记、互斥锁、已退出的进程身份、关闭的 GPU 账本，以及八个源选 best 的文件 SHA-256。中文 R1 在首次状态写入中断后使用了一次恢复，七项新训练全部完成，英文 R1 复用已登记旧 D。预检至正式训练合计 34521.23 秒。八个源验证域等权 Macro-F1、入选 epoch/step 和权重路径保存在 `reports/issue-6/postprocess/training_acceptance.json`。后处理按修订 1 依次执行源诊断、固定目标评价和本机结果归档。
## 2026-11-19　Issue #6 后处理终端归档恢复与收尾

09:25:45 +08:00，前 18 个阶段正常关闭后，CPU 归档 worker 因缺少 `CIRM_ISSUE6_PLAN_SHA256` 停止。原状态、账本和堆栈已封存。依据锁定计划校验出的哈希，只重启 CPU 归档步骤，10:14:23 +08:00 写入 `POSTPROCESS_COMPLETE`。八份目标指标已按保存预测复核，480 个槽位均可评价，其中 478 个达到预声明收敛标准。详见[恢复身份](../../reports/issue-6/postprocess/archive_recovery/recovery_lock.json)、[逐折判定](../../reports/issue-6/final/report.md)和[交付位置](rounds/20261118_issue-6_conditional-mmd/delivery.md)。

## 2026-12-22　Issue #15 Stage A 评测归档

用户在训练结束后唤起继续评测。2026-12-21 23:59:45（UTC+8）完成 36 组单次目标评测，另复用 G1 九折。见[执行回传](rounds/2026-12-21_issue15_stage_a_eval.md)。只提交草稿，等待评审，无晋升决定。隔离工作树旧进度为 175/226，早于已发布的 183/226。按本次根目录隔离要求，未使用主工作树的历史进度刷新，保留 CURRENT_STATE、HANDOFF_CURRENT 和 evidence 原时间。
