# Issue #3 夜间离线运行与再次接手

用户在本地会话说明寝室夜间会断网，要求停止持续在线监控，待实验运行后再唤醒 Codex 完成余下任务。本页是这次交接，不是整轮研究完成回执；原 Issue #3 修订 1 的完整授权、固定清单与预算继续有效。

## 当前实测状态

快照时间：2026-11-17T23:48:34.5239117+08:00，详见 `reports/issue-3/offline_handoff.json`。

- 正式训练 7/8 完成；英文 D 首次调用正在第 4 轮，最后记录 step 1910，最近完成的第 3 轮源域等权 Macro-F1=0.8404871983420472。这不是 D 最终结果。
- best 机制诊断 0/8、目标评价 0/8。静态报告 `attempt_status.json` 仍是 22:22 的七项快照，未来不能靠该旧文件判断当前计算是否结束。
- 保守 GPU 会话累计约 11.2115/48 小时（含活动估计与 CPU/IO）；新增 outputs+reports 约 5.2417/20 GiB；D 盘可用约 81.3893 GiB。
- 驱动 PID 24608，父链 26616→21884（Codex app-server）→32552（应用）；D Python launcher/worker 为 33168/35728。必须核对创建时间及命令，PID 本身会被复用。
- 独立工作树 `D:/course_files/mentor_group/graduate_paper/cirm-issue-3`，分支 `codex/issue-3-dual-conditional`；共享只读 Python 在 `../experiments/.venv/Scripts/python.exe`。
- 正式执行引用 `c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`；此前七项证据提交 `0ce4a44b92fa2247d476238ee2c305be92d389c1` 已远端读回，凭证 `remote_readback_seven_runs.json`。本交接的发布引用另由 Issue 回执提供，避免自引用。

## 今晚如何继续

现有有限驱动 `scripts/run_issue3_console.ps1` 会自行完成剩余正式训练 → 对 completed best 运行固定源域诊断 → 锁定可评价集合 → 一次统一目标评价。它不等待助手逐阶段发送新指令，不自动合并或晋升模型。最终 CPU 审计、分析、图表、全部版本登记与 GitHub 交付仍待用户唤醒助手后完成。

编码器和 tokenizer 使用本地路径及 `local_files_only=True`（冻结 `finetune_fulltext/encoding.py:39-41`）；已安装的 Python 环境、输入和权重均在本机。计算阶段本身无需 GitHub 或聊天联网。停止助手轮询不会向训练发送停止命令。

**当前驱动属于 Codex app-server 的进程树，未迁移为独立系统服务，也没有验证应用退出后的存活。今晚保留 Codex 应用、现有终端与电脑运行；不要退出应用、关机、主动休眠或重新启动训练。** 本次仅核对电源设置：交流电自动睡眠 0 秒（从不），电池模式为 600 秒；没有修改系统电源策略。屏幕显示关闭与主动让电脑休眠应区分。

不新增后台同步、定时任务或第二个训练驱动。助手离线期间不观察新异常；本地驱动会记录它能捕获的异常并按已冻结边界停止。不能保证断电、应用崩溃或系统终止后无需恢复。

[官方终端文档](https://learn.chatgpt.com/docs/integrated-terminal)说明终端按项目/工作树组织；它没有提供本机这条 exec 启动链在关闭应用后继续存活的保证。以上运行判断主要依据本机进程链与冻结脚本，而不是把产品说明当作离线耐久性测试。

## 再次唤醒后先做什么

先读本页、AGENTS、研究交接入口、Issue 当前修订和最新评论。保持原工作树、旧队列、检查点和当前活动进程。

1. 只读检查 `console_status.json`、`console_workflow_result.json`（如存在）、`resource_ledger.json`、全部 manifest、控制台事件和实际进程的 PID/创建时间/命令。不要把旧 `running` 当作进程存活，也不要把 `live.json` 在诊断期间不再更新当作挂死。
2. **任一匹配 driver/worker 仍在运行时，不再次启动 driver、train、diagnose 或 evaluate-target。driver 消失但 worker 仍活也先等待和核验。**
3. 完整计算终态需要 workflow result 的完成时间、console 的 `gpu_workflow_completed`（或有真实停止原因的 `partial`）及 ledger.active=null 相互一致；还须核对各运行完成标记。单一 marker 不等于全部探针成功或整轮交付完成。
4. 若为 `needs_attention` 或进程消失，先确定停在哪个阶段及预算/资产状态。正式训练仅允许原 manifest 的一次同配置恢复，不能因聊天断线就记作新恢复或盲目重启。已有 target lock 后禁止再训练。
5. 诊断失败不自动重拟合；保留 cache、diagnostics lock、probe_fit_records 中 claimed/complete 记录。target started marker 存在但 result 缺失时，禁止隐藏的重复目标评价。不要删除锁、清空日志或重置计数来绕过上限。

优先依据持久化文件重建状态，不要求用户复述夜间经过。若用户只说“继续 Issue #3”，即在原授权内继续检查和收尾，不重新请求已授权阶段许可。

## 计算终态后的原范围收尾

使用现有只读共享 Python，按依赖顺序完成，不先启动新训练：

- `scripts/audit_issue3_completed_sources.py`：全部实际 completed 源结果。
- `scripts/audit_issue3_diagnostics.py`、`scripts/audit_issue3_targets.py`：仅在终态门禁通过后执行真实审计；脚本和合成检查已存在，但目前真实审计尚未执行。
- `scripts/verify_issue3_preservation.py`、`scripts/export_issue3_console.py`，再生成 `scripts/report_issue3.py` 的最终汇总。记录全部 408 线性＋36 MLP 槽位的真实状态、112 专家干预/80 专家对的适用数量，缺失不填零，不为失败重拟合。
- 制图环境已在 `outputs/issue-3/plot_environment`，matplotlib 3.11.2，独立于训练环境；`MPLCONFIGDIR` 指向其 `mplconfig` 子目录。先核对三份真实审计，再运行 `scripts/plot_issue3_results.py` 的门禁/渲染并目视检查 PNG。图仅展示核心点，完整结果表仍保留。
- 按折分别分析四格、所有 probe/专家证据与科学限制，更新四份 METHOD、registry、轮次 response、DECISIONS/OPEN_QUESTIONS/JOURNAL，再 refresh。不改 champion/旧默认，不合并 PR。
- 先锁定最终汇总再制图，避免随后重写图的输入文件造成 manifest 哈希过时。所有报告/图/隔离环境均计入存储；最后单独核对实际资源/资产及旧对象保留。
- 发布最终 evidence snapshot，再保存远端读回凭证并交付；PR head、完整 SHA、关键路径和 Issue 回执都需实际读回。PR #4 现为 Draft、未合并。

现有准备材料：`final_archive_review.md`、`final_execution_review.md`、`mechanism_analysis_guide.md`；它们是阶段性审查，不是最终验收。新增 `source_aggregation_analysis.md`、`numerical_trajectory_audit.json` 和 `paired_warmup_trajectory_audit.json` 是限定源证据分析，不能代替真实机制/目标结果。

探针低分不证明独立；单 seed、曾观察目标、容量和早停/爬坡差异须保留。相同初始 RNG/采样仍出现首轮零辅助阶段数值分歧，具体来源未定位；不能据此宣布 bug、seed 方差或已定位 CUDA 原因，也不擅自重跑。
