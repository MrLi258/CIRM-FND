[Codex 接手]

Issue / task_revision / attempt_id：#3 / 1 / issue-3。
variant_id / parent_variant：A cirm_mask_uncond_v1、B cirm_dual_uncond_v1、C cirm_mask_cond_v1、D cirm_dual_cond_v1；父版本均 proposed_v1。
已读取：基准 AGENTS.md、研究入口与 HANDOFF_CURRENT、COLLABORATION v0.2、CURRENT_STATE、DECISIONS、OPEN_QUESTIONS、TASK_TEMPLATE、RESULT_TEMPLATE、variants/README；Issue 当前修订与最新评论（接手前评论数 0）。本机未发现同任务运行/worktree；评论非原子锁。
授权来源：用户在本地 Codex 当前会话明确要求接手并执行本 Issue 整轮；覆盖实现→CPU/梯度检查→真实数据 smoke→固定 8 项训练→best 诊断→统一目标评价→分析归档及 PR；不合并、不晋升。
base_commit：c483208d46bef1f2e6d46e8f4fa29020b446d766，已通过 GitHub 内容读取及 origin main ls-remote 核验。
任务分支：codex/issue-3-dual-conditional。
独立工作树：D:/course_files/mentor_group/graduate_paper/cirm-issue-3。
范围与预算：Issue §2/§5/§10；中文 A→B→C→D、英文 A→B→C→D，seed/split 2021，B32；最多 8 正式配置，每项 20 epoch/patience 5、smoke≤20 steps、恢复≤1；总 48 GPUh，新资产≤20 GiB，保留 25 GiB 空闲及原子保存余量。
保护范围：D:/course_files/mentor_group/graduate_paper/experiments 原 main 工作树、已有修改、独立终端、队列、全部旧检查点与依赖。仅 fetch 新基准并创建独立 worktree，未 pull/切换原分支。
当前阶段：implementation；GPU 阶段 waiting_for_resource。本机进程只读观察发现旧 run_finetune_fulltext_seed2021.py（PID 18664/22680）及 evaluate-job 249_en3_dear_gossipcop_2021（PID 34448/7452）仍在运行；未调用 GPU 诊断、未终止进程。D 盘可用约 87.27 GiB（当次快照）。
计划交付：四版本代码与固定标签、真实执行 manifest/检查证据/八项状态、机制与目标结果（或逐项阻塞）、资产状态、关联 PR 和远端回读 SHA。
记录时间：2026-11-17 12:10:30+08:00。
