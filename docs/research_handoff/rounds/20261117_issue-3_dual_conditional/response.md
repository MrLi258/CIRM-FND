# Issue #3 执行回传（进行中快照）

角色：Codex 执行者。Issue #3／task_revision 1／attempt_id issue-3。此文件不是本轮最终实验结果；任务继续执行中。

## 实际完成范围

2026-11-17（Asia/Shanghai）已读取基准规则、协作规范 v0.2、Issue 当前修订与评论，建立独立 worktree `D:/course_files/mentor_group/graduate_paper/cirm-issue-3` 和分支 `codex/issue-3-dual-conditional`。已实现 A/B/C/D 四种方法、有限运行器、源域诊断和统一目标评价门禁。

41 项 CPU 用例通过，28 项 split／encoder 哈希匹配；真实源域 tokenizer 覆盖通过。八项 CUDA BF16 encoder／FP32 下游 smoke 全部通过，每项 20 步，累计预算 189.4277 秒；固定批 BCE 下降，模块更新和重载核验通过，重载源预测差值均为 0。正式训练从公共未训练初始化重置，不沿用 smoke 权重。

旧队列最初占用 GPU，因此记录 waiting_for_resource。用户随后表示已自行停止旧进程、释放 GPU；12:30+08:00 只读核验后进入 smoke。未由 Codex 终止旧任务，原工作树／检查点仍保留。

## 执行与输入身份

- base_commit：`c483208d46bef1f2e6d46e8f4fa29020b446d766`，远端已核验。
- 架构实现／CPU 与 smoke 源码快照：`24a074827142b07f5736f021a8289a01406a12d6`；源码逐文件哈希见 `reports/issue-3/implementation_checks.json`、`run_plan.json` 和各 `smoke.json`。
- 正式 execution_code_ref：以正式计划锁定后 `run_plan.json` 及逐运行 manifest 为准；本快照尚未伪造正式 checkpoint。
- 两折 Weibo21 disasters／En-3 covid，train/split seed 2021，B32；实际 encoder revision、分窗、采样顺序、初始化哈希见 `initialization_manifest.json`、`run_plan.json`。
- 真实命令与阶段入口见 `reports/issue-3/README.md`；运行顺序固定，所有未完成／失败单独保留。

## 结果与解释

本快照只证实实现检查和 smoke。正式四格成绩、best 条件领域探针、专家干预和目标指标尚待执行，不能从 smoke BCE 下降推出解耦或泛化结论。`paired_results.csv` 中缺失分数保持空值；单 seed、既见目标的探索性质和容量增加 1,082,623 参数须在后续结论中保留。

## 归档、默认项与远端

四版本方法和配置位于 `CIRM-FND/variants/<variant_id>/`，登记见 `registry.yaml`。四个 `arch/<variant_id>-r1` 标签均指向架构实现快照，并经 GitHub refs 回读；约定不移动，不声称平台保护。

CPU 检查、输入与旧资产保护见 `reports/issue-3/`；79 个受保护源码／旧 best 对象及原工作树 HEAD 核对一致。本轮未训练 best 不能称为已保留；后续实际资产以 `asset_status.json` 和逐运行 manifest 为准。数据、预训练权重、checkpoint、表示缓存不上传 GitHub。

主要 [Draft PR #4](https://github.com/MrLi258/CIRM-FND/pull/4) 已创建，本轮继续在同一 PR 交付。champion／旧默认入口未变，不自动合并。最终 evidence_snapshot_commit、PR head、delivery_commit 和远端逐项回读结果将在最终 Issue 回执记录，避免文件自引用。

预算仍为八项正式配置、48 GPU 小时、20 GiB 新资产、25 GiB 空闲底线、每项一次恢复。实施时将其中 2 小时预留给诊断／评价，46 小时停止优化器工作；不能以预留不足为由超出 48 小时。后续建议保持 proposed，不自动增加基线、折或 seed。
