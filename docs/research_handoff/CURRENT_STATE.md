# CIRM-FND 当前研究状态

整理时间：2026-12-25T18:03:49+08:00。进度来源时间：2026-11-17 12:29:03 +0800。结果快照时间：2026-11-16 17:23:27 +0800。

## 已保存的实验进度

seed 2021 完成 183/226，剩余 43 项。

- CIRM-FND 完整模型：14/14。
- 中文消融：72/72。
- 基线与参考：97/140。

进度文件最后记录状态 `worker_failed`，当前项 `250_en3_mermaid_gossipcop_2021`，batch=32。这是磁盘快照；本次维护未核验实时进程，不据此估算剩余时间。

## 已完成的可比结果

同 seed 2021 的 Macro-F1，单位为百分数；变化单位为百分点。

| 数据与协议 | 冻结与截断 | 微调与全文 | 变化 |
|---|---:|---:|---:|
| Weibo21 未见域 | 82.57 | 83.89 | +1.32 |
| En-3 未见域 | 54.44 | 45.83 | -8.61 |
| En-3 已知域 | 81.95 | 85.15 | +3.20 |
| Weibo21 已知域 | 90.05 | 90.08 | +0.03 |

新旧同时改变编码器是否训练、文本处理及部分 batch、精度和 dropout 行为，不能作单因素归因。未见域与已知域使用不同协议；单种子不报告跨种子 SD。新全文路径按编码器位置上限分窗后拼接 token 表示，并非全局无限长注意力。

## 当前结论

模型具备真假分类能力，但“内容表示去域—专家形成通用判别分工—辅助约束改善未见域泛化”的证据链尚未成立。原有领域头能从内容表示读出领域信息；门控平衡、低一致性损失和总准确率不能替代机制验证。具体测量范围与限制见完整报告，后续验证见 OPEN_QUESTIONS.md。

专家的目标是域无关的判别能力，例如矛盾或逻辑线索，不是军事、健康等领域专家。当前没有语义分工标签，也未证实这些能力已自动形成。

## 版本与证据

- 本地 Git HEAD：`5e7fa96a6c14b502b0960a6c964466d317ddfbf3`；已有跟踪文件改动：true。此 HEAD 只标识当前工作区基底，不代表各次训练实际源码。
- 实际训练版本以 run manifest、封存 runtime_source 和源码哈希为准。
- 结果与诊断快照：`output/cirm_chatgpt_handoff_20261116`；证据 SHA-256 见 `evidence.json` 和原包 `manifest.json`。
- 进度源：`reports/finetune_fulltext_20261113/progress_seed2021.json`；旧批次与新批次分别保留。
- 唯一交接渠道：[GitHub 仓库](https://github.com/MrLi258/CIRM-FND)，默认分支 `main`。交接入口为 `docs/research_handoff/HANDOFF_CURRENT.md`，按远程已核验的提交 SHA 和仓库文件路径定位。

本次刷新只生成本地文件，不确认远程发布。评审保存于 `docs/research_handoff/rounds`；网页版只有 GitHub 只读权限时不能自动回写，须核验 GitHub 上的评审记录后才算回传。


## Issue #3 独立尝试

任务修订 1；状态 `completed`，阶段 `archive`。
此处来源为本地 [attempt_status.json](../../reports/issue-3/attempt_status.json)，证据时间 2026-11-18T08:48:18.041456+08:00。
完成情况：固定四种方法；真实 smoke 8/8，正式训练 8/8，最佳权重诊断 8/8，目标评价 8/8。。正式完成 8/8；GPU 累计 49876.6092209816 秒。
接手基准 `c483208d46bef1f2e6d46e8f4fa29020b446d766`；新旧运行分开登记，默认模型未变。
上述旧队列进度来自只读资产根 `D:\course_files\mentor_group\graduate_paper\experiments`，不是本任务训练进度。

## Issue #6 类别条件 MMD

源训练队列于 2026-11-19T03:41:07.134516+08:00 完成。已核验 8 个源选 best；预检至训练累计 GPU 阶段 9.5892 小时。见[训练验收](../../reports/issue-6/postprocess/training_acceptance.json)和[本轮交付](rounds/20261118_issue-6_conditional-mmd/delivery.md)。

后处理于 2026-11-19T10:14:23.118334+08:00 完成，包括 480 个可评价探针，其中 478 个达到预声明收敛条件。八格目标指标、逐折机制判断和归档恢复见[最终报告](../../reports/issue-6/final/report.md)与[关闭账本](../../reports/issue-6/postprocess/phase_ledger.json)。

## Issue #10 CIRM-FND v2（冻结底座 LoRA-MoE 与 3-Seed + En-3 确认）

G1 共 30 项，含复用的 Stage 2B 九项。Weibo21 每个种子九折，单模型报告种子 2021、2022、2023 的均值 ± 样本标准差。

| 数据与汇总口径 | Accuracy | Macro-F1 |
|---|---:|---:|
| Weibo21 域等权 | 86.95% ± 0.69% | 85.55% ± 0.72% |
| Weibo21 按各折样本数加权 | 87.28% ± 0.37% | 85.92% ± 0.34% |
| En-3 三折域等权（仅 seed 2021） | 59.83% | 55.37% |

Weibo21 域等权 ECE 经源域温度 `T_src` 校准由 11.63% 降至 6.83%。三种子概率集成的域等权 Macro-F1 为 86.04%，单列供参考。

G1 的选择参考了 Weibo21 目标域结果，本轮只检验跨种子稳定性。单模型域等权 Macro-F1 未达到预设的 86% 门槛，未晋升，`champion.yaml` 保持不变。见[结果汇总](../../reports/issue-10/stage2c/stage2c_summary.md)和[执行回传](rounds/2026-12-20_issue10_stage2c_eval.md)。

## Issue #15 Stage A

Weibo21 九折域等权，seed 2021，B32。36 项新运行，复用 G1 九折。单种子探索，未晋升。见[归档](../../reports/issue-15/stage_a/stage_a_summary.md)。

| 方法 | Macro-F1 | Accuracy | AUROC |
|---|---:|---:|---:|
| A0 | 85.394% | 86.854% | 92.608% |
| A1 | 85.114% | 86.515% | 92.727% |
| A2 | 85.333% | 86.747% | 92.292% |
| A3 | 85.211% | 86.672% | 93.405% |
| G1 | 86.198% | 87.526% | 92.622% |

## Issue #19 双语评测

seed 2021，B32，域等权，单种子探索。Weibo21 九折与 FineFake 六折分别汇总。见[源选与目标评测归档](../../reports/issue-19/bilingual/bilingual_summary.md)。

| 数据 | 方法 | Macro-F1 | Accuracy | AUROC |
|---|---|---:|---:|---:|
| weibo21 | A0 | 85.394% | 86.854% | 92.608% |
| weibo21 | A1 | 85.114% | 86.515% | 92.727% |
| weibo21 | A2 | 85.333% | 86.747% | 92.292% |
| weibo21 | A3 | 85.211% | 86.672% | 93.405% |
| weibo21 | G1 | 86.198% | 87.526% | 92.622% |
| weibo21 | V3_hetero | 84.415% | 85.835% | 91.498% |
| weibo21 | V3_debiased | 85.958% | 87.348% | 92.225% |
| weibo21 | V3_full | 85.200% | 86.671% | 92.072% |
| weibo21 | V3_debiased_zero | 85.935% | 87.325% | 92.225% |
| weibo21 | V3_full_zero | 85.224% | 86.677% | 92.072% |
| finefake | FT_ERM | 75.659% | 76.039% | 83.403% |
| finefake | A0 | 76.599% | 76.733% | 84.401% |
| finefake | G1 | 76.499% | 76.725% | 84.910% |
| finefake | V3_full | 75.517% | 75.634% | 83.772% |
| finefake | V3_full_zero | 75.405% | 75.549% | 83.772% |

## Issue #22 FineFake 十方法与三种子复核（已完成）

FineFake 六折，15,283 条，split_seed=2021，B32。共 96 个模型，新增 72 项，复用 #19 的 24 项。零偏移诊断和概率集成不重复计数。见[十方法表和双语留一域归档](../../reports/issue-22/completion/completion_summary.md)及[训练与终评账本](../../reports/issue-22/completion/training_receipt.json)。

单模型域等权 Macro-F1（%），训练种子 2021、2022、2023。Weibo21 九折单列，不与英文混合。

| 方法 | 均值 ± 样本标准差 |
|---|---:|
| G1 | 76.862 ± 0.486 |
| A0 | 76.328 ± 0.312 |
| FT_ERM | 75.476 ± 0.317 |

G1 相对 A0 平均 +0.534 个百分点，折级双侧精确 p=0.15625。已观察目标域上的探索性复核，未晋升。
