# CIRM-FND 历史实验与模型核对

用户要求在训练机接入 alphaXiv OpenResearch 并分析已运行的实验。本轮使用已保存的训练和诊断产物。评审覆盖 GitHub 主线提交 `93b01f19123ee201ca9f7091e210a09093132d09`、原训练工作目录和两轮机制实验的运行清单。该主线提交标识已归档资料，逐项训练身份以索引的运行清单为准。[受审提交](https://github.com/MrLi258/CIRM-FND/commit/93b01f19123ee201ca9f7091e210a09093132d09)

核对结果为 705 个冻结正式作业、184 个通用微调正式结果，以及两轮机制研究的 16 个比较位置。机制研究中 1 个位置严格复用历史训练。三个来源合计 905 行，每行的目标 Macro-F1 均与可定位的归档指标相符。最新通用队列进度文件记录 seed 2021 完成 183/226，当时的 MERMAID 日志以窗口关闭事件结束。此次核对依据磁盘记录。试跑、测速、恢复检查与独立探针的证据另列于报告内。[分析报告](../../../reports/openresearch_20261119/analysis.md) · [逐项索引](../../../reports/openresearch_20261119/runs.csv) · [增补的八份结果及运行清单](../../../reports/openresearch_20261119/additional_fulltext_records/)

Issue #6 的第二次科学复审已通过并合并。中文折有源机制筛选通过而目标降分的情形，英文三项判定保留 inconclusive。默认模型登记为 proposed_v1。本轮记录 OpenResearch 的本地项目接入与分析，不改变该登记。[第二次复审](https://github.com/MrLi258/CIRM-FND/pull/7#pullrequestreview-5974321549) · [关闭回执](https://github.com/MrLi258/CIRM-FND/issues/6#issuecomment-7008330626)
