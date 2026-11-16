# 实验总账

归档日期：2026-11-13。范围：本轮已完成的 CIRM-FND、消融和基线对照。以后有新设置时另建批次，保留本页链接的原始记录。

| 批次 | 协议与设置 | 完成的作业 | 实验记录 |
|---|---|---:|---|
| `cirm_full_20261109` | Weibo21、En-3 留一领域；冻结编码器、128 token；完整模型及 Weibo21 消融 | 306/306 | [报告](cirm_full_20261109/EXPERIMENT_REPORT.md) · [逐次指标](cirm_full_20261109/ALL_RUNS.csv) · [完成验收](cirm_full_20261109/FINAL_REVIEW.md) |
| `baselines_full_20261110` | 同协议的 9 个纯正文基线；复用 CIRM-FND 36 项和中文 PlainMoE 27 项 | 297/297 | [报告](baselines_full_20261110/EXPERIMENT_REPORT.md) · [逐次指标](baselines_full_20261110/ALL_RUNS.csv) · [20 项补验记录](baselines_full_20261110/cache_acceptance_repair_20261112/recovery_summary.json) |
| `reference_full_20261112` | MDFEND（Weibo21）、M3FEND（En-3）原划分参考；使用领域 ID，M3FEND 另用辅助特征 | 6/6 | [报告](reference_full_20261112/EXPERIMENT_REPORT.md) · [逐种子结果](reference_full_20261112/results/) · [配置快照](reference_full_20261112/runtime_source/) |
| `dual_domain_20261112` | 纯正文基线补已知域；MDFEND/M3FEND 补适配后的未见域；已知域 170 token，新增未见域 128 token | 90/90 | [报告](dual_domain_20261112/EXPERIMENT_REPORT.md) · [逐次结果](dual_domain_20261112/results/) · [汇总](dual_domain_20261112/combined_results.json) |
| `cirm_seen_20261113` | CIRM-FND 补已知域；Weibo21、En-3 固定划分，冻结编码器、170 token | 6/6 | [报告](cirm_seen_20261113/EXPERIMENT_REPORT.md) · [逐次结果](cirm_seen_20261113/results/) · [含 CIRM-FND 的完整对照汇总](cirm_seen_20261113/combined_results.json) |

作业数是各批次登记完成的数量；复用行不计为新增作业。CIRM-FND 首批有一对等价的消融配置名称，详见[队列审计](cirm_full_20261109/QUEUE_CONTENTS_AUDIT.md)。基线原有的 20 项验收失败保留原始状态和补验记录，补验使用原检查点，没有重新训练。MDFEND/M3FEND 的输入条件与纯正文对照有差异；已知域和未见域也使用不同划分，分数应按协议阅读。

每个批次的 `campaign.json` 和 `campaign.sha256` 保存实际队列与原始校验值。配置、逐次结果和汇总保留原样；原始清单里的绝对路径指向训练机，跨机器使用时按批次目录下的相对位置查找对应文件。MDFEND/M3FEND 参考批次用冻结的 YAML 模板，实际训练种子由队列逐项传入。未提交的训练代码以当时的源码快照或哈希为准，本次归档提交不是训练时的代码版本。

- [数据、划分和编码器版本](experiment_assets_20261113/)：保存审计、元数据和哈希。数据本体、权重、缓存、完整日志和逐样本预测仍在原训练环境。
- CIRM-FND 未见域的训练代码：[原始 Git 快照](code/6cd2899567ab780fb4d3534790ab5999babaf87077403879cf00ded55827456f.zip)。首批基线与 MDFEND/M3FEND 参考批次使用相同的训练代码哈希；相应源码随[参考批次快照](reference_full_20261112/runtime_source/)归档。补跑的两个批次各有自己的 `runtime_source/` 与源码清单。

另行启动的 [RoBERTa 微调 + 正文全量输入复跑](finetune_fulltext_20261113/README.md) 使用 `finetune_fulltext_v1`。该队列与本页的冻结版分别记录，完成的配对结果写入新批次目录。

## 2026-11-17 微调全文记录补充

[已完成运行的轻量归档](finetune_fulltext_20261113/completed_records_20261117/README.md)包含 176 条实际运行记录，覆盖 175 个 seed 2021 作业；轨道、batch 和种子分别保留，另有一个 seed 2022 的早期完成记录。对应磁盘进度快照为 175/226（完整 CIRM-FND 14/14、中文消融 72/72、基线与参考 89/140），来源时间为 2026-11-16 21:45:13 +0800，未由本次同步核验实时进程。

归档保留原始 result.json、run manifest、选模重载信息、协议和 token 覆盖摘要及逐文件 SHA-256；不包含权重、原始新闻或可变 live 诊断。新的研究交接入口为 [当前研究档案](../docs/research_handoff/README.md)。
