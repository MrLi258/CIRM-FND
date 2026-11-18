# Issue #3 最终远程交付记录

[Codex 执行回传] Issue #3 / task_revision 1 / attempt_id issue-3。研究执行、结果检查、分析与全部版本证据归档：**completed**。

- 实际执行代码：`c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`。
- 最终 evidence_snapshot_commit：`173f30d34a2badfb033baf883913fc771f27cd6f`。
- 架构 implementation_revision 1：`24a074827142b07f5736f021a8289a01406a12d6`，四个 arch/*-r1 标签均重新远端核验，未移动。
- PR：[MrLi258/CIRM-FND #4](https://github.com/MrLi258/CIRM-FND/pull/4)，open / draft / unmerged；默认和champion未改变。
- 此页及读回凭证随后续 delivery_commit 提交；其准确完整 SHA 在最终 PR 正文和 Issue 回执记录，避免文件内自引用。交付提交只补充交接/远端验证元数据，不更换实际执行代码、科学结果或权重。

于 **2026-11-18 01:02:24 UTC** 通过 GitHub connector 远端回读：提交及根tree一致，6个非截断目录树共 **834** 个blob逐路径与本地提交SHA一致；另全文读取 **29** 个关键文件，包括最终response、HANDOFF_CURRENT、完整机制分析、registry、8份manifest、8份target_result、源/诊断/目标/执行审计、资产清单及图表清单。PR head 当时匹配该证据提交。详细真实路径/每文件Git blob SHA/标签对象见 [remote_readback_final_evidence.json](../../../../reports/issue-3/remote_readback_final_evidence.json)。大批预测/拟合记录和二进制图用不可变Git blob身份核验，不能描述成逐个全文复读。

固定版本入口：
- [RESULT_TEMPLATE 完整回传](https://github.com/MrLi258/CIRM-FND/blob/173f30d34a2badfb033baf883913fc771f27cd6f/docs/research_handoff/rounds/20261117_issue-3_dual_conditional/response.md)
- [研究交接入口](https://github.com/MrLi258/CIRM-FND/blob/173f30d34a2badfb033baf883913fc771f27cd6f/docs/research_handoff/HANDOFF_CURRENT.md)
- [完整机制分析](https://github.com/MrLi258/CIRM-FND/blob/173f30d34a2badfb033baf883913fc771f27cd6f/reports/issue-3/mechanism_result_analysis.md)
- [8项四格成绩](https://github.com/MrLi258/CIRM-FND/blob/173f30d34a2badfb033baf883913fc771f27cd6f/reports/issue-3/paired_results.csv)
- [294项执行/资产审计](https://github.com/MrLi258/CIRM-FND/blob/173f30d34a2badfb033baf883913fc771f27cd6f/reports/issue-3/final_execution_audit.json)
- [最终预算快照](https://github.com/MrLi258/CIRM-FND/blob/173f30d34a2badfb033baf883913fc771f27cd6f/reports/issue-3/final_resource_status.json)

完成情况：8 smoke ×20步、8正式、8best诊断、8目标评价；444 probe槽位、112行专家干预、80专家对；0恢复。13.8546/48 GPU阶段小时，新增资产快照4.2928/20GiB、可用82.3275GiB。源/诊断/目标/保护审计通过。59中文线性收敛警告和两项移除主导专家的合法不可评估均保留，无额外拟合。

中文机制not_supported、英文exploratory_support，但英文D几乎只用expert2，不能称五专家有效分工。中文B目标F1最高，英文D最高而AUROC低于A/B。全部为单seed、历史已观察目标上的探索性证据。范围内未完成计算：无；合并/晋升/新增实验不在自动执行范围。

8个best全部retained_local、backed_up=false；16缓存及初始化/采样保留；完成后本轮last/optimizer按规定清理。旧工作树HEAD与79保护项保持一致。GitHub仅归档代码、轻量证据与图表，不含新闻正文、预训练权重、best或表示张量。

最终Issue回执发布后另从远端读回正文并核对最终PR head；该最后操作凭证保存在本地 `reports/issue-3/remote_readback_final_delivery.json`，不能因未把它递归写入自身提交而混淆本次已验证的证据身份。后续评审从上述固定SHA读取，不要重启本轮计算。
