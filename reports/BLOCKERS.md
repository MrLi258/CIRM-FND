# 当前阻塞与未运行范围

12 个模型真实 smoke 均通过，无未解决的模型运行阻塞。历史失败已保留并修复，见 IMPLEMENTATION_REPORT.md。

- 按本次授权，正式多折多种子仅 dry-run，尚无正式结果／论文复现声明。
- 全 CIRM 消融队列 checkpoint 预计 36.73 GiB，超过 25 GiB active 预算；三个 99-run shard 已检查，各约 12.24 GiB，后续需要跨片归档策略。
- matched_finetune_v1 与在线 AMP 训练尚未实现；本轮只验收 matched_frozen_v1 及 reference compatibility profiles。
- En-3 十模型 DG smoke 未列入本次默认 smoke 套件；英文数据、辅助输入、真实 encoder 与正式队列已准备，M3FEND 英文 reference smoke 已通过。
- 作者 MDFEND/M3FEND/DEAR 快照缺明确许可文件；见 SOURCE_AUDIT，未擅自补写许可。
