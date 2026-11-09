# 各模型资源需求与时间估计

基于本机真实源数据测量。下表为各自默认数据/协议的一折一seed，最多20epoch；DEAR/MERMAID包含全部训练阶段。MDFEND/M3FEND是reference，不能与DG指标混排。英文十模型DG没有完整计时基准，不借用M3FEND参考用时替代。

| 模型 | 下游参数 | encoder/head峰值reserved GiB | 进程RAM GiB | 热缓存组件分钟 | 冷缓存组件分钟 | 已验收.pt MiB |
|---|---:|---:|---:|---:|---:|---:|
| [ERM](../ERM/docs/RESOURCE_BUDGET.md) | 769 | 0.574 / 0.057 | 1.59 | 4.3 | 5.3 | 0.08 |
| [TextCNN](../TextCNN/docs/RESOURCE_BUDGET.md) | 1,032,833 | 0.574 / 0.137 | 1.62 | 3.8 | 4.8 | 23.72 |
| [BiGRU](../BiGRU/docs/RESOURCE_BUDGET.md) | 1,576,449 | 0.574 / 0.258 | 1.67 | 2.4 | 3.4 | 36.16 |
| [PlainMoE](../PlainMoE/docs/RESOURCE_BUDGET.md) | 5,261,958 | 0.574 / 0.273 | 1.77 | 3.2 | 4.1 | 120.60 |
| [EANN-Text](../EANN-Text/docs/RESOURCE_BUDGET.md) | 1,282,505 | 0.574 / 0.141 | 1.75 | 1.8 | 2.8 | 29.45 |
| [VREx](../VREx/docs/RESOURCE_BUDGET.md) | 769 | 0.574 / 0.057 | 1.87 | 2.3 | 3.2 | 0.08 |
| [GroupDRO](../GroupDRO/docs/RESOURCE_BUDGET.md) | 769 | 0.574 / 0.057 | 1.90 | 1.6 | 2.6 | 0.09 |
| [CIRM-FND](../CIRM-FND/docs/RESOURCE_BUDGET.md) | 5,559,447 | 0.574 / 0.482 | 2.05 | 9.3 | 10.2 | 127.44 |
| [MDFEND](../MDFEND/docs/RESOURCE_BUDGET.md) | 5,886,791 | 0.629 / 0.297 | 1.66 | 12.3 | 13.2 | 134.93 |
| [M3FEND](../M3FEND/docs/RESOURCE_BUDGET.md) | 11,035,228 | 0.713 / 0.410 | 1.82 | 19.7 | 22.6 | 253.28 |
| [DEAR](../DEAR/docs/RESOURCE_BUDGET.md) | 263,562 | 0.574 / 0.051 | 2.00 | 2.7 | 3.7 | 2.60 |
| [MERMAID](../MERMAID/docs/RESOURCE_BUDGET.md) | 3,742,808 | 0.574 / 0.105 | 2.15 | 12.7 | 13.7 | 233.62 |

估算公式：T_train=Σ_stage ceil(N_stage/B_stage)×20×实测秒/step；T_val=20×实测验证秒；共享冷编码≈ceil((N_train+N_val)/16)×实测秒/batch。checkpoint按实测写入与阶段额外开销代理另计。reference验证按子集吞吐线性外推，M3全量KMeans未计。

中文十模型当前单折单seed热缓存组件合计约 44.0 分钟。直接乘9折×3seed得到粗排期量级约 19.8 小时；这是以politics折代替所有折的粗推，未计其他折样本量差异、目标评估、进程启动、独立恢复、下载/写盘，也没有提前停止收益。不能当成实测campaign时长。

建议初始排期在组件估计上保留1–2倍人工缓冲，再加固定启动/I/O开销；不是统计置信区间。编码cache跨模型/种子/折复用一次，不能重复累加。PyTorch reserved不是整张显卡用量，也不是最低硬件需求。

存储：原正式队列约Weibo21 15.74GiB、En-3 3.58GiB、CIRM消融36.73GiB checkpoint保留量；消融超25GiB active预算，按3×99-run分片执行并明确归档。项目软预算60GiB，磁盘保留25GiB，cache≤12GiB。具体生成时状态以reports/queues/*/queue.json为准。

本轮没有启动正式长训练。需要改变encoder/L/batch/精度/结构时，旧资源估计失效，先用真实源训练数据重新校准。

## 跨数据视图的缓存容量

共享缓存必须encoder、文本、长度、dtype等完全一致。128-token DG与170-token reference不能合并为同一份H。按已准备数据条数估算未来全视图缓存（含最终评估阶段才允许读取的target表示；本轮没有生成这些target缓存）：

| 数据视图 | 记录数 | 长度 | 理论H+mask GiB |
|---|---:|---:|---:|
| Weibo21 DG | 8713 | 128 | 1.60 |
| Weibo21 reference | 9128 | 170 | 2.23 |
| En-3 DG | 26341 | 128 | 4.85 |
| En-3 reference | 30347 | 170 | 7.42 |

全视图合计约 **16.10 GiB**（未扣同视图重复文本，也未计文件头），超过12GiB cache预算。完整中英文DG与reference长期同时保留需要分批归档可重建缓存或另行调整预算；本轮不自动删除任何缓存。

三个正式队列的checkpoint估计合计约56.05GiB，还未加现有环境/数据/缓存，不能全部常驻在60GiB项目软预算内。各模型单独可运行，不代表全部campaign产物可以同时保留。
