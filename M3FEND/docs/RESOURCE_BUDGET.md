# M3FEND 资源与耗时预算

基准：RTX 5060 Ti 16GB / torch 2.7.1+cu128，frozen encoder，FP32计算＋FP16 Token H缓存。B32真实reference子集192/48短测，按全量线性外推。这些数值不适用于finetune或AMP。

| 项目 | 数值／口径 |
|---|---|
| 数据/协议 | en3 / upstream_seen_domain |
| 全量源train/val | 19068 / 5605 |
| 下游参数量 | 11,035,228；不含共享冻结encoder |
| 编码提取GPU峰值reserved | 0.713 GiB；B16，独立阶段 |
| 下游完整训练步骤峰值reserved | 0.410 GiB；正式B32，MERMAID单域阶段B16 |
| 已测进程RAM | 1.82 GiB；不含整个Windows/其他程序 |
| 此源折Token缓存理论量 | 6.03 GiB，含int64 mask近似，不含文件头 |
| 已验收run全部.pt实际量 | 253.28 MiB；best/last及必要阶段资产 |
| 已验收smoke训练循环 | 1.83秒，当前进程新增20步；不含初次下载/缓存/独立reload |

## 一折一seed、最多20 epoch的推算

- 优化更新：1031.3秒。多阶段为所有训练阶段之和。
- 20次源验证：148.5秒。
- 单阶段40次best/last写入估计：0.00秒；0表示reference未单独测量，不能理解为没有I/O。
- 多阶段额外开销代理：0.00秒；由完整smoke减去校准优化时间估计，包含merge/资产写入等，非精确独立计时。
- 热缓存组件合计：约 **19.7分钟**；全新源缓存需另外约176.2秒纯编码。
- 冷缓存组件合计：约 **22.6分钟**，未包含下载、Python/CUDA启动、哈希检查、npz写盘、独立reload和最终target评估。
- 排期占位可先留 **22.6–45.2分钟/折/seed** 再加启动等固定开销；这是人为1–2倍缓冲，不是置信区间或性能承诺。

## 使用限制与磁盘安排

- GPU值是PyTorch allocator reserved，不是显卡总占用；不能据此声称1GB显卡足够。编码和下游分阶段执行，实际设备还要容纳CUDA上下文、桌面与其他程序。本机预算：reserved<12GiB、设备空闲≥2GiB。
- 单GPU串行；进程RAM软预算12GiB、主机可用余量6GiB；实际系统为32GB。cache按样本共享，不为模型/fold/seed重复存同一H。
- 项目软预算60GiB、磁盘空闲底线25GiB、Token cache 12GiB、active checkpoint 25GiB。正式队列会检查预计保留量，不能把每折encoder重复打包。
- 三步校准包含首次算子开销，短测方差可能很大；这里是工程预算估计。early stopping可能缩短实际运行，不应把未跑的20epoch标为已完成。
- 具体证据：reports/FORMAL_COMPONENT_PROBES.json、reports/refactor/REFERENCE_RESOURCE_PROBES.json、reports/ENCODER_RESOURCE_PROBE.json；原已验收run：`M3FEND\outputs\en3\upstream_seen_domain\seen\upstream_compat_v1\smoke\2021\20261108T174349051288`。
- 全量KMeans初始化与全部辅助sidecar读取未单独实测，需在上述时间外预留；本次B32校准使用192条真实源样本初始化，不代表全量初始化用时。
