# DEAR 资源与耗时预算

基准：RTX 5060 Ti 16GB / torch 2.7.1+cu128，frozen encoder，FP32计算＋FP16 Token H缓存。当前Weibo21 politics源折、B32完整三步/阶段校准。这些数值不适用于finetune或AMP。

| 项目 | 数值／口径 |
|---|---|
| 数据/协议 | weibo21 / weibo21_lodo_v1 |
| 全量源train/val | 6334 / 1583 |
| 下游参数量 | 263,562；不含共享冻结encoder |
| 编码提取GPU峰值reserved | 0.574 GiB；B16，独立阶段 |
| 下游完整训练步骤峰值reserved | 0.051 GiB；正式B32，MERMAID单域阶段B16 |
| 已测进程RAM | 2.00 GiB；不含整个Windows/其他程序 |
| 此源折Token缓存理论量 | 1.46 GiB，含int64 mask近似，不含文件头 |
| 已验收run全部.pt实际量 | 2.60 MiB；best/last及必要阶段资产 |
| 已验收smoke训练循环 | 0.35秒，当前进程新增3步；不含初次下载/缓存/独立reload |

## 一折一seed、最多20 epoch的推算

- 优化更新：147.8秒。多阶段为所有训练阶段之和。
- 20次源验证：12.9秒。
- 单阶段40次best/last写入估计：0.08秒；0表示reference未单独测量，不能理解为没有I/O。
- 多阶段额外开销代理：0.00秒；由完整smoke减去校准优化时间估计，包含merge/资产写入等，非精确独立计时。
- 热缓存组件合计：约 **2.7分钟**；全新源缓存需另外约59.1秒纯编码。
- 冷缓存组件合计：约 **3.7分钟**，未包含下载、Python/CUDA启动、哈希检查、npz写盘、独立reload和最终target评估。
- 排期占位可先留 **3.7–7.3分钟/折/seed** 再加启动等固定开销；这是人为1–2倍缓冲，不是置信区间或性能承诺。

## 使用限制与磁盘安排

- GPU值是PyTorch allocator reserved，不是显卡总占用；不能据此声称1GB显卡足够。编码和下游分阶段执行，实际设备还要容纳CUDA上下文、桌面与其他程序。本机预算：reserved<12GiB、设备空闲≥2GiB。
- 单GPU串行；进程RAM软预算12GiB、主机可用余量6GiB；实际系统为32GB。cache按样本共享，不为模型/fold/seed重复存同一H。
- 项目软预算60GiB、磁盘空闲底线25GiB、Token cache 12GiB、active checkpoint 25GiB。正式队列会检查预计保留量，不能把每折encoder重复打包。
- 三步校准包含首次算子开销，短测方差可能很大；这里是工程预算估计。early stopping可能缩短实际运行，不应把未跑的20epoch标为已完成。
- 具体证据：reports/FORMAL_COMPONENT_PROBES.json、reports/refactor/REFERENCE_RESOURCE_PROBES.json、reports/ENCODER_RESOURCE_PROBE.json；原已验收run：`DEAR\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175634315022`。
- 多阶段开销代理可能与单列验证/I/O有重叠，作为保守余量使用，不声称各项已经完全解耦计时。

## 各阶段实测与正式步数

| 阶段组 | 阶段数 | batch | 秒/step范围 | 峰值reserved GiB | 20epoch总更新步数 |
|---|---:|---|---:|---:|---:|
| representation_cp | 1 | [32] | 0.0229–0.0229 | 0.051 | 3960 |
| refinement | 1 | [32] | 0.0145–0.0145 | 0.049 | 3960 |

merge无AdamW步骤，属于额外合并/I/O；阶段数和时间仅对应当前中文8源域配置。
