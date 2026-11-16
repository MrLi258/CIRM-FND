# CIRM 与基线并行运行评估

采样时间：2026-11-09 11:19:37 +08:00。此报告仅评估，未启动第二个训练进程，未改动模型源码、冻结配置或现有队列。

## 结论

显存和系统内存预计足以再容纳一个 `matched_frozen_v1` ERM 基线。推荐 ERM 作为首次并行候选，但当前执行器按单训练进程设计，需要先隔离共享写入，再进行源数据双任务吞吐测试，才能判断是否值得持续并行。尚未实测双训练吞吐或并发峰值；不能承诺加速倍数，也不能将本结论用于端到端 RoBERTa 微调。

## 本机观测

连续 10 次采样，每次 CPU 统计间隔 1 秒，另含 nvidia-smi 调用时间。此窗口处于 CIRM 英文训练阶段，不能代表完整队列的所有阶段。

| 项目 | 观测 |
|---|---|
| GPU | RTX 5060 Ti，nvidia-smi 可见总量 16311 MiB |
| 整卡显存 | 2846–2856 MiB，均值 2851.8 MiB，约 2.79 GiB |
| GPU 计算利用率 | 49%–66%，均值 57.8% |
| 整机 CPU 利用率 | 59%–72.5%，均值 63.01%；6 物理核 / 12 逻辑处理器 |
| 可用系统内存 | 16.50–16.62 GiB；物理总量 31.11 GiB |
| 磁盘可用空间 | 启动采样时约 74.56 GiB |
| CIRM 进度 | 33/306 完成，0 失败；当前 033_en3_cirm_fnd_politifact_2021 |
| 当前 CUDA 训练进程 | venv 启动器 PID 40160，实际 Python PID 40264；后者出现在 nvidia-smi 进程表 |

最近完成的英文运行 `032_en3_cirm_fnd_gossipcop_2023`：训练循环 212.17 秒，2475 次 optimizer 更新，PyTorch 峰值 reserved 0.4824 GiB，进程 RAM 1.969 GiB。整卡占用包含桌面、CUDA 上下文等，不能只把各模型的 allocator 数值相加当作整卡预测。

## ERM 的已有证据

见 [ERM 资源预算](../../ERM/docs/RESOURCE_BUDGET.md) 及 [正式配置](../../ERM/configs/formal.yaml)。在真实源数据 B32、L128、FP32 下游计算、FP16 冻结 Token 缓存的完整三步校准中，ERM 峰值 reserved 约 0.057 GiB，已测进程 RAM 约 1.59 GiB；编码提取阶段独立测得约 0.574 GiB reserved。校准不是并发实测，还需为额外 CUDA 上下文及启动阶段保留余量。

ERM 为冻结预训练编码器特征上的均值池化与线性分类器，下游 769 个参数；保留相同编码器、源划分、B32 和选模规则，可以作为纯正文基线。当前 306 次队列已含 27 次 PlainMoE 对照，另启相同 PlainMoE 会重复计算。

ERM 原单任务源折估算为最多 20 epoch 热缓存约 4.3 分钟组件耗时，未含全部启动、哈希、恢复及最终评估开销；不能将其直接当作与 CIRM 并行后的时间。当前 CIRM 整体保留产物预算已接近项目 60 GiB 软上限，新增输出仍需计入总预算，不能只看磁盘剩余空间。

## 当前并发限制及后续验证条件

- [硬件配置](../../configs/hardware/local_rtx5060ti_16gb.yaml) 为 `max_concurrent_trainers: 1`。这是当前执行策略；改用双训练需另记资源执行配置，不改变已冻结的模型超参数。
- [common/training.py](../../common/training.py) 的 `seed_all` 为每个进程设置 6 个 PyTorch CPU 线程。两个进程会争用同一组物理核；当前 CPU 均值已约 63%，小文件缓存读取和归档也会影响吞吐。
- `calibrate` 读取、合并并重写整个 `reports/RESOURCE_CALIBRATION.json`，没有锁；并发写入可能丢记录或读到未写完的 JSON。
- [common/data.py](../../common/data.py) 缺失缓存使用固定同名 `.tmp` 再替换，且缓存索引 `complete.json` 也会写入。即使 Token 文件已存在，也不能把整个缓存流程视为纯只读。
- 长跑前应让第二任务使用独立日志、校准报告和缓存索引；对已验证的共享 Token 资产只读复用或串行完成缺失提取。保持当前 CIRM 源码及队列 hash 不变。
- 先在真实源训练/源验证数据上比较单任务与双任务固定工作量耗时、GPU/RAM 峰值和 CIRM 受影响程度；记录进程 CPU 配置。目标域不用于并发调试或选择参数。
- 满足显存空闲至少 2 GiB、系统可用内存至少 6 GiB、磁盘空闲至少 25 GiB 及项目预算后，再依据总吞吐决定是否持续并行；仅凭低显存不能得出更快的结论。

本次只读核查使用 `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader,nounits`、`nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader`、psutil CPU/内存/进程采样，以及读取当前队列、模型预算、配置和共享训练/缓存代码。
