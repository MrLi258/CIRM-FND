# 本机并发与运行说明

本轮范围：9 个可比纯正文领域泛化基线。新增 297 项；复用已有中文 PlainMoE 27 项。CIRM 的 36 项完整模型结果用于比较。

硬件：RTX 5060 Ti 16 GB，6 物理核 / 12 逻辑线程，31.11 GiB 物理内存。启动前约 15.2 GiB 可用内存、42.5 GiB D 盘空闲。

## 并发短测

只使用 politics 折源训练数据，ERM 与 TextCNN 各 120 次更新（另有各 5 次热身），B32、FP32、原有 6 个 CPU 线程。未读取目标成绩用于并发选择。

| 同时任务数 | 两项总墙钟秒 | 最低可用内存 GiB | 最高整卡显存 MiB | 最高 CPU % |
|---|---:|---:|---:|---:|
| 1 | 33.47 | 13.75 | 2348 | 65.9 |
| 2 | 15.72 | 13.38 | 2386 | 74.1 |

结论：本轮采用最多 2 个并发任务。短测含解释器启动、缓存/磁盘冷热等干扰，只有一次串行和一次并行对照，不能视为稳定 2 倍加速证据。没有验证 3 个以上并发，也不声称 2 个是硬件上限。多阶段基线负载可能更高。

## 执行与恢复

独立 Windows Terminal 窗口标题：Baseline Training - 297 runs - 2 workers - Offline。启动使用 CREATE_NEW_CONSOLE 与 CREATE_BREAKAWAY_FROM_JOB，训练不依赖 Codex 进程存活。
启动器 START_BASELINES_FULL.cmd；每个子命令设置 HF_HUB_OFFLINE、TRANSFORMERS_OFFLINE、HF_DATASETS_OFFLINE，现有 encoder 从本地读取。
训练过程中进程级阻止系统自动睡眠，不改持久电源设置。断电、手动睡眠、重启或关闭训练窗口仍会中断。
重启启动器后跳过完成项；普通模型恢复已保存 checkpoint，多阶段模型恢复已完成阶段边界；未保存部分重做。不要同时启动第二套训练队列。
progress.json / RUN_STATUS.csv / ALL_RUNS.csv / EXPERIMENT_REPORT.md 定期更新；console.log 为全局日志，logs/ 为逐项日志。
暂停：在本报告目录创建 PAUSE_AFTER_CURRENT 文件，当前已开始作业完成后停止派发；移除此文件并重开启动器续跑。

## 保留与身份

此前项目 60 GiB 软限已接近用满，本轮单独记录 78 GiB 项目软限；每次派发检查至少 27 GiB 磁盘空闲（25 GiB 底线 + 2 GiB 下一项余量）、8 GiB 可用内存、23 GiB 以下活跃 checkpoint、12 GiB 以下 Token cache。达限时等待当前任务释放资源或记 blocked。
历史文件保留。仅本轮完成的新作业 best.pt/last.pt/train_log.jsonl 在 ZIP LZMA 逐成员 SHA256 和 CRC 校验后删除对应未压缩副本；checkpoint 可按各 run archive.json 恢复。多阶段额外资产保留。
源码变化仅为 common/data.py 的缓存过程与 common/training.py 的校准过程加跨进程文件锁，新增 common/runtime_locks.py；没有改模型、目标函数、数据划分、批量大小、优化器、精度和种子。两份原公共文件保存在 source_before/。新代码 hash 已封存，历史 CIRM 仍保留原 hash，旧训练身份不能直接跨版本 resume。
配置与队列在新增目标评价之前封存，目标只在源选模和独立重载通过后评价，调参预算为 0。
验证：14 项测试通过，覆盖机制、队列范围、聚合、无损归档/恢复、资源下限与多进程互斥。第一次测试的系统临时目录不可写，改为项目内独立临时目录后全部通过。
