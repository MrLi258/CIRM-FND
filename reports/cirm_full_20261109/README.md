# CIRM-FND 本地完整实验

本任务由用户明确选择“完整模型＋全部消融与对照”，实际队列为306次唯一训练：中文完整27次、英文完整9次、中文新增消融/PlainMoE270次。中文完整27次复用为消融full行。所有配置已在首次目标评价前固定。

## 本机窗口

根目录双击 `START_CIRM_FULL.cmd`，或运行 `scripts/start_cirm_full.ps1`。当前任务已经由可见PowerShell启动；不需要再双击第二次。重复启动会拒绝并行运行同一campaign。

终端 `START [i/306]` 显示当前数据、变体、目标域、seed；每轮 `cirm_fnd formal <step> <loss> <source_F1>` 显示累计优化步数、该步总损失及源域等权验证Macro-F1。最大20epoch，每epoch为ceil(source_train_n/32)步，按源验证patience=5早停。`RUN_DIR` 是训练保存目录，`COMPLETED` 表示独立reload、目标评估、归档都成功。

Python队列是本机PowerShell的子进程，与聊天会话独立。对话结束或聊天额度不足不会终止它。程序仅在自身运行期间阻止自动系统休眠，退出后恢复；关闭命令窗口、关机、重启、手动休眠和GPU驱动中断仍可能停止运行。

## 查看产物

- `console.log`：与本地窗口相同的完整输出。
- `progress.json`：队列边界的状态快照；训练中的实时epoch见窗口及该run的train_log.jsonl。
- `RUN_STATUS.csv`：306项状态。每run有独立失败记录，不把只训练成功、未评价/归档的项计为完成。
- `EXPERIMENT_REPORT.md`：每项结束自动更新的阶段报告，全部完成后变为完整报告；不需要对话在线才能生成。
- `ALL_RUNS.csv`、`dg_main_weibo21.csv`、`dg_main_en3.csv`、`cirm_ablations.csv`：真实完成后的正式指标。
- `aggregate.json`：先seed内领域等权，再对三个seed均值计算均值和样本标准差。
- `paired_ablation_deltas.json`：相同目标域和seed的full−variant成对差值。
- `PREFLIGHT.json`、`environment.json`、`campaign_tests.log`：环境/代码身份/协议/测试证据。
- `campaign.json`、`campaign.sha256`、`configs/`：冻结协议、306份实际参数和数据身份。
- `commands.jsonl`、`logs/`：实际执行命令、退出码、耗时和逐项日志。

## 续跑和恢复

关闭或中断后，从根目录执行：

```powershell
.venv/Scripts/python.exe -u scripts/run_cirm_campaign.py --execute
```

已完整完成的项跳过；失败/中断项重试；有可用epoch checkpoint时按原代码/config/encoder/data身份恢复optimizer及RNG。源训练已结束而reload失败时只重做reload，不延长训练预算。目标评价失败重试最终评价，不改参选模。若代码或冻结配置被修改，队列会拒绝继续，避免混用实验身份。

每个新完成run的best.pt、last.pt和train_log.jsonl无损放入同run目录的 `checkpoints_and_training_log.zip`，逐文件SHA256与ZIP CRC验证成功才移除这三个新run原件。`archive.json`记录hash及恢复命令。原有历史run、数据、权重和安装缓存保留。

```powershell
.venv/Scripts/python.exe scripts/run_cirm_campaign.py --restore-run "<ALL_RUNS.csv中的run_dir>"
.venv/Scripts/python.exe scripts/run_cirm_campaign.py --report-only
```

恢复后的best.pt可交给既有 `CIRM-FND/evaluate.py` 或 `scripts/predict.py`；不应因为看到了目标分数再调整本campaign超参数。报告中的checkpoint路径用 `archive.zip::best.pt` 明确表示归档成员。

如需当前run完整结束后暂停，在本目录创建空文件 `PAUSE_AFTER_CURRENT`；再次运行前移除这个文件。直接Ctrl+C可能停在未保存epoch中，最近一个epoch之后的更新会在续跑时重做。

## 预算和边界

单GPU串行，B32/FP32计算/FP16 Token缓存、提取B16，使用冻结真实预训练encoder。遵守60GiB项目软上限、25GiB磁盘空闲底线、25GiB活跃.pt与12GiB Token缓存预算。程序不删除历史产物腾空间；到达预算会留下明确阻塞与已完成结果，不能伪造剩余任务成功。

本次不运行其他九个DG基线，不等于全基线比较或原论文结果复现；不启动finetune或目标域驱动调参。报告会区分完整和未完成的域/seed集合。正式结论只应以完整的三种子、全领域结果及成对消融为依据。
