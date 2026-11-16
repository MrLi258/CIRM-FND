# CIRM-FND 科研代码入口

## 方法历史与当前入口

- [方法版本规则与历史索引](variants/README.md) · [登记表](variants/registry.yaml) · [默认推荐记录](champion.yaml)。
- [协作规范](../docs/research_handoff/COLLABORATION.md)规定：一次 Issue 可完成实现、训练、分析和归档，旧方法及失败结果持续保存。

本次协作制度落地仅登记现有 `proposed_v1`，未移动 `model.py` / `loss.py`、改变训练入口或接入新 loader。`champion.yaml` 当前为元数据，表示沿用原入口，未进行最优模型评选。历史冻结和微调运行的实际代码身份以各自 manifest 与封存源码为准。

下面保留原有实现与早期 smoke 交付说明；其中“本次验收”“正式尚未运行”等文字属于当时记录。最新已保存进度与结果请从[研究档案](../docs/research_handoff/README.md)读取，不把旧文字当作实时状态。

实现：`proposed_v1`；协议：`weibo21_lodo_v1`。

- [新版交互图册与自动追踪说明](../docs/architecture/INTERACTIVE_GUIDE.md)：运行根目录 `START_MODEL_ATLAS.cmd`

- [真实代码框架图、逐模块维度与前向核验](docs/ARCHITECTURE.md)
- [逐公式说明](docs/FORMULAS.md)
- [全部实验参数与生效范围](docs/EXPERIMENT_PARAMETERS.md)
- [资源与时间预算](docs/RESOURCE_BUDGET.md)

`model.py` 是下游网络；`loss.py` 是目标函数入口；DEAR/MERMAID另有 `trainer.py` 保存完整阶段逻辑。共享encoder、数据、checkpoint和评估在根目录common。

从项目根目录运行（VS Code请打开 experiments 根目录，并选择 .venv/Scripts/python.exe）：

```powershell
.venv/Scripts/python.exe CIRM-FND/train.py --help
.venv/Scripts/python.exe CIRM-FND/train.py --config CIRM-FND/configs/smoke.yaml --device auto
.venv/Scripts/python.exe CIRM-FND/train.py --config CIRM-FND/configs/pilot.yaml --device auto
.venv/Scripts/python.exe CIRM-FND/evaluate.py --run-dir "<实际run目录>" --reload-check --allow-code-change
```

新run会打印RUN_DIR。evaluate命令默认仅source_val；旧checkpoint因重构代码hash变化需显式兼容性检查。

同版本续训：

```powershell
.venv/Scripts/python.exe CIRM-FND/train.py --config "<run目录>/resolved_config.yaml" --resume "<run目录>/last.pt" --device auto
```

续训要求代码/配置/数据/encoder身份一致；旧版本checkpoint不能直接跨源码hash续训。原始源码Git基线与代码快照保留，兼容性评估通过不等于放宽续训校验。

正文推理（不需要domain/label）：

```powershell
.venv/Scripts/python.exe scripts/predict.py --run-dir "<实际run目录>" --text "要判断的新闻正文" --allow-code-change
```

完整调用链、公共命令与旧源码恢复规则见 [研究代码指南](../docs/RESEARCH_CODE_GUIDE.md)。

<!-- RESEARCH_GUIDE_END -->

# CIRM-FND

Implementation: proposed_v1. Not a paper-result reproduction.

Train: `.venv/Scripts/python.exe CIRM-FND/train.py --config CIRM-FND/configs/smoke.yaml --device auto`

Evaluation: `.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir RUN_DIR --split source_val`

See reports/REPRODUCIBILITY_MATRIX.csv for actual verification status.

## 本次实际验收

实现：`proposed_v1`；协议：`weibo21_lodo_v1`；真实 smoke 和独立 reload：True。

Checkpoint：`CIRM-FND\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174306485302\best.pt`

日志：`reports\queues\smoke_core_weibo21\0007.log`

已执行命令：

```powershell
D:\course_files\mentor_group\graduate_paper\experiments\.venv\Scripts\python.exe D:\course_files\mentor_group\graduate_paper\experiments\CIRM-FND\train.py --config D:\course_files\mentor_group\graduate_paper\experiments\reports\queues\smoke_core_weibo21\0007_cirm_fnd_politics_2021.yaml --device auto
```

当前代码兼容性复查：

```powershell
.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir "D:\course_files\mentor_group\graduate_paper\experiments\CIRM-FND\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174306485302" --reload-check --allow-code-change
```

正式结果尚未运行；本次 smoke 不属于原论文结果复现。
