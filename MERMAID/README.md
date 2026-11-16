# MERMAID 科研代码入口

实现：`MERMAID-encoder-controlled`；协议：`weibo21_lodo_v1`。

- [真实代码框架图、逐模块维度与前向核验](docs/ARCHITECTURE.md)
- [逐公式说明](docs/FORMULAS.md)
- [全部实验参数与生效范围](docs/EXPERIMENT_PARAMETERS.md)
- [资源与时间预算](docs/RESOURCE_BUDGET.md)

`model.py` 是下游网络；`loss.py` 是目标函数入口；DEAR/MERMAID另有 `trainer.py` 保存完整阶段逻辑。共享encoder、数据、checkpoint和评估在根目录common。

从项目根目录运行（VS Code请打开 experiments 根目录，并选择 .venv/Scripts/python.exe）：

```powershell
.venv/Scripts/python.exe MERMAID/train.py --help
.venv/Scripts/python.exe MERMAID/train.py --config MERMAID/configs/smoke.yaml --device auto
.venv/Scripts/python.exe MERMAID/train.py --config MERMAID/configs/pilot.yaml --device auto
.venv/Scripts/python.exe MERMAID/evaluate.py --run-dir "<实际run目录>" --reload-check --allow-code-change
```

新run会打印RUN_DIR。evaluate命令默认仅source_val；旧checkpoint因重构代码hash变化需显式兼容性检查。

同版本续训：

```powershell
.venv/Scripts/python.exe MERMAID/train.py --config "<run目录>/resolved_config.yaml" --resume "<run目录>/last.pt" --device auto
```

续训要求代码/配置/数据/encoder身份一致；旧版本checkpoint不能直接跨源码hash续训。原始源码Git基线与代码快照保留，兼容性评估通过不等于放宽续训校验。

正文推理（不需要domain/label）：

```powershell
.venv/Scripts/python.exe scripts/predict.py --run-dir "<实际run目录>" --text "要判断的新闻正文" --allow-code-change
```

阶段边界验证可传 --stop-after-phases 1；继续使用last.pt。中途best.pt可能未完成阶段，会拒绝用作续训边界。pilot YAML仍由stage_steps=3控制每阶段步数，不是steps=100。

完整调用链、公共命令与旧源码恢复规则见 [研究代码指南](../docs/RESEARCH_CODE_GUIDE.md)。

<!-- RESEARCH_GUIDE_END -->

# MERMAID

Implementation: MERMAID-encoder-controlled. Not a paper-result reproduction.

Train: `.venv/Scripts/python.exe MERMAID/train.py --config MERMAID/configs/smoke.yaml --device auto`

Evaluation: `.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir RUN_DIR --split source_val`

See reports/REPRODUCIBILITY_MATRIX.csv for actual verification status.

## 本次实际验收

实现：`MERMAID-encoder-controlled`；协议：`weibo21_lodo_v1`；真实 smoke 和独立 reload：True。

Checkpoint：`MERMAID\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175709836311\best.pt`

日志：`reports\resume_checks\MERMAID_resumed.log`

已执行命令：

```powershell
D:\course_files\mentor_group\graduate_paper\experiments\.venv\Scripts\python.exe MERMAID/train.py --config MERMAID/configs/smoke.yaml --device auto --resume D:\course_files\mentor_group\graduate_paper\experiments\MERMAID\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175704294424\last.pt
```

当前代码兼容性复查：

```powershell
.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir "D:\course_files\mentor_group\graduate_paper\experiments\MERMAID\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175709836311" --reload-check --allow-code-change
```

正式结果尚未运行；本次 smoke 不属于原论文结果复现。
