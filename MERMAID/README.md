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
