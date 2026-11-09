# DEAR

Implementation: DEAR-paper-reimplementation. Not a paper-result reproduction.

Train: `.venv/Scripts/python.exe DEAR/train.py --config DEAR/configs/smoke.yaml --device auto`

Evaluation: `.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir RUN_DIR --split source_val`

See reports/REPRODUCIBILITY_MATRIX.csv for actual verification status.

## 本次实际验收

实现：`DEAR-paper-reimplementation`；协议：`weibo21_lodo_v1`；真实 smoke 和独立 reload：True。

Checkpoint：`DEAR\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175634315022\best.pt`

日志：`reports\resume_checks\DEAR_resumed.log`

已执行命令：

```powershell
D:\course_files\mentor_group\graduate_paper\experiments\.venv\Scripts\python.exe DEAR/train.py --config DEAR/configs/smoke.yaml --device auto --resume D:\course_files\mentor_group\graduate_paper\experiments\DEAR\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175628716788\last.pt
```

当前代码兼容性复查：

```powershell
.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir "D:\course_files\mentor_group\graduate_paper\experiments\DEAR\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175634315022" --reload-check --allow-code-change
```

正式结果尚未运行；本次 smoke 不属于原论文结果复现。
