# EANN-Text

Implementation: source_only_text_adaptation. Not a paper-result reproduction.

Train: `.venv/Scripts/python.exe EANN-Text/train.py --config EANN-Text/configs/smoke.yaml --device auto`

Evaluation: `.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir RUN_DIR --split source_val`

See reports/REPRODUCIBILITY_MATRIX.csv for actual verification status.

## 本次实际验收

实现：`source_only_text_adaptation`；协议：`weibo21_lodo_v1`；真实 smoke 和独立 reload：True。

Checkpoint：`EANN-Text\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174228116632\best.pt`

日志：`reports\queues\smoke_core_weibo21\0004.log`

已执行命令：

```powershell
D:\course_files\mentor_group\graduate_paper\experiments\.venv\Scripts\python.exe D:\course_files\mentor_group\graduate_paper\experiments\EANN-Text\train.py --config D:\course_files\mentor_group\graduate_paper\experiments\reports\queues\smoke_core_weibo21\0004_eann_text_politics_2021.yaml --device auto
```

当前代码兼容性复查：

```powershell
.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir "D:\course_files\mentor_group\graduate_paper\experiments\EANN-Text\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174228116632" --reload-check --allow-code-change
```

正式结果尚未运行；本次 smoke 不属于原论文结果复现。
