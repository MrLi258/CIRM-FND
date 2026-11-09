# MDFEND

Implementation: author_core_compat_v1. Not a paper-result reproduction.

Train: `.venv/Scripts/python.exe MDFEND/train.py --config MDFEND/configs/smoke.yaml --device auto`

Evaluation: `.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir RUN_DIR --split source_val`

See reports/REPRODUCIBILITY_MATRIX.csv for actual verification status.

## 本次实际验收

实现：`author_core_compat_v1`；协议：`upstream_seen_domain`；真实 smoke 和独立 reload：True。

Checkpoint：`MDFEND\outputs\weibo21\upstream_seen_domain\seen\upstream_compat_v1\smoke\2021\20261108T174326826666\best.pt`

日志：`reports\queues\smoke_reference\0000.log`

已执行命令：

```powershell
D:\course_files\mentor_group\graduate_paper\experiments\.venv\Scripts\python.exe D:\course_files\mentor_group\graduate_paper\experiments\MDFEND\train.py --config D:\course_files\mentor_group\graduate_paper\experiments\reports\queues\smoke_reference\0000_mdfend_seen_2021.yaml --device auto
```

当前代码兼容性复查：

```powershell
.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir "D:\course_files\mentor_group\graduate_paper\experiments\MDFEND\outputs\weibo21\upstream_seen_domain\seen\upstream_compat_v1\smoke\2021\20261108T174326826666" --reload-check --allow-code-change
```

正式结果尚未运行；本次 smoke 不属于原论文结果复现。
