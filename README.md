# 科研代码与实验文档入口

## 当前协作入口（v0.3）

- [正式协作规范](docs/research_handoff/COLLABORATION.md)：一个 Issue 承载一次完整、有限预算的研究尝试，已授权阶段自主衔接；训练启动后按用户约定交还。
- [实验执行约定](docs/research_handoff/EXECUTION_POLICY.md) · [新会话提示词](docs/research_handoff/SESSION_PROMPTS.md)：吞吐优先、独立终端、启动验收后停止助手轮询，用户再次唤起后收尾。
- [任务契约模板](docs/research_handoff/TASK_TEMPLATE.md) · [结果与评审模板](docs/research_handoff/RESULT_TEMPLATE.md)：记录允许动作、预算、执行版本与真实证据。
- [方法版本与架构历史](CIRM-FND/variants/README.md) · [默认推荐项记录](CIRM-FND/champion.yaml)：保留所有尝试，归档与晋升分开。当前只登记原 `proposed_v1`，未接入新的运行时选择器，也未宣称最优。

当前事实、运行授权与协议以研究档案和具体 Issue 为准；本页后面的既有命令和 smoke 说明是历史交付记录，不是新任务的自动执行清单。日常交付遵循 [任务分支与 PR 流程](GIT_BACKUP.md)。

- [CIRM-FND 研究档案与 GitHub 协作](docs/research_handoff/README.md)：固定背景、当前状态、待解决问题；后续与网页版 ChatGPT 通过本仓库交接。
- [2026-11-17 已完成微调全文实验记录](reports/finetune_fulltext_20261113/completed_records_20261117/README.md)：实际配置、逐项指标和可核对的元数据快照。

当前已补充逐模型公式、详细参数、生效范围及本机资源耗时预算：

- [完整代码调用链与命令入口](docs/RESEARCH_CODE_GUIDE.md)
- [CIRM交互图册与自动源码追踪（启动及维护说明）](docs/architecture/INTERACTIVE_GUIDE.md)；双击根目录 `START_MODEL_ATLAS.cmd`
- [12模型真实代码框架图册（缩放浏览／SVG／PNG）](docs/architecture/index.html)
- [19页矢量框架图PDF](output/pdf/model_architecture_atlas.pdf)
- [12模型公式／参数／资源索引](docs/EXPERIMENT_PARAMETERS.md)
- [逐模型资源和时间汇总](reports/MODEL_RESOURCE_ESTIMATES.md)
- [本次重构核对记录](reports/refactor/REFACTOR_REPORT.md)

下面保留既有实验交付说明。

# CIRM-FND experiment workspace

Original files are preserved. Start continuation from STATUS.md and reports/REPRODUCIBILITY_MATRIX.csv; do not infer a pass from directory existence.

Use project Python: `.venv/Scripts/python.exe`. The local hardware profile is `configs/hardware/local_rtx5060ti_16gb.yaml`. Install torch from the official Windows CUDA 12.8 wheel; actual tested versions are locked after verification. Do not install legacy author requirements globally.

Data: fixed-author Weibo21 and M3FEND En-3. Processed JSONL views, auxiliary sidecars, data hashes and all immutable LODO manifests are under `data/`. DG training opens only the source-specific files; politics is the sealed smoke/pilot outer target. Reference tracks use author splits, with their original overlap audited separately.

```powershell
.venv/Scripts/python.exe scripts/doctor.py --verify-cuda
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe scripts/audit_protocol.py --all
.venv/Scripts/python.exe scripts/calibrate_resources.py --suite smoke_core_weibo21
.venv/Scripts/python.exe scripts/run_suite.py --suite smoke_core_weibo21 --device auto --resume
.venv/Scripts/python.exe scripts/run_suite.py --suite smoke_reference --device auto --resume
.venv/Scripts/python.exe scripts/run_suite.py --suite smoke_recent_weibo21 --device auto --resume
.venv/Scripts/python.exe scripts/run_suite.py --suite smoke_cirm_ablations --device auto --resume
.venv/Scripts/python.exe scripts/run_suite.py --suite pilot_weibo21 --device auto --resume
.venv/Scripts/python.exe scripts/build_acceptance_report.py
```

Single model: `.venv/Scripts/python.exe CIRM-FND/train.py --config CIRM-FND/configs/smoke.yaml --device auto`. Resume uses `--resume <last.pt>` and rejects mismatched data/config/model identity. Independent evaluation: `.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir <actual run directory> --split source_val`. Every acceptance reload also reloads the real pretrained encoder and compares online vs FP16 cached logits. Text-only inference is `common.modules.TextModel(head, encoder_path).predict_texts(texts)`; known-domain reference heads require separate domain/auxiliary inputs.

Full queues (not executed by default):

```powershell
.venv/Scripts/python.exe scripts/run_suite.py --suite full_weibo21_dg --dry-run
.venv/Scripts/python.exe scripts/run_suite.py --suite full_en3_dg --dry-run
.venv/Scripts/python.exe scripts/run_suite.py --suite full_cirm_ablations --dry-run
```

After review, `--execute` starts a formal queue, serially calibrates every exact configuration, selects on source validation and then independently evaluates target once. `--resume` skips successful jobs. Queue execution checks free disk and stops at the floor; retain best/last without deleting previous user assets. Full campaign projected checkpoint storage must be checked before execution. Different profiles, reference inputs, smoke and formal runs are reported separately. Small source validation metrics are engineering evidence only.

The complete ablation queue estimates 36.73 GiB retained checkpoints, exceeding the 25 GiB active budget. Three checked 99-run shards are available via --shard-count 3 --shard-index 0 (also 1/2). Archive completed artifacts between shards using an explicit retention policy; this task does not delete checkpoints.

Verified phase continuation: `scripts/verify_phase_resume.py` ran DEAR and MERMAID uninterrupted, stopped a separate real run after its first phase, and resumed that run in another process. Batches, losses and final parameters matched exactly. Use `last.pt` at a completed phase boundary; a mid-phase best checkpoint is for evaluation. Single-stage continuation restores optimizer, batch queues, all RNG streams and schedule/selection counters; incompatible code/config/data is rejected.

Historical successful checkpoints retain their original code identity. Current-code compatibility verification is explicit: `.venv/Scripts/python.exe scripts/recheck_saved_runs.py`; a single checkpoint uses `scripts/evaluate_run.py --run-dir "<run directory>" --reload-check --allow-code-change`. This compares the original saved source predictions and reloads the exact real encoder. It does not permit cross-version training continuation. Exact source snapshots are in `reports/code/`.

Formal target aggregation: `.venv/Scripts/python.exe scripts/collect_results.py`. It currently reports zero formal target evaluations, as intended. A synthetic engineering test verifies source-selection gating and equal-domain averaging within seed before statistics across seeds; it does not read real target scores.
