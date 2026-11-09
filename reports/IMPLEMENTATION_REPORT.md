# 实际实施与验收报告

日期：2026-11-09。12 个模型各自实现，真实 smoke 验收 12/12。所有成功项均包含真实权重加载、真实源数据参数更新、源验证、best/last 保存、新进程严格恢复和在线／缓存输出检查。正式训练 0 次，目标域评分 0 次，paper_result_reproduced=false。

硬件：NVIDIA GeForce RTX 5060 Ti，compute capability [12, 0]，torch 2.7.1+cu128，CUDA 12.8，驱动 610.88。FP32/BF16/FP16 算子和两次 AdamW 更新均有实测证据；实际 frozen 训练使用 FP32 计算、FP16 Token H 存储。smoke B=16；三个源域 pilot B=32；编码提取 B=16。没有使用梯度累积。详见 HARDWARE_CHECK、RESOURCE_CALIBRATION、ENCODER_RESOURCE_PROBE 和各阶段 calibration JSON。

测试：18 passed in 6.02s。测试日志：reports/pytest_final.log；数据隔离审计：PROTOCOL_CHECK.json；实际 batch/验证 ID、RNG、专属状态审计：RUN_AUDIT.json。DEAR/MERMAID 连续与独立进程阶段续跑对照：PHASE_RESUME_CHECK.json，逐步 batch、loss、最终参数最大差均为 0。

## 逐模型状态与运行证据

| 模型 | 输入/协议 | smoke 更新步数 | 实际日志 | best checkpoint |
|---|---|---:|---|---|
| erm | article_text_only; weibo21_lodo_v1 | 20 | [reports\queues\smoke_core_weibo21\0000.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/queues/smoke_core_weibo21/0000.log) | [ERM\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174135293701\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/ERM/outputs/weibo21/weibo21_lodo_v1/politics/matched_frozen_v1/smoke/2021/20261108T174135293701/best.pt) |
| textcnn | article_text_only; weibo21_lodo_v1 | 20 | [reports\queues\smoke_core_weibo21\0001.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/queues/smoke_core_weibo21/0001.log) | [TextCNN\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174148991448\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/TextCNN/outputs/weibo21/weibo21_lodo_v1/politics/matched_frozen_v1/smoke/2021/20261108T174148991448/best.pt) |
| bigru | article_text_only; weibo21_lodo_v1 | 20 | [reports\queues\smoke_core_weibo21\0002.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/queues/smoke_core_weibo21/0002.log) | [BiGRU\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174201708113\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/BiGRU/outputs/weibo21/weibo21_lodo_v1/politics/matched_frozen_v1/smoke/2021/20261108T174201708113/best.pt) |
| plain_moe | article_text_only; weibo21_lodo_v1 | 20 | [reports\queues\smoke_core_weibo21\0003.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/queues/smoke_core_weibo21/0003.log) | [PlainMoE\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174214671439\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/PlainMoE/outputs/weibo21/weibo21_lodo_v1/politics/matched_frozen_v1/smoke/2021/20261108T174214671439/best.pt) |
| eann_text | article_text_only; weibo21_lodo_v1 | 20 | [reports\queues\smoke_core_weibo21\0004.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/queues/smoke_core_weibo21/0004.log) | [EANN-Text\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174228116632\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/EANN-Text/outputs/weibo21/weibo21_lodo_v1/politics/matched_frozen_v1/smoke/2021/20261108T174228116632/best.pt) |
| vrex | article_text_only; weibo21_lodo_v1 | 20 | [reports\queues\smoke_core_weibo21\0005.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/queues/smoke_core_weibo21/0005.log) | [VREx\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174241170743\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/VREx/outputs/weibo21/weibo21_lodo_v1/politics/matched_frozen_v1/smoke/2021/20261108T174241170743/best.pt) |
| groupdro | article_text_only; weibo21_lodo_v1 | 20 | [reports\queues\smoke_core_weibo21\0006.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/queues/smoke_core_weibo21/0006.log) | [GroupDRO\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174253984251\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/GroupDRO/outputs/weibo21/weibo21_lodo_v1/politics/matched_frozen_v1/smoke/2021/20261108T174253984251/best.pt) |
| cirm_fnd | article_text_only; weibo21_lodo_v1 | 20 | [reports\queues\smoke_core_weibo21\0007.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/queues/smoke_core_weibo21/0007.log) | [CIRM-FND\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174306485302\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/CIRM-FND/outputs/weibo21/weibo21_lodo_v1/politics/matched_frozen_v1/smoke/2021/20261108T174306485302/best.pt) |
| mdfend | text_and_known_domain; upstream_seen_domain | 20 | [reports\queues\smoke_reference\0000.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/queues/smoke_reference/0000.log) | [MDFEND\outputs\weibo21\upstream_seen_domain\seen\upstream_compat_v1\smoke\2021\20261108T174326826666\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/MDFEND/outputs/weibo21/upstream_seen_domain/seen/upstream_compat_v1/smoke/2021/20261108T174326826666/best.pt) |
| m3fend | text_and_auxiliary_features; upstream_seen_domain | 20 | [reports\queues\smoke_reference\0001.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/queues/smoke_reference/0001.log) | [M3FEND\outputs\en3\upstream_seen_domain\seen\upstream_compat_v1\smoke\2021\20261108T174349051288\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/M3FEND/outputs/en3/upstream_seen_domain/seen/upstream_compat_v1/smoke/2021/20261108T174349051288/best.pt) |
| dear | article_text_only; weibo21_lodo_v1 | 6 | [reports\resume_checks\DEAR_resumed.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/resume_checks/DEAR_resumed.log) | [DEAR\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175634315022\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/DEAR/outputs/weibo21/weibo21_lodo_v1/politics/matched_frozen_v1/smoke/2021/20261108T175634315022/best.pt) |
| mermaid | article_text_only; weibo21_lodo_v1 | 198 | [reports\resume_checks\MERMAID_resumed.log](D:/course_files/mentor_group/graduate_paper/experiments/reports/resume_checks/MERMAID_resumed.log) | [MERMAID\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175709836311\best.pt](D:/course_files/mentor_group/graduate_paper/experiments/MERMAID/outputs/weibo21/weibo21_lodo_v1/politics/matched_frozen_v1/smoke/2021/20261108T175709836311/best.pt) |

每行目录还包含 resolved_config.yaml、run_manifest.json、train_log.jsonl、metrics.json、predictions_source_val.jsonl、last.pt、parameter_updates.json、reload_process.log、reload_compatibility_process.log、reload_check.json、cache_online_check.json。具体命令的原样记录见 RUN_INDEX.json；全历史命令及失败码见 EXECUTED_COMMANDS.jsonl。

## 阶段结果与适配边界

- P0：计划与 9 页 Method PDF 完整读取；原文件 SHA-256 未改；磁盘项目及祖先无 AGENTS.md，遵循会话提供的约定。公式逐项对齐见 CIRM-FND/docs/METHOD_ALIGNMENT.md；作者版本与许可缺项见 SOURCE_AUDIT.md。
- P1：Weibo21 reference 9128 / DG 8713；En-3 reference 30347 / DG 26341。9 中文 DG＋3 英文 DG＋2 原 split reference，共 14 份 manifest。中文 HFL 与英文 RoBERTa 真实权重均验证 hash 并加载。英文未使用的 pooler 缺权重警告不影响已加载的 token 主干。
- P2/P3：8 个核心纯正文模型各 20 次优化；CIRM 保留完整五专家、mask、两路预测／路由一致性及域损失。边界机制测试与实际损失诊断均通过。
- P4：MDFEND 单列已知域参考；M3FEND 单列额外输入参考，真实 190 维 emotion＋32 维 style、memory 及 LNN 权重更新／恢复通过。原作者 split 有 205/653 个审计 overlap；保留而不冒称无泄漏 DG。
- P5：DEAR-paper-reimplementation 的 representation/cross-perturbation 和 refinement 各 3 步；另保留 Gaussian 扰动对照配置，未把它声称为已运行。MERMAID-encoder-controlled：8 base、56 adapt、TIES 合并、gate_domain、gate_joint，66 个训练阶段×3 步＝198 步。新建 pooler/projection 都参与训练和保存。适配差异见 IMPLEMENTATION_DIFFERENCES.md 和两个模型的 docs。
- P6：四项 CIRM 渐进消融各 20 步；ERM/PlainMoE/CIRM pilot 各 100 步，仅 source_val 选模。CIRM 前 10 步分类预热、随后 20 步线性加入全部辅助项。其余开关通过机制测试。
- P7：逐模型矩阵、分轨结果表、完整命令、checkpoint、机制／恢复证据与续跑入口已保存。formal CSV 保留表头、无虚构结果。

## 源域 pilot（工程运行，不能作目标域性能结论）

| 模型 | source-val Macro-F1 | 源域等权 Macro-F1 | BCE |
|---|---:|---:|---:|
| erm | 0.7145 | 0.6917 | 0.6252 |
| plain_moe | 0.8481 | 0.8208 | 0.3500 |
| cirm_fnd | 0.8458 | 0.8226 | 0.3600 |

曲线保存为每个 pilot 的 learning_curve.jsonl；最优 checkpoint 只按源域等权 Macro-F1、BCE 和更早步数选择。没有使用 politics 目标数据调试 DG。reference 有自己独立的作者划分，不为 DG 做超参数选择。

## 历史问题、当前限制与下一步

已修复且保留证据：下载截断与旧 wheel 网络失败（DOWNLOAD_ISSUES.md）；首次 FP16 探针溢出（doctor_attempt1.log）；MERMAID base 命名导致 adapt 查找失败（queues/smoke_recent_weibo21/0001.failure.json）；阶段切换残留梯度对恢复一致性的影响（resume_checks/*.previous_*.log）。这些历史失败不能当作当前未完成模型。新旧源码存档见 reports/code；跨版本评估兼容性有显式记录，训练续跑仍严格拒绝身份不一致。

本轮无阻止 12 模型小规模验收的未解决模型问题。另以当前源域全量数据对十个 DG 模型的正式 batch 进行三步组件资源探测：DEAR 两阶段、MERMAID 全部 66 个训练阶段均覆盖，并分开测量源验证和 checkpoint I/O；这些临时模型随探测销毁，没有形成正式选模或目标评分。FORMAL_COMPONENT_PROBES.json 与 RUNTIME_ESTIMATE 分项记录估计及边界。正式多折多种子按要求未启动；英文 DG 仅完成数据／编码器准备和队列，未进行十模型英文 smoke。统一 finetune/AMP 训练器尚未实现，不把 frozen 验收扩展到这些 profile。

完整队列：Weibo21 270 项、En-3 90 项、CIRM 消融＋PlainMoE 297 项。消融整队列预计 36.73 GiB checkpoint，超出 25 GiB active 预算；已检查三个 99 项 shard（每片约 12.24 GiB）。跨片／跨 campaign 执行前需明确归档保留策略，并按已有占用重新检查空间；本轮未删除任何用户资产。

继续检查或重跑工程验证：

```powershell
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe scripts/audit_runs.py --all
.venv/Scripts/python.exe scripts/recheck_saved_runs.py
.venv/Scripts/python.exe scripts/run_suite.py --suite smoke_recent_weibo21 --device auto --resume
```

后续正式执行入口（本轮仅检查；启动前确认资源与共同配置）：

```powershell
.venv/Scripts/python.exe scripts/run_suite.py --suite full_weibo21_dg --device auto --execute --resume
.venv/Scripts/python.exe scripts/run_suite.py --suite full_en3_dg --device auto --execute --resume
.venv/Scripts/python.exe scripts/run_suite.py --suite full_cirm_ablations --shard-count 3 --shard-index 0 --device auto --execute --resume
.venv/Scripts/python.exe scripts/collect_results.py
```

阶段续跑命令见 RUN_INDEX.json 中 DEAR/MERMAID 的实测 resume 命令。使用相同配置与代码的 last.pt，数据／配置／encoder／源码不匹配时必须拒绝；中途 best.pt 仅用于评估，不冒充阶段边界。正式路径的源选模后 target gating 与域／seed 聚合已用合成工程夹具测试，未为测试读取真实 target。
