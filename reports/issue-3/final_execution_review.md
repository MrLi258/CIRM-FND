# Issue #3 最终执行、预算与归档证据链只读复核

复核快照：2026-11-17 21:50:09.940830–21:50:10.196876 +08:00。研究执行提交为 `c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`；复核时本地报告提交 HEAD 为 `91ccef5f9c0d8f206a57911023d5eb3ea6908d98`，两者不可混用。此文是最终收尾方法和中途证据快照，不是最终八项实验验收。

本次只读代码、计划、manifest、ledger、环境版本元数据与文件大小；只写本文。未运行报告脚本、审计脚本、测试、模型或原 CLI；未导入 torch、调用 CUDA、读取 target 预测或 target 原始数据；未修改其他报告、运行证据、环境或队列。

## 1. 完成状态与空值口径

未发现把缺失性能指标填成零、或仅因训练 8/8 就宣称计算流程完成的路径。但最终交付必须区分以下状态：

| 字段或文件 | 实际含义 | 最终解释边界 |
|---|---|---|
| 每项 `run_manifest.status=completed` | 该项源域训练完成，源验证选中的 best 已回载核验 | 不是诊断、target 评价或整轮交付完成 |
| `console_status.status=gpu_workflow_completed` | 固定八项源训练与锁定 target 结果齐备，driver 到达 `ready_for_analysis_and_archive` | driver 明确把 CPU 分析、归档、PR、远端回读列为下一步 |
| `report_issue3.attempt_phase` 返回 `status=completed, current_stage=archive` | 训练、诊断摘要、target 结果各为 8 且 best 全部本地保留 | **仅计算产物齐备**；不能作为 whole attempt 完成或远端交付验收 |
| source audit `audited_checks_passed=true` | 本次选中、且训练已完成的运行通过核对 | 还必须读取 `all_eight_completed_and_audited`、未完成数与未选择数；单项通过不等于全八项通过 |
| target audit `audit_status=passed` | 锁定集合中可审计的结果与身份通过，集合可以是合法 partial | 必须同时报告 `locked_target_runs`、`passed_target_runs`、`partial_reason`、`incomplete_or_unverified`；通过审计不补出未完成实验 |

`scripts/report_issue3.py:133–134` 的计算完成分支位于活动进程分支之前，且不检查 driver 终态、ledger inactive、最终审计、归档或远端回读。最后一个 target JSON 写完而 ledger/driver 尚未退出的短窗口内，也可能先出现 `status=completed`。根代理已确认暂不改脚本，在 RESULT_TEMPLATE 和报告 schema 说明中明确计算完成与远端交付验收的区别。

最终整轮验收须另行核对：driver 有限终态且 workflow 完成；ledger `active=null`；source、diagnostics、target 三份最终审计明确通过对应完整/partial 范围；全部方法、失败记录与资产状态归档；PR、完整 SHA 及证据路径已经远端回读。不能只读一个 `completed` 字段。

空值链路已核对：

- `report_issue3.py:242` 的缺失 source/target metrics 为 `{}`，`analysis.py:83–85` 提取成 `None`，CSV 保持空值；不会伪造 0 分。
- `analysis.py:102–107` 只有所有参与单元的指标非空时才算差值，否则 `status=unavailable`、差值为空并保留缺失单元。
- 独立探针 `unavailable` 不替代为零分；机制 screen 对缺指标、缺组或不可评价保持 unavailable/inconclusive。
- source audit 只审 completed；running/not_run 标为 `not_completed` 且 `passed=null`。target audit 对锁外 partial 保留空指标，对锁内缺结果记录审计错误，不绕过失败。
- 空学习曲线文件的已记录 epoch/update 数可以为 0，这是已保存进度计数，不是缺失性能指标。文件不存在时相关进度通常为空；吞吐仅在已完成且闭合训练会话分母有效时计算。
- `selected_best_epoch/step`、`completed_training_epochs`、包含恢复重放的实际已记录 updates/tokens 已分开。旧 `epoch` 只是 selected best 的兼容别名。
- best 采用路径存在性及字节 SHA 复核；last 在报告中主要转录 manifest，应以 source audit 对实际文件存在性及 `completed_best_reload_verified` 清理原因的检查为补充。`checkpoint_status` 旧准备字段已明确标为历史字段，不能据其判断当前资产。

## 2. 当前只读快照：仍非最终结果

manifest 显示中文 A/B/C/D 与英文 A/B 为 completed，英文 C 为 running，英文 D 为 not_run；六个 completed 的 retry_count 均为 0。C/D 没有最终 selected_epoch，本文不据运行中的 best 或最后一批给出最终比较结论。console 仍为 `running/train`，当前 run 为英文 C。

预算快照读取的 `resource_ledger.json` SHA256：

`8bc9b90007992d75bfe788211a1b6dc70126a42cb0c9c2e96740d5e7c96208b5`

| 项目 | 快照值 |
|---|---:|
| 已闭合会话 | 14，全为 completed |
| smoke 闭合会话 | 8；189.42766690254211 秒 |
| train 闭合会话 | 6；24189.4871571064 秒 |
| 闭合 seconds 合计 | 24378.91482400894 秒 |
| ledger `gpu_seconds_used` | 24378.91482400894 秒 |
| 合计与 ledger 差 | 0 秒 |
| 活动会话 | train / 英文 C，PID 20272 |
| 活动会话只读估算 | 8884.374150753021 秒 |
| 闭合加活动估算 | 33263.28897476196 秒，约 9.2398 小时 |
| 对 48 小时硬上限的剩余额度 | 139536.71102523804 秒；仅快照估算 |

活动会话的 PID 存在，进程创建时间与 ledger 一致；仅查询 CPU 进程元数据，没有 GPU 查询。没有重建 `GPULedger` 对象或进行故障会话 reconciliation，因此未改动账本。该值随训练继续增长，不应引用为最终 GPU 用量。

| 存储项目 | 字节数 |
|---|---:|
| `outputs/issue-3` | 5023761413，4030 个文件 |
| `reports/issue-3` | 34724987，145 个文件 |
| 两根合计 | 5058486400 |
| 距 20 GiB 上限的剩余额度 | 16416350080 |
| 同盘可用空间 | 87965454336 |
| 高于 25 GiB 底线加 256 MiB 原子余量 | 60853473280 |

这是逐文件 `stat` 的短区间快照，两个根都未观察到遍历期间文件消失；活动文件仍可能在区间中增长。本文和后续诊断、评价、导出、绘图及最终报告尚未纳入这一数值。必须在全部最终报告落盘后重新统计，不能把当前快照当最终存储验收或历史峰值证明。

## 3. 最终保守 GPU 预算审计方法

冻结资源口径见 `cirm_attempts/resources.py`：48×3600 秒总上限，46×3600 秒优化器工作停止点，在同一总额度内保留 2 小时给诊断/评价。计费对象是 smoke、train、diagnose、evaluate-target 会话墙钟，包含会话内 CPU 拟合、源验证、checkpoint I/O；不是 CUDA kernel 时间，也不是纯训练时间。

最终方法如下，不调用 runner 或 GPULedger 构造器：

1. 同一时点读取原始 ledger 字节并计算 SHA；记录观察时间、driver/workflow 终态及活动字段。只有 `active=null` 后，闭合会话总量才可称最终保守用量。若仍有 active，单列 `max(0, min(observed_unix, deadline_unix)-started_unix)`，称估算，不清空或补写账本。
2. 对所有 `sessions` 核对 seconds 为有限非负数，stage/run_id 在固定清单内；按 `(pid, process_created, started_unix, stage, run_id)` 排查重复记录。sum(seconds) 与 `gpu_seconds_used` 一致，且不超过 172800 秒；分 stage、run 汇总时不得漏掉失败、恢复或 smoke。
3. 对正常 completed/failed 会话检查开始、结束、deadline 与计费值一致。`crash_charged_conservatively` 按冻结规则计至下一次协调观察或 deadline；`ended_at` 可能晚于 deadline，不能简单用全部日历间隔替代已封顶的 seconds。hard_budget_stop 按剩余额度封顶。异常状态或不一致保留为未核验项，不自行“修正”历史账本。
4. 硬上限 watchdog 只终止自身进程；即使 ledger 写失败也在 finally 中退出。若发生极端 I/O 失败，最终审计须区分已保存证据和无法证明的时间段，不能用缺失 ledger 记为 0。`report_issue3.py:185` 的无文件默认 0 仅是进度报告回退，不能作为最终预算凭证；最终审计必须要求真实 ledger 存在。
5. target 的一次性评价历史交给 diagnostics audit：保留评价 marker/result 与 ledger 区间；先前 failed 的 pre-marker 检查和后续缓存返回允许，早于现存 marker 的 completed 评价会话标为历史不可验证。target audit 仅重算已保存预测，不是新的评价会话。
6. 吞吐单独用已完成运行的包含重放 tokens/updates 除以闭合 train-session 秒数，不能用全阶段 GPU 预算作训练分母。诊断 CPU 拟合已在 diagnose 会话计费，报告后处理 CPU 不应二次扣入 GPU ledger。

## 4. 新资产、磁盘及共享环境的最终审计方法

冻结 `asset_usage` 口径为 `outputs/issue-3` 与 `reports/issue-3` 两根中所有文件的逻辑字节数之和，包含 best、尚留存的 last、初始化、诊断缓存、日志、预测、临时文件及报告。不会把旧数据/编码器/旧 checkpoint 复制品隐去为零，也不能把“本地保留”写成“已远端备份”。

- 最终写入/导出前先核算当前总量、预计新增量及原子写入时临时文件与旧文件并存量；总量须不超过 20×2^30，磁盘 free 减预留新增量须至少为 25×2^30+256×2^20。冻结 checkpoint 保存还另行预留 tensor 估算×1.05+32 MiB；诊断缓存预留数组估算×1.01+1 MiB。后处理图表/日志导出不经过训练 guard，需主动保留相同余量。
- 最终所有文件写完后再次统计两根总量、分类字节数、同盘 free，记录快照时间及统计脚本身份。最终占用不是执行期峰值；历史峰值由运行 guard 和日志支持，不能从结束后删除 last 的较小总量反推。
- 保存全部 best 实际路径、bytes、流式 SHA 与 manifest/target lock 一致性；last 的删除仅限已完成 best 回载验证后的本轮 last。诊断 cache/probe fit 记录、失败证据及所有版本源码也需列入保留清单。旧资产不在本轮删除范围。
- 对旧资产，最终用 `asset_preflight.json` 中已有路径/摘要逐项流式回核（无需加载模型），核对旧 checkpoint、编码器与数据字节身份。本文没有再次 hash 旧大文件或读取任何 target 文件，因此不能把 `asset_status.json` 的固定说明 `old_assets: unchanged` 当作本次独立复验结论。
- 对共享环境，仅用 `sys.executable`、Python 版本及 `importlib.metadata` 查询包元数据，不导入 torch、不调用 CUDA、不执行 pip 安装/升级。当前观察：原共享解释器 `experiments/.venv/Scripts/python.exe`，Python 3.11.15、torch 2.7.1+cu128、numpy 2.4.6，与 `environment.json` 一致；这只证明这三项版本一致，不证明所有包/文件从未变化。
- 如需绘图依赖，使用另一个明确记录的环境并在结果中写其解释器和版本；不得为绘图修改训练共享环境。独立环境若不位于上述计费根，须另列磁盘占用，并仍满足同盘可用空间底线。
- 保护旧工作树/默认入口的结论应由明确路径的最终 diff/hash 和用户资源释放记录支持；`default_model_changed=false`、`no_background_service_installed=true` 等固定报告声明本身不是独立验证。无需切换旧分支、重启旧队列、关闭终端或调用 GPU 来完成这些检查。

## 5. 复核源码身份

| 文件 | SHA256 |
|---|---|
| `scripts/report_issue3.py` | `cdecb2d6ccae48f8b1f4594bf021ac3df1f61a81939afd689d7ba79d775c34df` |
| `scripts/audit_issue3_completed_sources.py` | `ed3006ad0fcf64daa40a12424ebd2d9ae660bf1db981a27327f508003aab7e08` |
| `scripts/audit_issue3_targets.py` | `805b6d42c5730ac7934ba03469d9cac583dd1918e268ac0283bcf20241162db2` |
| `scripts/audit_issue3_diagnostics.py` | `e74fccd54ad0b53a5704a2e145cff308041220ba5e1333ddbf1dfe7b07c90873` |
| `scripts/run_issue3_console.ps1` | `f57eb8a7d1942833ab3a5543fe56ffff0ad32d14f71c027e64dd93586402eb7c` |
| `cirm_attempts/resources.py` | `8d0ec8ea683f77cd76712cd481775524831eac8208ecfd2520644e6ab3001701` |
| `cirm_attempts/analysis.py` | `9e81bbfefe894ecc8c91b2a99b6ca58fd3dcdbc09a2675359e5be851446c8fdd` |
| `reports/issue-3/environment.json` | `46b6619dc0b8b8b349a79e41dbdd4591f05ee476eb95a37e14cae58b7fc998ae` |

未提出冻结运行代码改动。唯一状态解释风险已交根代理在最终 schema/RESULT_TEMPLATE 中明确；本文不授权新实验、额外恢复或预算扩展。
