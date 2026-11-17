# Issue #3 最终归档准备审查（进行中，非最终验收）

审查者：Codex 子任务执行者。审查时间：2026-11-17T21:49:01+08:00。仅做源码／保存报告读取、Git 差异检查和受保护源码字节哈希；本次只新增此文件，不修改 METHOD、registry、运行源码或其他报告，不加载模型、检查点／缓存张量，不运行测试、前向、训练、探针或 GPU 工作，不读取目标数据或目标结果，不执行 GitHub 操作。

本清单用于 GPU 阶段结束后的原范围归档，不构成新实验、模型晋升或合并授权。证据采用已保存状态：`attempt_status.json` 的观察时间为 2026-11-17T19:23:02.089757+08:00，正式完成 6/8、best 诊断 0/8、目标评价 0/8；英文 C 的训练仍未完成，D 尚未开始。本次没有查询进程存活，不能把旧状态文件当实时监控。下列“最终需补齐”均为待办，不能预先视为通过。

## 1. 固定身份与审查范围

| 身份 | 完整引用及含义 |
|---|---|
| 任务 | Issue #3、task_revision 1、attempt_id issue-3；`task_contract.md` 为冻结接手版本 |
| 起始基准 | `c483208d46bef1f2e6d46e8f4fa29020b446d766` |
| 架构实现／初始检查与 smoke 快照 | `24a074827142b07f5736f021a8289a01406a12d6` |
| 正式执行代码 | `c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`；完整公共组件、封存依赖和实际导入以各 run manifest 为准 |
| 此次审查工作树 HEAD／此前已发布六项阶段快照 | `91ccef5f9c0d8f206a57911023d5eb3ea6908d98`；本地 HEAD 已重新读取，既有远端凭证是 `remote_readback_six_runs.json`，此次未重复远端读取 |
| 原工作树 HEAD | `8836eefd9281549959631e5bf00fa53b2bb71124`；不是本轮基准或执行身份 |
| 交付路线 | `codex/issue-3-dual-conditional`，主要 Draft PR <https://github.com/MrLi258/CIRM-FND/pull/4>；不自动合并 |

本次查看了冻结任务契约、COLLABORATION v0.2、RESULT_TEMPLATE、第 19:23 阶段 response、四份 METHOD、registry/champion、架构标签凭证、初始化/验证/资产/保护元数据及与资产生命周期相关的冻结执行代码。没有重做 Issue 最新评论的远端接手核验；最终发布前由主执行者完成所需的最新评论和远端引用核验。

本次执行以下只读 Git 范围检查，输出均为空：

- 对 `c6a344...` 比较 `cirm_attempts/`、`finetune_fulltext/`、四版本 `model.py/loss.py/configs/`、封存 `runtime_source/` 与 `CIRM-FND/champion.yaml`：冻结运行路径未变。
- 对任务基准 `c483208...` 比较原 `CIRM-FND/model.py/loss.py/train.py/configs/`、`champion.yaml`、`finetune_fulltext/`、封存源码、`START_FINETUNE_FULLTEXT.cmd`：新工作树保留旧入口。
- 原 `experiments` 工作树上述旧执行路径相对其自身 HEAD 无差异；原 HEAD 未变。其 Git status 仍列出既有 `PAIRED_RESULTS.csv`、`progress.json`、`progress_seed2021.json` 修改；本审查没有清理或改写这些进度文件。

## 2. 四版本 METHOD 与 registry 的精确收尾清单

四版本对应关系必须保持：

| 格 | variant_id | 方法 | 两个运行路径中的 cell |
|---|---|---|---|
| A | cirm_mask_uncond_v1 | 互补 mask＋无条件对抗；简化 disentangled_moe 对照，不是历史 full | `issue-3_weibo21_disasters_A_s2021_r01`、`issue-3_en3_covid_A_s2021_r01` |
| B | cirm_dual_uncond_v1 | 独立双映射＋无条件对抗 | 同前缀的 B 运行 |
| C | cirm_mask_cond_v1 | 互补 mask＋类条件对抗 | 同前缀的 C 运行 |
| D | cirm_dual_cond_v1 | 独立双映射＋类条件对抗 | 同前缀的 D 运行 |

四份 `CIRM-FND/variants/<variant_id>/METHOD.md` 的导入措辞已经修正为同目录 `model.py`，冻结假设／判据已经链接到 `reports/issue-3/task_contract.md` 第 1、9 节；不要重复报告为未解决缺口。最终需：

1. 依据实际终态替换末段 `Final results and mechanism conclusions remain pending...`，如完整执行则给实际分析入口；如 partial 则写具体未完成项。允许负结果和机制不足，不以成绩提升作为完成条件。
2. 引用最终 `response.md`、两项 run manifest、`paired_results.csv`、`mechanism_review.md` 和 `asset_status.json`，不复制第二套手工分数总账。
3. 保留 parent、implementation_revision、精确模型和损失规格、无 CF、B/D 容量多 1,082,623 参数、单 seed/探索性质、不晋升说明。必要时增加架构 24a 与正式执行 c6 的不同职责，不把最新报告 SHA 当模型执行 SHA。
4. METHOD 的收尾文档可进入最终证据提交；不得因此移动已有架构标签或宣称该新文档已经存在于旧标签快照。

`CIRM-FND/variants/registry.yaml` 当前四项均为 `implementation_status: implemented_runtime_validation_in_progress`、`conclusion: pending_fixed_matrix_and_best_diagnostics`。最终应逐项更新：

| 字段 | 最终动作 |
|---|---|
| `implementation_status` | 按实际实现和验证终态收尾；部分运行未完成要另列，不把实现通过等同于科学机制通过 |
| `implementation_code_ref` | 保留 24a 完整 SHA，作为已登记实现／标签快照 |
| `execution_code_ref` 或清楚命名的阶段执行映射 | 补正式 c6 完整 SHA；smoke、诊断、目标的实际身份仍引用各自记录，不能以标签代替 |
| `evidence_paths` | 保留两项 manifest/计划/状态/资产，并补最终 response、四格、机制和审计入口；全部方法和未完成/失败均可追踪 |
| `conclusion` | 按两折各自实际结果概括，分开实现、性能、机制；不预设 D 胜出，不写跨 seed 显著性 |
| `checkpoint_status` | 继续索引逐运行 `asset_status.json`，确认每个已完成 best 的位置、摘要和保留状态可达；不要仅写笼统“权重已备份” |
| `archive_tag` / `archive_tag_status` | 四标签维持 `arch/<variant_id>-r1` 指向 24a；最终重新核验远端引用后记录真实状态，不宣称平台保护 |
| `default_promotion` | 保持 `not_in_scope`；`proposed_v1` 登记不覆盖、不移除 |

顶层 `runtime_integration:false` 应继续表示默认选择器的元数据尚未接入；可用说明澄清本轮隔离 loader 已实际运行，不能为了展示完成而切换旧默认入口。

## 3. RESULT_TEMPLATE 最终回传需要实际补齐的内容

写入既有 `docs/research_handoff/rounds/20261117_issue-3_dual_conditional/response.md`，不修改模板本身。按模板五部分收尾：

| 部分 | 需补充/核验的具体内容 |
|---|---|
| 实际完成范围 | 八项正式 run_id 的终态；8 个 smoke 的各 20 步；实际命令与 retry_id；失败/未执行/合法 unavailable；累计 GPU 预算、存储和恢复次数，不能把恢复 replay 视为新独立运行 |
| 执行与输入身份 | base/架构/正式执行/证据/delivery SHA 分开；公共和封存导入摘要、解析配置、源 split/encoder/tokenizer revision、环境；每项 source-selected best 轮/步/摘要与实际总轮/总更新数分开 |
| 结果与解释 | 按两折分别给 A/B/C/D 源/目标表和 B−A、C−A、D−B、D−C、交互项；目标六项规定指标；实际独立条件探针、A/D 固定 MLP 挑战、专家/路由干预；代码事实、观测与假设分开 |
| 归档与默认项 | 四方法和所有运行/失败/负结果索引；固定 refs；每项资产状态；归档验收与晋升分开；旧模型/入口/权重保护依据；默认未变 |
| 远程交付 | PR #4、最终 evidence_snapshot_commit、PR head、推送并回读后 delivery_commit；具体路径/完整 SHA/回读时间；本地生成、提交、推送、回读分别报告；未合并；下一接手摘要 |

判据必须沿用冻结第 9 节：D 相对 A，在 e 拼接或 z 的类条件领域 BA 至少下降 3 个百分点、源域等权 Macro-F1 下降不超过 1 个百分点，同时核查 MLP 挑战和任务保留。基线接近机会、缺组、不可评估、相互矛盾时保留不足，不填零、不选择性报告最佳表示。两折不合成一个“总提升”。

必须保留的解释边界：容量差异；实际更新数/早停不同；辅助项爬坡；源验证已参与选模；单 seed；已有目标观察的探索性质；非逐位确定性。`numerical_trajectory_audit.json` 是 A/C 首轮的限定日志前缀观察：初始 RNG/采样相同、零辅助项阶段已有数值轨迹分歧，来源未定位；不能当条件对抗效果、seed 方差、已定位 bug 或 C 最终结果。

当前 CPU 报告是历史验证：10 个模型/梯度用例与 31 个运行器/门禁/诊断用例合计 41；模型/梯度报告记录时间 12:28:05+08:00。它们是同一批检查的不同报告视图，不能计为额外 10+10 个独立测试；h=16 覆盖详细梯度，h=768 覆盖初始化、容量与短前向，encoder 由可微 Linear 替代的限制保留。`validation_summary.json` 的 `passed_cpu_only` 是历史状态，最终仅更新后续实际完成字段和观察时间，未重跑就不声称重测。

最终配套证据入口应包括：

- `attempt_status.json`、`normalized_results.json`、`paired_results.csv`、`four_cell_contrasts.csv`、`source_result_audit.json`、`asset_status.json`、`resource_ledger.json`。
- 每项 `run_manifest.json`、`learning_curve.jsonl`、`train_log.jsonl`、源指标/预测以及失败/恢复记录。
- `probe_protocol.json`、各运行 `diagnostics_complete.json` 与 `diagnostics/` 明细、汇总 `probe_results.csv`、`expert_diagnostics.csv`、`expert_pairs.csv`（实际产生后）、`mechanism_screen.json`、`mechanism_review.md`。
- `target_evaluation_lock.json`、各运行 `target_evaluation_started.json`、`target_result.json`、`predictions_target_test.jsonl`（仅允许分享的 ID/标签/分数/域，不包含原文）。本审查没有读取这些目标产物。
- 终态 `diagnostics_result_audit.json`、`target_result_audit.json`，以及图表/plot manifest（如渲染成功）。脚本存在或合成检查通过不表示真实审计已经通过；合法 unavailable 与结构不一致必须区分。
- 更新 DECISIONS/OPEN_QUESTIONS/JOURNAL 的实际接受决定和未解决问题，然后用独立工作树 refresh 与显式 `--asset-root ../experiments` 更新生成交接。此清单本身未执行 refresh。

## 4. GPU 阶段完成后的实际资产字段与保留验收

以下是必须具备的资产索引职责，可复用现有 manifest/asset_status/cache metadata，不建立重复总账。先完成既有协议要求的 best 重载、诊断与统一评价，再做字节/路径/一致性核验；归档检查不能触发额外模型前向或重拟合。

| 资产 | 需保留的实际字段/证据 |
|---|---|
| 每项正式 best | attempt/variant/run、role=best、绝对本地路径及相对隔离 run_root 位置、SHA-256/expected SHA/匹配结果、bytes、核验时间、`retained_local` 与 `backed_up`、缺失原因；选模规则/源 split、selected epoch/step、实际执行/配置/依赖身份、保存时内部 token budgets、原始重载差值和重载时间来源 |
| 本轮 last/optimizer | 路径、`retained_local`/`not_retained`/`unknown`、实际存在性、保留或清理原因、恢复来源/retry_id/执行与配置摘要。完成后按既定 `completed_best_reload_verified` 策略不保留 last 是允许状态；last 内含的 optimizer 不可另声称仍可恢复。未完成/失败项按真实可恢复状态记录，不能清理旧资产 |
| 公共未训练初始化与样本顺序 | `outputs/issue-3/initialization/` 两语言 head `.pt` 和 sample-order `.npy` 的位置/bytes/文件 SHA、common/mask/dual 张量组摘要、trained=false、seed/RNG、完整样本顺序摘要、encoder revision；既有原始数据/预训练权重只读复用，不重复拷贝或上传 |
| 源诊断表示缓存 | `outputs/issue-3/<run_id>/diagnostics/cache/source_train.npz` 与 `source_val.npz` 及各 `.json` metadata：位置/bytes/SHA、checkpoint identity、split/ID/y/d/长度及表示 shape/dtype schema、配对样本摘要、当前保留状态。`probe_selection.json`、`diagnostics_lock.json` 和 `diagnostics_complete.json.cache_paths` 相互一致；不落盘或上传整套 token H/原始新闻 |
| 探针拟合与专家诊断记录 | 固定 protocol 摘要、缓存/best 身份、每个 representation/condition/kind 的一次拟合 claim/result、计数/机会水平/状态/缺组或失败原因/警告；不要删除 interrupted/failed 记录。若探针模型参数本身未持久化，如实说明，不能把结果 JSON 称为探针权重备份，更不能为补归档再拟合 |
| 源/目标预测与指标 | 按 run/best/threshold/split 标识，文件路径/SHA/行数/审计范围；最终 lock 绑定的 best/diagnostics 摘要可追踪；数据原文不上传。目标结果缓存复用与新增评价次数分开 |
| 实际环境及绘图依赖 | 保留训练 `environment.json`、`environment_packages.json`；若后续使用独立 plotting environment，另外记 Python/matplotlib 版本、输出图/输入摘要，其磁盘占用计入新增资产，不能覆盖训练环境身份 |
| 总预算与保护 | ledger active 为空的终态、阶段开始/结束/暂停及保守计时口径、总 GPU 秒/48h、优化器工作46h与收尾预留、实际新增 bytes/20GiB、free bytes/25GiB及观察时间、每项恢复上限。旧权重、源码、HEAD 和进度文件保护证据单列 |

当前 `asset_status.json` 的 best 对象已有 `status/path/sha256/expected_sha256/hash_matches_manifest/bytes/retained_local/backed_up/reason`。最终应刷新到真实终态，而不是沿用 19:22:59 的六项快照。`manifest_checkpoint_status` 已被 reporter 明示为准备期旧字段，不能用其 `not_created` 否定已验证存在的 best；权威保留依据是带观察时间的路径/字节/hash 核验。

代码推送不等于大型资产备份。现有六项 best 的 `backed_up=false` 必须保持，除非实际发生可核验备份。缺失权重时写“可按固定代码与配置重训，当前不能直接加载该权重”，不补造摘要或声称完整恢复。需要新训练/更大预算的恢复不由此审查授权。

## 5. 旧主入口与 champion 的保留证据

`CIRM-FND/champion.yaml` 仍为 `proposed_v1`、`legacy_default_unranked`、`runtime_integration:false`、`runtime_binding:metadata_only`；没有晋升依据或运行入口切换。本次重新哈希了 preservation baseline 中全部 **77 个受保护源码对象**，在 21:49:01+08:00 全部匹配初始摘要：

- 新工作树 `CIRM-FND/champion.yaml`：`dc0043f0d58c6e6064aa2916792790d0d0020cc835e7227d9f7c9b91caa95d1c`。
- 原工作树 `START_FINETUNE_FULLTEXT.cmd`：`6092963c16b7775c1a61764feb9512051e2b7b456656fc7b4e523e9666c48497`。
- 其余对象为原 `finetune_fulltext/` 和封存运行源码；逐文件完整 baseline/此前匹配值见 `preservation_check.json`。本次结果为 77/77，未发现差异。

两份历史 best 使用 `preservation_check.json` **19:26:11.772966+08:00** 的已有字节核验，此次未重新读取二进制权重：

| 原运行 | 已保存匹配 SHA-256 |
|---|---|
| `000_weibo21_cirm_fnd_disasters_2021` | `827b54836098d6a56bb485ea9c6270a513be4338c10495264a5d2ab55199402a` |
| `027_en3_cirm_fnd_covid_2021` | `261e26a4b2cccd8e82af1bb65020030181a94e8870f479a3b33cbd58334f0cf6` |

因此“79 个保护对象通过”是既有 19:26 报告的结论；本次新增的是 77 个源码对象的较晚复核，不能声称此刻又核验了两份旧 best。该保护清单也不等于整台磁盘或全部旧权重的全量证明。最终归档应保留实际证据时点与范围，必要的终态保护核验由主执行者统一记录。

## 6. 远端回读与完成门槛

`architecture_refs.json` 保存四个标签于 2026-11-17T04:34:06.417Z 的 GitHub refs 读取证据，全部指向 24a；只是项目不移动/不删除约定，不是平台标签保护。最终应核验四标签仍指向原提交，且完整正式执行 c6 在远端可读。

`remote_readback_six_runs.json` 证明此前发布的是 91ccef... 六项进行中快照；它不是最终八项/诊断/目标回读凭证，也未证明这个新审查文件已发布。当前 response 文本仍按其写入时点提到更早 b3 快照；最终收尾时应更新最新阶段与最终发布引用，保留历史凭证，不回写假称旧快照已包含后来结果。

最终推送后至少逐项读取：registry、四份 METHOD 与配置、最终 response/交接入口、八项 manifest、四格/机制/探针/专家汇总、资产/预算/保护记录和实际审计报告；核对完整提交 SHA、路径及 blob/内容匹配。PR head 与 final delivery SHA 取真实 head，不能取 GitHub 临时试合并 SHA。`delivery_commit` 放在推送后的 Issue 回执，避免把包含文件的最终 SHA 自引用进该文件。

最终可归档的条件是：原有限范围已完成，或逐项诚实说明 budget/失败/未执行；所用 best/输入/执行身份一致；无隐藏重跑或遗漏负结果；实际诊断和目标审计通过或明确其缺口；全部版本/资产状态登记；报告与远端证据对应；默认未变、PR 未自动合并。当前训练与 GPU 后续阶段尚未终结，本清单不作最终验收通过结论。
