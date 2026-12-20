# GitHub 任务模板

**适用规范：[COLLABORATION.md](COLLABORATION.md) v0.4；生效日期：2026-12-19。**

本文件是待填写模板，不是实际任务或运行授权。所有占位符、示例身份、阶段和预算均须根据用户本次指令填写。字段用于记录既有授权，不能由代理填写来产生用户授权。

## 1. 填写原则

一个 Issue 默认承载一次完整研究尝试，可同时包含实现、检查、诊断、训练、分析、归档及条件晋升。`task_kind` 仅分类，不限只能一种活动。一次授权覆盖列明阶段，Codex 在检查和资源条件满足后自主衔接，不在 implementation → training 等转换时重复请求批准。默认按 [EXECUTION_POLICY.md](EXECUTION_POLICY.md) 启动验收后交还，再次唤起才做约定后处理；这是用户指定节奏，既有授权不失效。

将主要假设、明确改动、固定条件、有限运行清单、预算和停止条件写清。已有决定可引用固定提交／Issue 评论，避免重复复制；授权若来自用户当前会话，忠实转录原指令并注明来源、时间与转录者，不强迫用户到 GitHub 再确认。未定范围保持 proposed，不能自行补成已批准。

## 2. 一次完整尝试模板

Issue 标题建议：`[研究尝试] <要检验的具体改良>`。以下 YAML 是填写骨架；删掉不适用阶段，所有训练和晋升条目须与实际授权相符。

```yaml
task_revision: 1
task_kind: research_attempt
sci_skills_stage: "<如 M3-M5 / M1-M2 / M6-M7 / maintenance>"
engineering_spec_author: "antigravity-gemini (山海 / SCI-Skills 5.0.2)"
engineering_spec_ref: "<工程书文件路径或 Issue 锚点>"
planned_experts: []
attempt_id: "issue-<创建后填写编号>"
variant_id: "<新方法ID；无方法变化则沿用已有ID>"
parent_variant: "<父方法ID；可为历史版本>"
objective: "<本次要解决的问题>"
hypothesis: "<可被观测支持或反驳的主要假设>"

workflow:
  - design
  - implementation
  - validation
  - training
  - diagnostics
  - analysis
  - archive
  - promotion_if_eligible

authorization:
  source: "<用户原指令／既有任务集合授权的可核查来源>"
  source_time: "<带时区时间；未知则注明>"
  original_scope: "<忠实摘录或摘要，避免扩大>"
  recorded_by: "<记录者；注明是否代理转录>"
  allowed_actions:
    - implement_specified_method
    - run_relevant_checks
    - run_listed_diagnostics
    - train_listed_configurations
    - analyze_results
    - archive_code_and_evidence
  merge_scope: "<归档合并及条件晋升的实际授权；不默认等同>"
  remaining_decisions: []

references:
  base_commit: "<远端核验的完整SHA>"
  evidence_paths: []
  protocol: "<锁定的数据视图／split／评估协议引用>"
  prior_decisions: []

experiment:
  changed_modules: ["<明确模块、目标或梯度路径变化>"]
  fixed_conditions: ["<与对照匹配的实际条件>"]
  run_matrix_ref: "<本Issue表格或已批准配置／数据／折／seed清单>"
  probe_fitting: "<是否包含、拟合数据、验证数据和预算>"
  known_confounds: []
  support_or_refutation_criteria: []

budget:
  max_new_training_runs: "<明确有限数量或已有批准政策引用>"
  max_recovery_attempts_per_run: "<有限恢复次数或政策引用>"
  max_epochs_per_run: "<锁定配置或上限>"
  wall_time_cap: "<批准上限／停止条件>"
  resource_window: "<资源、空闲窗口、串行规则>"
  preserve_existing_jobs: true

execution:
  mode: launch_and_handoff
  performance_policy: docs/research_handoff/EXECUTION_POLICY.md
  performance_preflight:
    max_candidates_per_fold: "<任务采用的有限数>"
    max_gpu_minutes_per_fold: "<任务采用的有限分钟数，计总预算>"
    logical_batch_candidates: ["<明确候选>"]
    allowed_execution_changes: ["<微批/token budget/数据路径等>"]
    max_concurrent_new_jobs: "<1或明确允许的有限并发>"
    selection_basis: source_only_throughput_and_correctness
    lock_matched_recipe_per_fold: true
    conditional_matched_control_slots: "<配方变化或历史资产缺失时可补对照数>"
  offline_queue_stages: ["training", "source_validation", "checkpoint_acceptance"]
  deferred_until_user_resume: ["<已授权诊断/目标评价/分析/归档>"]
  independent_driver_required: true
  launch_verification_cap_minutes: "<例如5；超时如实交接，不能虚称成功>"
  no_continuous_agent_polling: true
  failure_policy: "<默认停止队列并保留已完成项；有限恢复按budget>"
  launch_receipt_ref: "<执行后填写，含PID/创建时间/日志/真实步/独立性范围>"
  resume_instruction_ref: "<启动后给用户的接续指令>"

archive:
  keep_all_method_versions: true
  include_negative_and_failed_attempts: true
  pin_full_execution_source: true
  checkpoint_policy_ref: "<真实存储预算、保留和备份策略>"
  update_registry: true

promotion:
  mode: "<not_in_scope / manual / conditional_if_authorized>"
  policy_ref: "<预先约定政策；不适用时写不适用>"
  selection_scope: "<语言／协议／资源范围>"
  selection_role: "<source_development / exploratory_selection / 不适用>"
  evidence_level_required: "<provisional或事先规定确认标准>"
  guardrails: ["<关键退化限制与允许取舍>"]
  authorization_ref: "<实际用户授权来源，不从mode字段推断>"
  keep_previous_default: true

deliverables: []
acceptance: []
stop_conditions: []
```

### 2.0 工程书硬契约要素（Gemini 填写、Codex 逐项核验）

- 锁定修改文件与函数白名单、接口签名，以及受保护、禁止触碰的模块和历史资产。
- 写明数学公式、张量维度、精度边界、`detach()` 位置与梯度路径；批耦合损失须注明完整逻辑批语义。
- 列出前置门禁断言：相关单元测试、参数冻结 `emb_delta == 0.0`、`best.pt` 重载 `reload_max_abs_logit_diff == 0.0`、`local_files_only` 离线加载；按任务适用性填写，不伪造验证。
- 给出匹配对照与锁定运行矩阵、资源预算、支持/反驳/停损判据及一键派发给 Codex 的执行指令块；完整八项标准见 [COLLABORATION.md](COLLABORATION.md) §2.6。

### 2.1 运行清单

每一项可解析到真实配置，不以“跑完整实验”替代有限范围。以下行均为占位格式：

| run／配置 | variant | 协议／数据／折 | train seed／split seed | 对照与匹配条件 | 预算／顺序 |
|---|---|---|---|---|---|
| `<待填写>` | `<待填写>` | `<待填写>` | `<待填写>` | `<batch、冻结、长度／分窗、精度、dropout、采样、更新预算等>` | `<待填写>` |

在已有结果足以构成对照时引用对应 manifest，无须默认重跑全部基线或三个 seed。若复用对照有不匹配因素，明确列出，不写成严格单因素比较。探针拟合和小型恢复计算如实计入适用预算。吞吐试跑权重不进入正式初始化。对照是否复用以实际公共配方和资产为准：B32匹配优先复用，选择更大batch则在预留槽位补匹配R1。预留允许条件分支，不是必须把所有槽位跑满；在原定条件和总预算内选择无需再请示。

### 2.2 验证与判据

| 待验证问题 | 观测量 | 对照 | 支持判据 | 反驳／不足判据 |
|---|---|---|---|---|
| `<具体假设>` | `<可以实际测量>` | `<明确固定条件>` | `<预先声明>` | `<包括无法区分情形>` |

阶段清单可在同一 Issue 逐项更新：方法／实现、相关检查、指定诊断、指定训练、结果分析、版本及失败归档、是否晋升的结论。不存在“只有指标上升才能完成”的默认条件。

### 2.3 启动后交接与再接手

任务需明确训练内自动源验证/早停/保存、离线队列可执行阶段，以及用户再次唤起后再做的阶段。锁定全部待运行资产为本地可加载；不能只开日志查看器，却让实际训练依赖 Codex 在线会话。必要时提供一键本机启动器并如实注明待启动。

首次交付是“已启动并交还”，不是“实验完成”；使用 RESULT_TEMPLATE 第2.1节。用户再次唤起先核验进程、锁、清单、manifest和预算；仍在训练则报告后交还，已结束则继续原授权后处理。源验证照常由本地程序执行，独立探针/目标评价不因同属一个Issue就默认提前执行。

### 2.4 交付与停止条件

交付至少覆盖方法差异、实际执行版本与配置、必要验证、运行状态及证据、负结果／失败说明、版本登记、权重资产状态、默认是否改变及理由。使用 [RESULT_TEMPLATE.md](RESULT_TEMPLATE.md) 回传。

达到配置清单／预算上限、完成指定对照或得到预先定义不可行证据后停止本轮并归档。资源未就绪记录 waiting_for_resource，不影响现有作业，不假定后台自动等待。超范围新结构、更多运行、改协议或额外预算先提交具体增量决定，原范围内可继续部分照常完成。

## 3. 普通审阅／文档／维护任务短模板

无需新模型或训练的任务可直接用以下 Markdown；不能因模板简单而隐含训练授权。

```text
任务标题：
task_revision：
task_kind：review / maintenance（只用于分类）
engineering_spec_ref / sci_skills_stage（可选）：
attempt_id：issue-<编号>
目标与范围：
授权来源、时间与记录者：
允许动作及明确限制：
base_commit／需阅读文件或证据：
必要检查：
交付物与验收项：
合并授权范围：
停止条件／尚未解决决定：
```

纯文档任务无需填写虚假的 variant、运行或 GPU 字段，也无需为无关训练增加确认。具体训练未获授权时，设计建议仍可完整形成并交付。

## 4. 有限候选集合与修订

用户一次批准多个明确候选时，可由一个父 Issue 管理。列出每个候选的子标识、variant、父版本、变更、运行清单和总预算；分别归档所有候选的结论。只有任务复杂到需要独立跟踪时才建子 Issue，不强制追加审批轮次。

改变目标、允许动作、正式协议、模型／折／seed 或预算等实质范围时增加 `task_revision`，保留上一版、差异与新增授权依据。常规实现修错不等于新研究假设，不逐项再次审批。晋升政策已有且授权覆盖时按政策执行；政策缺少必要取舍时完成归档，将新增决定具体列出。

## 5. 完整尝试示例——仅说明，不是已授权实验

示例任务为“实现指定内容表示改良，完成有限对照并保存新方法版本”。同一 Issue 写明新 variant、父版本、唯一主要假设、两项预先指定运行和资源上限；这里的“两项”只是示例数字，不是项目默认预算或真实运行许可。

当用户明确批准这整个尝试后，Codex 完成实现、检查和有限预检即可启动批准清单；启动验收后交还，用户再次唤起后完成已授权诊断、分析和归档，无需阶段性再批准。未提升则保存全部版本和结果，默认不变，正常完成；符合已有条件晋升政策则同一 PR 更新默认并保留旧版。新的结构假设、未覆盖的中英文取舍或预算扩大成为后续具体决定，不自动无限搜索。
