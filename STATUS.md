<!-- BASELINE_CAMPAIGN_START -->
# 基线正式训练已启动（2026-11-10）

9 个 DG 基线；新增 297 项，中文 PlainMoE 27 项复用。独立可见终端、离线模式、最多双任务。
实时状态见 reports/baselines_full_20261110/progress.json，报告见同目录 EXPERIMENT_REPORT.md。
续跑：START_BASELINES_FULL.cmd。此启动记录不是完成声明，以下历史记录按各自日期理解。
<!-- BASELINE_CAMPAIGN_END -->

<!-- CIRM_CAMPAIGN_STATUS_START -->
# CIRM-FND 正式实验：completed

更新 2026-11-09T22:20:50.422145+00:00；完成 306/306（主模型 36/36，新增消融/对照 270/270），失败 0。当前项：见本地窗口及progress.json。

用户已明确授权完整模型＋全部消融。全部配置已在目标评价前冻结；真实CUDA检查、14份协议审计及13项相关测试通过。运行于独立可见PowerShell，额度/对话结束不影响进程。

报告与逐项证据：reports/cirm_full_20261109/EXPERIMENT_REPORT.md、RUN_STATUS.csv、commands.jsonl。当前尚未完成的实验不能写成full_run_completed。续跑：START_CIRM_FULL.cmd。
<!-- CIRM_CAMPAIGN_STATUS_END -->

# 最新状态：科研代码与实验说明整理完成

12个模型已补齐公式、参数、资源三类独立说明（共36份），共享框架和模型代码已展开整理。完整入口见 docs/RESEARCH_CODE_GUIDE.md，文档索引见 docs/EXPERIMENT_PARAMETERS.md，资源估计见 reports/MODEL_RESOURCE_ESTIMATES.md，本次验收见 reports/refactor/REFACTOR_REPORT.md。

验证：23个模型/消融夹具、2488个张量重构前后完全一致；18项测试通过；24个旧run独立恢复通过；新CIRM真实20步、DEAR/MERMAID完整阶段及跨进程续跑、纯正文CLI均通过。12模型24个CLI帮助入口通过，正式队列已按新代码dry-run，真实target评分仍为0。

旧checkpoint可做显式兼容性评价；跨源码hash的训练resume仍拒绝。finetune/AMP和正式长实验未纳入此次整理。全视图cache约16.10GiB高于12GiB预算，后续需分批保留。

以下保留之前实施记录。

# 实施状态 — 2026-11-09

P0–P7 本轮默认范围已完成，最终交付审计通过。完整证据见 reports/IMPLEMENTATION_REPORT.md、REPRODUCIBILITY_MATRIX.csv、RUN_INDEX.json 和 DELIVERY_CHECK.json。

| 阶段 | 状态 | 实际证据 |
|---|---|---|
| P0 | 完成 | 原文件 hash 不变；Method 公式对齐；RTX 5060 Ti 实际 CUDA FP32/BF16/FP16 更新 |
| P1 | 完成 | 中英文真实权重；14 份 split manifest；真实辅助输入 |
| P2 | 完成 | ERM/TextCNN/BiGRU/PlainMoE 各 20-step smoke＋源验证＋独立 reload |
| P3 | 完成 | EANN/VREx/GroupDRO/CIRM 各 20-step smoke；机制测试 |
| P4 | 完成 | MDFEND 已知域参考、M3FEND 额外输入参考；memory/LNN 恢复 |
| P5 | 完成 | DEAR 两阶段 6 步；MERMAID 全 66 个训练阶段 198 步；真实断点对照 |
| P6 | 完成 | 四渐进消融；三个 100-step pilot；正式 batch 分阶段校准；270/90/297 队列 dry-run |
| P7 | 完成 | 18 项测试通过；实际命令、日志、checkpoint、差异、阻塞与续跑入口齐全 |

校准设置：local_rtx5060ti_16gb；torch 2.7.1+cu128；FP32 计算，FP16 缓存；提取 B=16，smoke B=16，pilot B=32。多阶段单域专家 B=16，门控／DEAR 正式资源探测 B=32；逐阶段参数见 calibration JSON。

未执行：正式多折多种子与真实目标评估（用户要求本次仅生成检查队列）；英文十模型 DG smoke；finetune/AMP 训练轨道。当前 12 模型无运行阻塞；全消融 checkpoint 预算超过 25 GiB，已检查三个 99-run shard，后续需归档策略。DG politics 未用于训练／配对／选模／smoke 调试；reference 严格单列。

下一步实用命令见根 README、各模型 README 与 reports/IMPLEMENTATION_REPORT.md；不要重新下载已有 hash 验证资产。

## 实施历史（按时间保留）

P0 初始：已完整分段阅读计划；原文件 hash 见 reports/original_files.json。项目及祖先未发现 AGENTS.md。已建立 Python 3.11 项目环境、下载作者资产并核对 PDF。

P1：Weibo21 9128 reference / 8713 DG，九折；En-3 30347 reference / 26341 DG，三折；全部原 split 另存。两条语义映射已建立。
P2–P5：12 模型代码、共享框架、多阶段训练器已写入，尚待 torch 安装后的机制/真实验收。
P6：消融、pilot 配置和正式队列入口已写入，未声称运行通过。官方大文件仍下载中；分块传输已看到真实进度。

网络校验：发现一次中文权重长连接截断（88,807,618 / 411,578,458 bytes）；该文件未用于训练。下载器已增加 Content-Length、官方 LFS SHA-256 和 Range 校验，并保留可续下载分段。CUDA wheel 同样使用官方索引公布的 SHA-256。
代码检查：compileall 已通过；尚待 torch 可导入后执行 pytest，不将静态检查称为机制测试通过。原 PDF 与计划 hash 再核对均未变。

中文 encoder 完整文件已通过官方 LFS SHA-256（411,578,458 bytes）；AutoModel 实际加载仍待 PyTorch 安装，尚未计入 real smoke。

P1 协议审计通过：14 份 manifest（9 中文 DG＋3 英文 DG＋2 原 split reference），ID/group 不重叠及目标隔离检查通过。中英文完整权重均已下载且经官方 LFS hash 校验；待 torch 加载验证。

CPU 机制测试实跑：15 passed in 25.69s（torch 2.7.1+cpu），包含 CIRM、数据隔离、checkpoint 续训、M3FEND memory/LNN、DEAR refinement 冻结集、MERMAID 阶段与纯文本接口。中英文 AutoModel 已真实加载；英文缺失的仅为未使用 pooler 参数，Token 主干完整。
正式队列 dry-run 已执行：Weibo21 270、En-3 90、CIRM 消融+PlainMoE 297 项；尚未执行正式训练。

- 2026-11-09T01:41:44.058739 smoke_core_weibo21/erm: exit 0; reports\queues\smoke_core_weibo21\0000.log

P0 GPU 实测通过：RTX 5060 Ti sm_120，torch 2.7.1+cu128 / CUDA 12.8 / cuDNN 90701，驱动 610.88；FP32/BF16/FP16 均完成有限梯度和两次 AdamW 更新。首次 FP16 大 scale 探针失败日志保留，scale=256 重跑通过。
CUDA 环境下 pytest 再验：15 passed in 6.20s。8 个核心模型已完成真实源数据 3-step 完整校准，正在串行真实 smoke。

- 2026-11-09T01:41:56.689086 smoke_core_weibo21/textcnn: exit 0; reports\queues\smoke_core_weibo21\0001.log

- 2026-11-09T01:42:09.579647 smoke_core_weibo21/bigru: exit 0; reports\queues\smoke_core_weibo21\0002.log

- 2026-11-09T01:42:23.081685 smoke_core_weibo21/plain_moe: exit 0; reports\queues\smoke_core_weibo21\0003.log

- 2026-11-09T01:42:36.113677 smoke_core_weibo21/eann_text: exit 0; reports\queues\smoke_core_weibo21\0004.log

- 2026-11-09T01:42:48.856510 smoke_core_weibo21/vrex: exit 0; reports\queues\smoke_core_weibo21\0005.log

- 2026-11-09T01:43:01.581186 smoke_core_weibo21/groupdro: exit 0; reports\queues\smoke_core_weibo21\0006.log

- 2026-11-09T01:43:15.311735 smoke_core_weibo21/cirm_fnd: exit 0; reports\queues\smoke_core_weibo21\0007.log

- 2026-11-09T01:43:35.930601 smoke_reference/mdfend: exit 0; reports\queues\smoke_reference\0000.log

P2/P3 通过：8 个核心 DG 模型全部完成真实预训练特征上的 20 步优化、源验证、best/last 保存及独立进程严格 reload。所有 run 均有在线 encoder 与缓存输出比较。目标域没有参与。正在执行 reference 和多阶段模型。

- 2026-11-09T01:43:59.037961 smoke_reference/m3fend: exit 0; reports\queues\smoke_reference\0001.log

- 2026-11-09T01:44:13.673256 smoke_recent_weibo21/dear: exit 0; reports\queues\smoke_recent_weibo21\0000.log

- 2026-11-09T01:44:20.199432 smoke_recent_weibo21/mermaid: exit 1; reports\queues\smoke_recent_weibo21\0001.log

- 2026-11-09T01:44:36.308908 smoke_cirm_ablations/cirm_fnd: exit 0; reports\queues\smoke_cirm_ablations\0000.log

- 2026-11-09T01:44:50.209035 smoke_cirm_ablations/cirm_fnd: exit 0; reports\queues\smoke_cirm_ablations\0001.log

- 2026-11-09T01:45:04.077732 smoke_cirm_ablations/cirm_fnd: exit 0; reports\queues\smoke_cirm_ablations\0002.log

- 2026-11-09T01:45:17.835145 smoke_cirm_ablations/cirm_fnd: exit 0; reports\queues\smoke_cirm_ablations\0003.log

P4 通过：MDFEND 与 M3FEND reference 真实 smoke/reload 均通过；M3FEND LNN weight 最大更新量 0.005350647，memory 随 checkpoint 恢复。
P5：DEAR 两阶段真实 smoke/reload 通过；MERMAID 已完成 8 个 base 专家，但 adapt 阶段因 base_0 与 base_0_0 键不一致失败。原因已定位，暂保留失败产物；先完成不受影响的 P6，再修复重跑。

- 2026-11-09T01:46:47.250657 pilot_weibo21/erm: exit 0; reports\queues\pilot_weibo21\0000.log

- 2026-11-09T01:47:17.896182 pilot_weibo21/plain_moe: exit 0; reports\queues\pilot_weibo21\0001.log

- 2026-11-09T01:47:52.128161 pilot_weibo21/cirm_fnd: exit 0; reports\queues\pilot_weibo21\0002.log

DEAR 真实完整训练与阶段边界独立进程续跑对照通过：6 步；参数最大差 0；逐步 batch 与 loss 一致。

MERMAID 真实完整训练与阶段边界独立进程续跑对照通过：198 步；参数最大差 0；逐步 batch 与 loss 一致。

## 科研代码整理（进行中）
用户要求补齐科研组织、逐公式注释、完整入口、逐模型参数及资源耗时说明。原代码 Git 基线 5a341da6d24607a30b82e37e97daf623135e561f；将保留已有 checkpoint，并做重构前后数值及独立加载核对。

科研整理进展：12模型×公式/参数/资源三类文档已生成，完整调用链与正文推理CLI已补齐。23个数值夹具/2488张量重构前后完全一致，18项测试通过，旧24个run独立恢复通过。新CIRM真实20步训练、DEAR/MERMAID完整阶段与断点对照、正文推理均通过；正在完成全部CLI帮助、正式队列dry-run和文档一致性检查。正式训练与目标评价仍未运行。

DEAR 真实完整训练与阶段边界独立进程续跑对照通过：6 步；参数最大差 0；逐步 batch 与 loss 一致。

MERMAID 真实完整训练与阶段边界独立进程续跑对照通过：198 步；参数最大差 0；逐步 batch 与 loss 一致。


## 真实代码模型框架图（2026-11-09 完成）

12个模型共19张矢量图、137个模块框，模块输入/输出形状、训练与推理分支、CIRM停止梯度和参数共享、DEAR/MERMAID完整训练阶段均有说明。提供每模型SVG/PNG/ARCHITECTURE.md、离线缩放图册docs/architecture/index.html及19页PDF output/pdf/model_architecture_atlas.pdf。CPU合成前向逐模块hook及阶段冻结集核验通过；图页排版、176个文档链接和19个图册选择/下载/缩放入口检查通过。源码、正式YAML和编码器配置hash保持不变，未占用CUDA。证据见docs/architecture/SHAPE_AUDIT.json、DELIVERY_CHECK.json、SOURCE_MANIFEST.json。


## 306 项队列配置核查（2026-11-09）

已核对冻结 campaign 的全部 306 个作业：36 项完整模型＋270 项中文消融/PlainMoE。排除仅标识字段后为 279 个不同配置组合；routing_consistency 与 no_specialization 对应的 27 对配置相同，不能作为独立条件或额外 seed 证据。现有队列、模型源码及配置未改动；详细计数、逐版本解释及原报告口径更正见 reports/cirm_full_20261109/QUEUE_CONTENTS_AUDIT.md。

## CIRM 完成后验收（2026-11-10）

北京时间2026-11-10 06:20:50完成306/306作业，0失败。完成后306份归档SHA256、重载与参数更新等证据全部通过，101个封存文件hash通过；12个命名组均值复算一致。27对重复配置的目标预测文件也全部一致，实际279个不同配置组合。中文完整模型Macro-F1 82.32±0.34，PlainMoE 81.78±0.29，平均差+0.54个百分点；去掉专门化为82.56±0.14，英文完整模型54.11±0.32。工程验收完成，不能据此宣称所有模块有效或优于全部基线。最终解读reports/cirm_full_20261109/FINAL_REVIEW.md；证据FINAL_ACCEPTANCE_AUDIT.json；无需继续执行当前队列。模型源码和冻结配置未修改。

## 实验原因诊断（2026-11-10）

已完成306项日志与9项英文预测分析、18项best checkpoint源验证只读前向（英文9项、中文9折seed2021），没有新训练或参数更新。英文不变分支领域宏准确率均值91.33%，中文80.81%；英文source-val mask均值0.9361、全程相对扰动约1.14%；GossipCop实际假比例22.30%而预测假82.98%；GossipCop/PolitiFact超过128 Token比例88.74%/84.28%；中文6/9项路由top1集中在同一专家的比例≥95%。PolitiFact去重后617条，与既定去重规则独立复算一致。现象与因果推断已区分，损失数值不能替代梯度分析；未按目标成绩调参。详见reports/cirm_full_20261109/CAUSE_ANALYSIS.md及三个配套JSON证据。

## 框架图可视化工具调研（2026-11-10）

已依据官方项目/文档完成draw.io、React Flow+ELK、Figma、torchview、Netron、PlotNeuralNet、TorchVista及辅助工具调研；给出论文三联图、交互展开图册、损失卡片/参数作用表和分模型阶段图建议。详情docs/architecture/VISUALIZATION_RESEARCH.md。此次为选型与画法建议，尚未安装候选工具或重绘正式图；旧图册和实验产物保留。

## CIRM 框架图原型 v2（2026-11-10，待用户评审）

已生成原生SVG、可编辑Draw.io XML、3600×2780 PNG及离线预览页，位置docs/architecture/prototype_v2/index.html。采用预测流程/干预机制/六项损失三联图；预览视觉检查已修正符号缺字，画布文字越界检查通过，Draw.io XML可解析。此为版式原型，交互展开与loss路径高亮未实现；旧图册、模型与实验保持不变。

## CIRM 交互图册与自动追踪（2026-11-10，已实现）

用户批准原型后，已实现 React Flow＋ELK 本地图册：预测/领域监督/干预机制分视图、独立专家展开、模块输入输出与真实叶子层形状、六项损失公式与实际autograd参数连接、总目标与预热说明、源码定位、SVG/Draw.io导出。入口START_MODEL_ATLAS.cmd，服务http://127.0.0.1:8876，维护说明docs/architecture/INTERACTIVE_GUIDE.md。

每秒追踪CIRM/common Python源码、formal.yaml及本地编码器配置；变更后独立CPU进程重新提取，不依赖聊天持续运行。数值尺寸/专家数量动态更新；新增文件或计算逻辑变化标记语义待核验；失败/过期/断线禁止导出。隔离.pyc，验证探针没有改变任何参数。当前是CIRM proposed_v1冻结编码器适配；其他模型保留原图册，未声称已接入自动语义图。

13项临时副本后端测试、13项Edge浏览器检查通过，含专家5→3自动重建、语义变更、新文件、形状错误、源码访问限制、六损失/导出/断线和窄屏，以及Windows端口独占。测试与截图reports/model_atlas/；本次没有训练、没有修改模型/实验配置/checkpoint或306项结果。页面显示当前formal.yaml模板，未自动绑定某个历史run。维度与连接检查不等于任意模型修改的科研正确性证明。

## 领域保留损失的直观计算视图（2026-11-10）

针对用户反馈“不熟悉PyTorch，仍看不懂损失在算什么”，为Ls新增默认教学视图：真实模型表示路径、领域概率条形图、可调概率与−ln曲线、4条假设样本的batch平均、配置权重与预热贡献，以及参数受影响的方向。所有数字明确标为教学假设，当前源域数/隐藏维度/权重从图册快照读取；新语义待核验时隐藏教学解释。结构图补充分开的领域分数与真实领域标签输入。其他五项损失暂未增加同类教学面板。

90组教学计算同时对照PyTorch FP64/FP32的逐样本CE、平均、加权和梯度通过（最大误差3.73e-7以内）；10项新界面检查及13项既有交互回归检查通过。证据reports/model_atlas/domain_lesson_math.json、domain_lesson_ui.json和domain-lesson*.png；源码scripts/check_domain_loss_lesson.py、tools/model-atlas/DomainLossLesson.jsx。无训练、无真实数据访问、无模型参数修改。

## 用户纠正可视化目标与运行时追踪验证（2026-11-10）

用户明确：需要原图中由实际代码自动生成的模块内部计算与数据流，能够逐层展开并随代码优化更新；一次性手写教学页面不满足需求。现版graph()的主要节点/边与LOSS_SPECS仍手工维护，自动形状检查不能等同于自动计算图生成。上一节教学视图仅为已有产物，不作为该需求的完成证据。

本轮只做技术核验，未再改页面、模型或训练配置。现有PyTorch 2.7.1+cu128下，CPU合成H[4,17,768]直接运行原始CIRM objective，TorchDispatch记录1493次算子调用（含日志/框架内部操作），均有项目源文件栈；donor函数46次，领域CE实际出现log_softmax和nll_loss_forward。模型参数不变。symbolic FX/default make_fx遇控制流/取标量错误；relaxed make_fx前向644节点但无stack_trace，完整objective遇Generator错误。export本次首先遇动态模块导入问题，不据此判定export普遍不可用。证据reports/model_atlas/trace_research/probe_results.json、dispatch_ops.json及probe_runtime.py。

建议改为运行时算子/张量记录作为事实来源，模块/函数/算子分层折叠，沿边检查数据来源与数值；现有ReactFlow画布可复用。Python标量/索引控制依赖、原地/别名版本、GRL反向、跨输入分支覆盖仍需工程补齐；一次记录不是全部分支证明。新增运算应自动显示可捕获事实，缺失的中文语义仅局部标注，不再整图隐藏。本轮为可行性验证和方案纠正，尚未完成新追踪器或交互集成。

补充实测：仅在探针进程中注册动态model模块后，torch.export前向成功（581节点，518带stack_trace，580带val），可作为纯张量子图来源。另一个“所有样本同域、无有效donor”的完整objective运行记录807次算子（对比有donor时1493），卷积25次而非50次，随机donor选择0次而非4次，验证了不同输入路径必须分别记录。正式模型未修改。

### 用户追加的可读性验收约束

真实计算图自动更新必须同时保持整体可读性，不能把源码/全部底层算子直接铺成另一种难读的大图。默认总览保留少量有意义的模块；展开进入当前模块的局部计算视图，保留上级路径和清楚的输入输出边界；更低层的张量整理/框架运算仅按需展开。采用“数据从哪里来、这一步怎么算、结果是什么”的统一呈现，中文操作名称为主，算子名和源码为核对信息。默认仅显示关键形状/参数，数值切片按需查看；同类专家和重复结构折叠，损失查看聚焦相关分支。分组后的每个节点必须能还原到捕获记录，不能为美观隐藏影响结果的条件、mask、停止梯度或GRL。验收同时检查代码变更自动反映、计算对应正确，以及无需阅读PyTorch源码即可辨认输入/计算/输出；不能仅以节点多或信息全作为交付成功。

## 运行时计算浏览器首版落地（2026-11-10）

新增atlas_runtime记录器，真实objective运算→张量版本/数值摘要→函数/模块/源码行分组→损失依赖筛选；接入新默认界面RuntimeExplorer，局部双击展开、面包屑、外部输入节点和上游数据追溯。默认每页最多8步，领域保留损失折叠为5步，损失内部直接显示实际LogSoftmax与NLL运算及真实领域标签。中文算子解释跨模型复用；旧参考图册保留。语义变化不再隐藏新记录，新增标量损失自动发现。

临时副本sum→amax和新增new_term测试通过；两配对场景、GRL实际反向探针、张量来源索引、源码未改检查通过。9项新浏览器检查及13项旧图册回归通过。新证据runtime_tests.json/runtime_ui_tests.json、runtime-overview.png/runtime-loss-detail.png；详细入口docs/architecture/INTERACTIVE_GUIDE.md。

范围限制明确：当前CPU合成输入、随机初始化下游参数，未加载checkpoint/真实源数据；只记录两个输入场景，Python控制/标量重建和复杂存储别名的依赖未完整建模，GRL为独立反向探针而非完整反向图，新视图尚无导出。捕获前后参数不变且总目标数值一致检查已加入。当前可用首版不等于全部数据重放/程序分支/反向图已完成。

## 内容分支领域信息抑制调研（2026-11-10）

已核对当前Hc/c、GRL梯度路径及既有18项源验证诊断，完成条件对抗、核分布对齐、共享/私有分解、INLP/LEACE/SPLINCE概念擦除、信息瓶颈、SelfReg、MixStyle与Fishr等代表性论文调研。推荐先验证源域类别条件GRL，再通过受控对照检验Token级适配器；MMD作为非对抗替代，线性擦除作为机制诊断。明确池化c与专家Hc约束范围差异、标签先验混淆、独立条件领域探针、英文仅2源域的内部留域限制，以及既有目标结果启发设计后的探索性边界。详见reports/cirm_full_20261109/DOMAIN_INVARIANCE_RESEARCH.md。此次没有训练新模型、没有修改模型/正式配置/原始结果。
