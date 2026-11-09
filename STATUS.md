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
