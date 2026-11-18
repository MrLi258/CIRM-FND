# Issue #3 归档收尾与下一会话接续：类别条件 MMD

## 2026-11-18 后续执行要求补充（优先于本文较早的接续步骤）

旧Issue #3已完成关闭，PR #4已归档合并；合并SHA为 `99b34a6d4ca3fdb36b8f9ba3453abb619527813d`。默认模型未晋升。下文科学背景及原收尾指令保留。

用户随后要求实验提速、训练在独立可见终端启动后即交还，待其观察完成再唤起Codex。新会话先读 [EXECUTION_POLICY.md](../../EXECUTION_POLICY.md) 与 [SESSION_PROMPTS.md](../../SESSION_PROMPTS.md)，按其中三段提示词处理；不再把第9节“连续进行”理解为助手必须在线监督训练到结束。

R1优先复用的前提仍是配方与资产匹配；允许在新任务的有限预检中选择更快的逻辑batch，必要时一次性预留匹配新R1，对照成本计入整轮耗时。旧B32结果保留，不能与大batch新方法混作纯损失比较。候选预算模板不是本次训练授权，MMD新Issue仍未创建。

记录日期：2026-11-18（Asia/Shanghai）。记录者：ChatGPT 研究评审者，代理转录用户指令并整理建议。

本文件随旧尝试的归档收尾提交，不是新实验的任务契约或训练许可。新研究 Issue 由用户切换到下一会话后处理；本文件不预占编号。PR 是否已合并、Issue 是否已关闭，以及最终提交，以 GitHub 实际状态及旧 Issue 的最新收尾回执为准。

## 1. 用户最新意图与本次处理边界

用户在本会话认可“类别条件 MMD 作为主要替换方案”，并询问既有 GRL 对照是否需重跑。已明确：已有匹配结果优先复用，不为凑齐对照编号默认重训。

用户随后原话：

> ok，按照你建议的安排先处理旧的Issue和PR
>
> 然后新的issue我想切换一个会话进行操作，请你也告诉我如果我切换一个会话窗口的情况下怎么进行后续操作

本次依据该收尾指令处理已验收旧尝试的归档合并、完成状态和后续导航。精确用户消息时分未核验，不补造；这段由代理转录，不冒充用户直接在 GitHub 发言。旧任务修订1中的“不自动合并”及研究评审中的“未授权合并”保留为当时历史；本次收尾处理依据是用户这条后续指令，而非代理评审自行授权。

本次不改变默认推荐，不新增模型训练、前向/反向实验、探针拟合或目标评价，不干预用户本地终端、工作树、队列、环境或权重。MMD 的方向认可不等于已批准一个尚未确定配置与预算的训练清单。

## 2. 必读入口与固定证据

仓库：https://github.com/MrLi258/CIRM-FND

先读根 AGENTS.md，及 docs/research_handoff 下的 README.md、COLLABORATION.md、DECISIONS.md、OPEN_QUESTIONS.md、TASK_TEMPLATE.md、RESULT_TEMPLATE.md。CURRENT_STATE.md、HANDOFF_CURRENT.md 是带证据时间的生成快照，必须结合本文件和最新决定阅读；本次网页端文档维护不伪造本机状态刷新。

| 身份 | 固定值 |
|---|---|
| 旧任务 | [Issue #3](https://github.com/MrLi258/CIRM-FND/issues/3)，实验任务修订1，attempt_id=issue-3 |
| 旧归档 PR | [PR #4](https://github.com/MrLi258/CIRM-FND/pull/4) |
| 原研究评审覆盖的 head | 70933389e2a4da39a58e8cfc381ec36aa8808218 |
| 原证据快照 | 173f30d34a2badfb033baf883913fc771f27cd6f |
| 实际训练源码 | c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0 |
| 原任务基准 main | c483208d46bef1f2e6d46e8f4fa29020b446d766 |
| 本次文档交付及合并 SHA | 提交/合并后写入 Issue #3 收尾回执；不能用它替换实际训练 SHA |

主要证据：

- [完整研究评审](https://github.com/MrLi258/CIRM-FND/pull/4#pullrequestreview-5950429609)
- [评审回执](https://github.com/MrLi258/CIRM-FND/issues/3#issuecomment-6968243381)
- [Codex 原最终回传](https://github.com/MrLi258/CIRM-FND/blob/173f30d34a2badfb033baf883913fc771f27cd6f/docs/research_handoff/rounds/20261117_issue-3_dual_conditional/response.md)
- [机制分析](https://github.com/MrLi258/CIRM-FND/blob/173f30d34a2badfb033baf883913fc771f27cd6f/reports/issue-3/mechanism_result_analysis.md)
- [运行清单](https://github.com/MrLi258/CIRM-FND/blob/173f30d34a2badfb033baf883913fc771f27cd6f/reports/issue-3/run_plan.json)
- [版本登记](https://github.com/MrLi258/CIRM-FND/blob/173f30d34a2badfb033baf883913fc771f27cd6f/CIRM-FND/variants/registry.yaml)
- [交付记录](https://github.com/MrLi258/CIRM-FND/blob/70933389e2a4da39a58e8cfc381ec36aa8808218/docs/research_handoff/rounds/20261117_issue-3_dual_conditional/delivery.md)

下一会话可按以上固定证据接手，不依赖聊天记忆、私有 Page 或其他会话附件。若连接器不能访问某材料，列明具体路径与问题，不假定已读。

## 3. 旧尝试已经回答到哪一步

Issue #3 只有两个因素：mask/独立双映射 × 无条件/类条件 GRL。A/B/C/D 均保留真假 BCE、领域相关分支监督和内容分支领域对抗；均关闭反事实、预测/路由一致性与专门化。领域对抗只作用于池化 c。

| 代号 | variant | 表示与对抗 |
|---|---|---|
| A | cirm_mask_uncond_v1 | mask + 无条件 GRL |
| B | cirm_dual_uncond_v1 | 双映射 + 无条件 GRL |
| C | cirm_mask_cond_v1 | mask + 类条件 GRL |
| D | cirm_dual_cond_v1 | 双映射 + 类条件 GRL |

中文 Weibo21 disasters、英文 En-3 covid，train/split seed2021，B32，共8项正式训练。源域选best；正文独立510-token窗口编码后拼接，微调编码器；BF16 encoder、FP32下游；不是全文无限全局注意力。

已发布评审结论：

- 固定8项实验与探索性归档验收通过，没有必须补算的本轮验收项。
- 中文 D 相对 A 的专家联合/融合表示条件领域可读性反升，不支持所检验机制。
- 英文满足预声明有限筛选，但领域信息仍可读；D 源验证的 expert2 平均权重99.996740%，所有top1相同，不证明五专家语义分工。
- 英文 D 的目标 Macro-F1 提高而 AUROC 下降，不是全面改善。
- 保留59个中文线性探针收敛警告、3个英文MLP触及100轮、单seed、源验证复用、dual容量增加、早停/辅助暴露及初始数值轨迹分歧等限制。
- 归档合格不等于机制全部成立；默认模型不晋升。原48小时预算余量不授权扩展新实验。
- 权重在原执行审计中为 retained_local、backed_up=false。本次只读取 GitHub，未重新核验本机资产是否仍在。

原始实验、预测、manifest、图表、归档标签及研究评审保留，不用后续结果覆盖。

## 4. 为什么 MMD 另开一个 Issue

MMD 改变核心约束；R3 还扩大约束位置，属于新的主要假设。旧任务第3.6节明确禁止该轮同时扩到 Hc/e/z，第10节限定固定清单。

一个新 Issue 覆盖本次有限候选的实现、检查、获授权诊断/训练、分析和归档；不按 implementation/training 或 R0/R2/R3 分开建单。新方法登记新 variant、父版本、attempt/run 身份，保留所有负结果。旧 Issue 完成不妨碍引用其中对照。

建议新标题：

> [研究尝试] CIRM 类别条件 MMD 替换 GRL：约束形式与判别路径覆盖验证

新 Issue 尚未创建；本文件不是给本地 Codex 的可执行训练指令。

## 5. 已讨论的候选设计（待新任务定稿）

研究任务保持纯正文、仅源域训练/选模的领域泛化；五专家面向跨领域通用真假判别，不是新闻领域专家。本轮先不同时改路由、专家结构或恢复旧辅助机制。

对样本 i，正文 x_i，真假 y_i∈{0,1}，源域 d_i。Hc_i 是内容序列，c_i=Pool(Hc_i)，u_i 是领域分支摘要；专家 e_ik=Expert_k(Hc_i)，k=1…5；g_i=Router(c_i)；z_i=Σ_k g_ik e_ik。定义 e_all_i 为五个专家输出按固定顺序拼接。

希望对被约束的表示 r 建立类内跨源域匹配：

~~~math
P(r | Y=y, D=d) ≈ P(r | Y=y, D=d')
~~~

仅用源训练真实 y/d 分组。I_(d,y)={i:d_i=d,y_i=y}，R_(d,y)={r_i:i∈I_(d,y)}。建议先要求两侧至少2个样本，构成有效源域对 P_y；Y_v 是有有效领域对的真假类别集合：

~~~math
A(r) = mean_(y in Y_v) mean_((d,d') in P_y)
       MMD_k^2(R_(d,y), R_(d',y))
~~~

对 V={v_p}_{p=1}^m、W={w_q}_{q=1}^n，建议采用带对角项的经验平方 MMD：

~~~math
MMD_k^2(V,W)
 = (1/m^2) Σ_(p,p') k(v_p,v_p')
 + (1/n^2) Σ_(q,q') k(w_q,w_q')
 - (2/(mn)) Σ_(p,q) k(v_p,w_q)
k(v,w) = exp(-||v-w||^2/(2σ^2))
~~~

不同表示的核尺度应由源训练表示确定；可预先规定多带宽平均，具体带宽、估计时机、权重与梯度尺度控制尚待任务定稿，不复制旧GRL系数当作等价强度。

候选位置：

~~~math
R2: L_align = A(c)
R3: L_align = [A(c) + A(e_all) + A(z)] / 3
L = L_cls + s(t) [0.1 L_s + λ_align L_align]
~~~

L_cls 为原真假 BCE；L_s 为领域分支监督；s(t) 沿用辅助预热；移除内容GRL项。MMD向表示、解耦器与微调编码器正常反传，不整路detach。R3不要求不同专家向量相等，而是匹配不同域中相同专家组的联合分布。它不保证全部Hc统计独立，也不保证专家能力分工。

## 6. R0–R3 的复用约定

| 条件 | 配置 | 后续处理 |
|---|---|---|
| R0 | 同一解耦器；仅真假BCE + L_s，无GRL/MMD | 检查历史是否严格匹配；否则属于新增配置。#3四格本身没有此条件。 |
| R1 | 同一解耦器；类别条件GRL，仅作用c | 优先复用#3匹配运行；不默认重训。 |
| R2 | 类别条件MMD，仅作用c | 新候选，隔离约束形式变化。 |
| R3 | 类别条件MMD，作用c/e_all/z | 新候选，隔离约束覆盖范围变化。 |

若新方案固定独立双映射，R1应选D；若固定mask，R1应选C。不可把B/A无条件GRL当作只更换损失的唯一严格对照。结构选择尚待新任务明确，不按旧目标最高分自动选择。

复用必须核验真实manifest：数据/split、正文/分窗、B32及采样、seed与公共初始化、precision/dropout、优化器/学习率/预热、预算和源选模规则。R1沿用旧run_id/执行SHA/预测/权重摘要，在新矩阵注明reused_from；不得伪造成新跑的结果。

补充统一诊断不等于重训CIRM，但表示提取和独立探针拟合也是计算，应列入新任务的明确诊断范围与预算。缺历史权重先报告实际缺口，不自动重训历史模型。后续候选从匹配的未训练初始化开始，不能只给新方法额外从旧best续训。

## 7. 核心风险与必须预先定稿的问题

1. 中文B32、8源域使每域约4条，再按真假分组可能极少。预先定义有效配对、缺失/零损失处理与覆盖率；不能静默增大batch或换采样后宣称纯损失比较。
2. 明确核带宽/表示尺度策略；测范数、方差、核值和分项梯度，防止仅靠缩放、核饱和或类别塌缩制造低MMD。不要让未对齐的分类路径绕过仅为损失使用的投影头。
3. 探针fit/tune/test协议、标准化、优化预算和收敛判据需明确。旧探针警告保留；若新诊断重新拟合，另存诊断版本，不覆盖444槽历史。
4. 同时验收类别条件领域可读性、真假信息保留、源验证和锁定目标上的F1/AUROC、路由集中与专家贡献。低MMD或低探针分数单独均不算成功。
5. 固定模块、训练配方、初始化与采样；不声称同seed逐bit相同或各变体早停/辅助累计暴露必然相同。
6. 明确数据折/seed、最大新训练数、smoke/探针范围、总时间/存储/恢复上限与停止条件。RTX5060Ti16GB、32GBRAM是用户此前提供的硬件；实际空闲资源由本地接手再核验。不要继承旧Issue未用完预算。
7. 这些目标域此前已被观察，后续属于探索；不能反复用目标调λ/带宽/阈值，不能把目标改名视为独立确认。
8. 单纯GRL换MMD是成熟技术适配，不提前宣称强模型创新或稳定优越。机制成立和默认晋升仍单独决定。

## 8. 文献依据与迁移边界

下列文献在当前会话已经阅读；下一会话引用精确公式/数值时仍可按原文核验。

- RDCM，IEEE TIFS 2024：源域间MMD的DG协议依据。原方法为多模态联合对齐，纯文本修改属于本项目适配。[作者全文](https://arxiv.org/html/2311.14315v1)，DOI 10.1109/TIFS.2023.3326368。
- CANMD，CIKM 2022：纯文本类别感知MMD依据。原方法是目标域适应，含伪标签/校准；本项目只借类别条件思想，不带入目标数据与校准。[作者全文](https://arxiv.org/html/2208.09578v4)，DOI 10.1145/3511808.3557263。
- ConDA-TTT，Pattern Recognition 2025：近期MMD删除消融补充。原为图文错配与目标适应/测试训练，不是纯文本DG。[正式作者机构全文](https://qmro.qmul.ac.uk/xmlui/bitstream/handle/123456789/109158/1-s2.0-S0031320325001906-main.pdf?sequence=2)，DOI 10.1016/j.patcog.2025.111530。不能混用旧ConDA-TTA前稿数值。
- DEAR，TACL 2025：冻结分类头后的显式混淆可作后续备选，不是本轮MMD同时必加项。[正式全文](https://aclanthology.org/2025.tacl-1.16.pdf)。

“源域间 + 类别条件 + CIRM判别路径覆盖”是本项目拟验证的组合适配，没有一篇原论文已证明该组合对CIRM有效。

## 9. 下一会话的建议步骤

1. 从本文件与旧Issue/PR的最新回执恢复状态，核对实际合并SHA；不把网页聊天记忆当唯一来源。
2. 阅读适用规则、旧评审、manifest与所需代码，选定同一解耦器和可复用R1。
3. 将第5–7节收敛为具体任务方案：数学/梯度/小批次边界、有限矩阵、预算、验收和停止条件。
4. 按用户在新会话的实际指令创建一个新Issue；未确定执行范围时保持proposed，不通过填写ready/approved字段制造授权。
5. 用户确认具体完整尝试后，在同一Issue忠实记录授权及task_revision。由用户在本地Codex用该Issue编号唤起执行；实现、检查、清单内训练与归档连续进行，不按阶段重复建单。
6. Codex使用独立worktree，核验本地资产、已执行运行和资源。GitHub链接/评论不会自动唤醒本机GPU。
7. 训练结果提交新PR和固定证据，网页版再进行研究评审；归档与默认晋升分开。

旧任务的原始文件保持历史状态；本次网页端没有本机最新资产，不运行刷新脚本，不修改生成快照时间或宣称实时进程状态。
