# Issue #3 frozen intake

Retrieved current task_revision 1, updated_at 2026-11-17T04:04:48Z. Source: https://github.com/MrLi258/CIRM-FND/issues/3

# 研究尝试：独立双分支表示 × 类条件领域对抗

## 0. 任务身份、授权和接手方式

~~~yaml
task_revision: 1
task_kind: research_attempt
attempt_id: issue-3
status: ready
current_stage: awaiting_local_codex_pickup
base_commit: c483208d46bef1f2e6d46e8f4fa29020b446d766
parent_variant: proposed_v1
candidate_variant: cirm_dual_cond_v1
workflow:
  - implementation
  - validation
  - source_only_training
  - diagnostics
  - locked_target_evaluation
  - analysis
  - archive
promotion: not_in_scope
merge_scope: open_pull_request_for_review
~~~

**这是 ChatGPT 研究评审者对用户已确认方案的代理转录，不是冒充用户直接发表的评论。**

- 用户确认来源：2026-11-17（Asia/Shanghai）的当前 CIRM-FND 研究会话；原话为：“ok，我认同这个方案，按照我们之前约定的和codex的交互规则，接下来应该怎么做”。
- 本次确认承接的是紧邻上一轮给出的完整有限方案：A/B/C/D 四格、中文灾难和英文 COVID 两折、train/split seed 2021、B32、最多 8 项正式 CIRM 训练、48 GPU 小时及 20 GiB 新增产物上限，包含实现、相关检查、独立探针拟合、训练、分析和全部版本归档。
- 记录者：ChatGPT；用户原消息精确时分未在本任务中核验，不补造。
- 本 Issue 把上述方案固化为可独立执行的任务契约。允许在列明范围内连续完成实现、CPU 检查、真实数据 smoke、8 项训练、源域诊断、统一目标评价、分析、提交分支和创建 PR，不按阶段重新申请同一授权。
- 用户没有要求当前网页会话立即启动 GPU。依协作规范，仍由用户把本 Issue 编号交给本地 Codex 接手；Issue ready 不表示已接手、已训练或已核验本机进程。
- 归档提交及 PR 属于本轮交付；**不自动合并 PR、不晋升 champion、不切换旧默认模型**。
- 本任务不扩展到其他基线，不等待全部基线完成；但也不终止、抢占或修改已有任务。GPU 忙时完成不受影响的实现与 CPU 工作，记录 waiting_for_resource。

必读固定基准文件：AGENTS.md；docs/research_handoff/README.md、COLLABORATION.md、CURRENT_STATE.md、DECISIONS.md、OPEN_QUESTIONS.md、TASK_TEMPLATE.md、RESULT_TEMPLATE.md；CIRM-FND/variants/README.md。均以本 Issue base_commit 定位，并检查 Issue 当前修订和最新讨论。

Codex 接手先回一条 RESULT_TEMPLATE 的接手回执：Issue/修订、授权范围、已读规则、base SHA、独立 worktree/分支、实际资源状态及时间、是否有同一任务执行者。建议分支 codex/issue-3-dual-conditional。不要在活跃实验工作树 pull、切分支、升级环境或改执行源码。

## 1. 研究问题与证据边界

本轮只回答两个问题：

1. 将逐 token 互补标量 mask 换成独立的内容/领域映射，能否减少专家实际可读取的领域信息，同时保留真假判别能力？
2. 在内容分支用真假类别条件化领域对抗，能否改善无条件对抗在类别—领域关联下的约束方式？

现有证据支持“内容表示仍有可读领域信息、辅助机制尚未稳定改善未见域”；不能直接支持“GRL 符号错误”“领域信息都是有害捷径”或“专家已学会逻辑推理”。本轮是检验候选修正，不预先保证分数提高。

专家仍是五个面向跨领域通用真假线索的专家，**不是五个新闻领域专家**。不按领域分配专家，不在没有功能验证时命名“矛盾专家/逻辑专家”。

设计参考与适用边界：

- [DEAR，TACL 2025](https://aclanthology.org/2025.tacl-1.16.pdf)：借鉴独立内容/环境表示分支的结构动机。本文使用 token 级映射，不照搬其文章级编码、混合或两阶段全套训练；独立映射本身不保证解耦。本轮不是 DEAR 发表结果复现。
- [CDAN，NeurIPS 2018](https://proceedings.neurips.cc/paper_files/paper/2018/file/ab88b15733f543179858600245108dd8-Paper.pdf)：借鉴乘性交互的条件判别器，不采用简单拼接。原论文是使用预测条件和无标签目标数据的领域适应；本轮只用源域真实 y，属于领域泛化设置下的改造，不使用目标训练数据、不宣称复现 CDAN。
- [Zhao et al.，ICML 2019](https://proceedings.mlr.press/v97/zhao19a.html)：类别分布变化下无条件不变性的潜在张力用于提出假设，不作为 CIRM 失败原因的证明。

既有资料：
- output/cirm_chatgpt_handoff_20261116/ 中完整报告、diagnostic_summary.json、implementation_audit.json、ft_source_sample_probe.json。
- reports/finetune_fulltext_20261113/completed_records_20261117/README.md。
- 其 finetune_fulltext_v1/000_weibo21_cirm_fnd_disasters_2021/run_manifest.json。
- 其 finetune_fulltext_v1/027_en3_cirm_fnd_covid_2021/run_manifest.json。
- 实际封存依赖 reports/dual_domain_20261112/runtime_source/。

以上路径相对仓库，设计基准固定为 c483208d46bef1f2e6d46e8f4fa29020b446d766。仓库中有历史 manifest 不等于本机历史 checkpoint 仍存在；接手时分别核验。旧进度快照不是进程存活证据。

## 2. 四个方法版本与八项运行

| 代号 | variant_id | 表示分支 | 内容领域对抗 |
|---|---|---|---|
| A | cirm_mask_uncond_v1 | 原互补标量 mask | 无条件 |
| B | cirm_dual_uncond_v1 | 独立双映射 | 无条件 |
| C | cirm_mask_cond_v1 | 原互补标量 mask | 类条件 |
| D | cirm_dual_cond_v1 | 独立双映射 | 类条件 |

四者统一保留 BCE、领域相关分支监督和内容分支领域对抗；**全部关闭旧反事实构造、路由一致性、预测一致性和专门化目标**。

A 对应原 disentangled_moe 的目标语义，**不是历史 full**。D 与旧 full 的差值不能单独归因于独立映射或条件化。四格用于分别看 B−A、C−A、D−B、D−C 及交互，按数据/目标域分别报告。

| run_id 后缀 | variant | 数据/协议 | 留出目标域 | train/split seed | 逻辑 batch |
|---|---|---|---|---|---|
| weibo21_disasters_A_s2021_r01 | A | weibo21 / weibo21_lodo_v1 | disasters | 2021 / 2021 | 32 |
| weibo21_disasters_B_s2021_r01 | B | 同上 | disasters | 2021 / 2021 | 32 |
| weibo21_disasters_C_s2021_r01 | C | 同上 | disasters | 2021 / 2021 | 32 |
| weibo21_disasters_D_s2021_r01 | D | 同上 | disasters | 2021 / 2021 | 32 |
| en3_covid_A_s2021_r01 | A | en3 / en3_m3fend_lodo_v1 | covid | 2021 / 2021 | 32 |
| en3_covid_B_s2021_r01 | B | 同上 | covid | 2021 / 2021 | 32 |
| en3_covid_C_s2021_r01 | C | 同上 | covid | 2021 / 2021 | 32 |
| en3_covid_D_s2021_r01 | D | 同上 | covid | 2021 / 2021 | 32 |

完整 run_id 以前缀 issue-3_ 连接上述后缀。parent_variant 均登记 proposed_v1，说明 A 是简化对照、B/C/D 的受控差异；保留全部四种方法。

固定执行顺序：中文 A→B→C→D，英文 A→B→C→D。先完成全部配置的实现/CPU 检查及各自 smoke，锁定计划后正式执行。允许为资源等待暂停，不按中间目标成绩改顺序或取消不喜欢的候选。

最多 8 个正式配置。只有完整 manifest 与本轮结构、执行语义、数据、B32、初始化、预算、选模均真正匹配的已有结果才可复用；不得拿旧 B256 消融或旧 full 充当 A。缺旧权重不触发额外历史模型重训。

这两个目标域已在前期分析中被观察，本轮是**探索性研究**；不能将其改名为独立确认集。

## 3. 精确模型规格

### 3.1 输入与符号

B=32 为逻辑 batch；L 为当前分组 padding 后长度；h=768；K=5；D_s 为本折源域数量（中文 8、英文 2）。

- H 的形状为 [B,L,768]，是现有全文分窗编码器输出。
- a 的形状为 [B,L]，有效 token 为 1、padding 为 0。a 在乘向量时扩展末维。
- n_i=Σ_t a_it 为第 i 篇文档有效 token 数。
- y_i∈{0,1}，0 真、1 假；d_i∈{0,…,D_s−1} 为源域 ID。
- 推理时真假主链只接受正文表示和有效掩码，不能依赖 y 或 d。

H 在进入下游前把无效 token 清零。特殊 token、窗口拼接、有效长度规则与现有全文编码器一致，不新改 tokenizer 口径。

### 3.2 A/C：原互补 mask

~~~math
M_it = a_it sigmoid(W_2 tanh(W_1 H_it + b_1) + b_2)
Hc_it = M_it H_it
Hs_it = (1 - M_it) H_it
~~~

原 mask 为 768→128→1，沿用原激活及初始化，不新增正则。由于 H 已清零，padding 不产生有效内容。

### 3.3 B/D：独立 token 双映射

~~~math
Hc_it = a_it ReLU(W_c H_it + b_c)
Hs_it = a_it ReLU(W_s H_it + b_s)
~~~

- 两个参数独立的 Linear(768,768)，后接 ReLU。
- 权重用面向 ReLU 的 Kaiming uniform，bias=0；B/D 复制同一组初始化。
- 在映射后再次按 a 清零，防止 bias 生成 padding 表示。
- 不新增 LayerNorm、额外 dropout、残差绕过、VIB、重构、正交或互信息损失。
- 不再要求 Hc+Hs=H，不生成假 mask 维持旧反事实 API。
- 双映射共 1,181,184 参数，原 mask 98,561，净增加 1,082,623。报告容量变化，不能把单纯分数提高直接写成解耦成功。

两类表示统一池化：

~~~math
c_i = (Σ_t a_it Hc_it) / n_i
u_i = (Σ_t a_it Hs_it) / n_i
~~~

c/u 均为 [B,768]；分母是有效 token 数，不是 mask 权重和。

### 3.4 保持的 MoE 主链

- 路由器：Linear(768,128)→ReLU→Linear(128,5)→softmax，读取 c_i，得到 g_i。
- 五个参数独立 TextCNN，全都读取 Hc；每个卷积宽度 1/2/3/5/10，每宽度 64 通道，ReLU+有效窗口最大池化+拼接，输出 e_ik∈R^320。
- 全部五专家实际计算，不改成 top-k 稀疏执行。
- z_i=Σ_k g_ik e_ik。
- 共享 Linear(320,1) 得 logit ℓ_i=wᵀz_i+b；p_i=sigmoid(ℓ_i)。
- 不增加专家标签、不更改专家功能目标或路由器输入，不把领域 ID 传入路由。

### 3.5 领域相关分支

保留独立领域头 G_s：Linear(768,128)→ReLU→Linear(128,D_s)，读取 u。其监督只要求 u 能读出领域，并不保证 u 只含领域信息。

### 3.6 条件/无条件内容领域头：严格按此实现

内容领域对抗的施加位置始终为 c。不能在本轮同时改到 Hc、e 或 z，否则形成未控制的第三个结构因素。

令 ρ_i=GRL(c_i)。GRL 前向恒等，反向对表示侧乘 −1。

内容领域头有两个第一仿射 A_j,b_j（j=0,1，各为 Linear(768,128)）和一个共享输出层 V,v（Linear(128,D_s)）：

~~~math
r_i = (1,0)                       # A/B，无条件
r_i = (1-y_i, y_i)                # C/D，类条件
q_i = ReLU(Σ_{j=0}^1 r_ij (A_j ρ_i + b_j))
o_i = V q_i + v
~~~

实现示意：

~~~python
reversed_c = grl(c)
h0 = domain_input_layers[0](reversed_c)
h1 = domain_input_layers[1](reversed_c)
if conditional:
    condition = F.one_hot(y, num_classes=2).to(c.dtype)
else:
    condition = c.new_tensor([1.0, 0.0]).expand(c.size(0), -1)
hidden = F.relu(
    condition[:, 0:1] * h0 + condition[:, 1:2] * h1
)
domain_logits = domain_output_layer(hidden)
~~~

初始化要求：
1. 两个第一仿射从同一个**未训练**原内容领域头的第一层复制权重和 bias。
2. 共享输出从同一未训练原头输出层复制。
3. A/B 固定用第 0 分支，C/D 按真实源训练标签选分支。
4. 初始函数必须匹配。四组参数容器一致，但不能声称有效表达能力完全相等。
5. 不实现成“两个完整领域头各算一个 CE 再取均值”，以免改变梯度尺度。
6. 不额外添加一套“共享第一层 bias+可训练常数条件列”，防止重复 bias 更新而破坏原头等价性。

这是类条件乘性交互的一种明确实现，不是 c 与 one-hot 的简单拼接。真实 y 只用于源训练辅助对抗，真假主链推理不需要真实标签。稀疏类别批次允许正常执行，未出现类别不能导致 NaN。

## 4. 损失、关闭项与梯度验收

~~~math
L_cls = mean_i BCEWithLogits(ℓ_i, y_i)
L_s   = mean_i CE(G_s(u_i), d_i)
L_a   = mean_i CE(o_i, d_i)
L     = L_cls + s(t) [0.1 L_s + 0.1 L_a]
~~~

s(t) 复用原实际训练规则：第一轮辅助系数 0，随后两轮升到 1。它不是学习率 warmup。GRL 系数为 1；领域 CE 以正号加入，不能再次取负或重复乘 0.1。

四组都不新增类别权重、不改源域内自然真假比例、不改采样策略。

**CF 必须真正关闭**：不抽 donor、不抽 α、不构造扰动、不二次前向；仅把其 loss 权重设零仍执行旧分支不合格。旧 route/pred consistency 与 specialization 都为零。独立映射+旧基于 mask 的反事实若同时被配置，直接报明确配置错误。

B/D 的直接梯度路径应为：

| 损失 | encoder | 内容映射 | 领域映射 | router | experts | 真伪头 | 领域相关头 | 内容领域头 |
|---|---|---|---|---|---|---|---|---|
| L_cls | 有 | 有 | 无 | 有 | 有 | 有 | 无 | 无 |
| L_s | 有 | 无 | 有 | 无 | 无 | 无 | 有 | 无 |
| L_a | 有，表示侧反转 | 有，反转 | 无 | 无 | 无 | 无 | 无 | 正常 |

A/C 的两项领域损失仍通过同一个 mask 更新；这是结构差异之一。共享 encoder 仍承受多项损失，所以独立映射不代表所有优化冲突消失。

类条件头在理想、充分优化判别器下针对给定 Y 后的额外领域可辨信息；有限 MLP/有限数据下是否达到，须靠独立探针检验，不能由公式直接宣称成功。

## 5. 固定训练配方与初始化配对

| 项目 | 本轮固定值 |
|---|---|
| 中文 encoder | hfl/chinese-roberta-wwm-ext；revision 5c58d0b8ec1d9014354d691c538661bf00bfdb44 |
| 英文 encoder | FacebookAI/roberta-base；revision e2da8e2f811d1448a5b465c236feacd80ffbac7b |
| encoder 状态 | 参与微调 |
| 长度 | 正文不截断，现有独立不重叠分窗后拼接；不是全文全局注意力 |
| 逻辑 batch | 32 |
| encoder 微批 token budget | 初始 2048 |
| 下游分组 token budget | 初始 4096，沿用有效窗口规则 |
| 精度 | CUDA BF16 encoder，FP32 下游 |
| dropout | 原 encoder train/eval 行为；不新增下游 dropout |
| lr | encoder 2e-5；其余 3e-4 |
| optimizer | 原 AdamW betas/eps/fused 与参数分组；wd=0.01，bias/一维参数不衰减 |
| clip | 全局梯度范数 1.0 |
| epoch / early stop | 最多 20；源验证连续 5 轮无改善 |
| scheduler | 无 |
| 采样 | 原源域均衡，域内保持自然真假比例 |
| split/train seed | 2021/2021 |
| checkpoint 选择 | 源验证各域 Macro-F1 等权均值；平局比较更低样本均值 BCE，再取更早权重 |
| 阈值 | 固定 0.5 |
| 超参搜索 | 无 |

沿用现有去重、冲突标签处理、split 和域 ID 映射；不恢复重复样本，不以目标集重新选阈值。

**相同 seed 不足以保证配对公平。** 先创建并保存未训练公共参数的初始化源：
- 同语言四组 encoder/router/五专家/真假头/领域相关头和内容领域头共享相同公共初始参数。
- A/C 共享 mask 初始参数；B/D 共享双映射初始参数。
- 模型初始化 RNG 与 sampler RNG 分开；模型构造后重置训练 RNG，记录状态/摘要。
- 预生成或可审计地记录相同逻辑批次样本顺序，长度分组不能改变逻辑批次成员。
- 不从前一轮训练过的 best 权重初始化候选。
- 保存初始化摘要、前若干批及完整采样顺序摘要；明确软件/算子非完全确定性的边界。

所有比较记录实际 epoch、optimizer steps、token 量、早停位置、吞吐和显存。各模型按同一选模规则停止，但不谎称实际训练更新数必然一致。

## 6. 实现布局与现有运行时陷阱

**在新 worktree 新增实现，保持旧训练包和封存运行源码原样。** 不能以更换 YAML 或根目录 model.py 作为已接入微调执行的证据。

已审查的旧运行时关键约束：
- finetune_fulltext/runtime.py 通过 reports/dual_domain_20261112/runtime_source 加载组件。
- finetune_fulltext/train.py 的构建及 loss 分发依赖旧路径；finetune_fulltext/heads.py 内独立实现了 CIRM 目标。
- 原 cirm_forward 只打包部分辅助张量，不直接返回 e/z；通用 PackedHead 堆叠所有 aux 对变长序列 Hc/Hs 不安全。
- 原 campaign 的 source_identity 会校验 finetune_fulltext 包与封存源码；直接修改会影响旧计划身份。
- 原完成清理可能移除未设置 retain_best 的 best；新 runner 不得照抄该删除策略。
- 原 evaluate_job 会进入目标评价，不能用它代替源域-only 诊断入口。

建议新文件：
- CIRM-FND/variants/<variant_id>/model.py、loss.py、configs/、METHOD.md。
- cirm_attempts/components.py：本轮共有双映射、内容领域头等。
- cirm_attempts/loader.py：显式按 variant 解析，返回真实 module.__file__ 和源码身份。
- cirm_attempts/adapter.py：变长文档逻辑批组装。
- cirm_attempts/plan.py、runner.py、diagnostics.py：固定计划、隔离训练/恢复/评价、源域诊断。
- tests/test_cirm_attempt.py。
- reports/issue-3/ 及适用的 docs/research_handoff/rounds/ 长说明。

允许复用经锁定的 encoder、bucket、sampler、metrics 公共代码；锁定实际来源，避免无意义整包复制。路径变化等普通实现选择可自主完成，但不能无声改变数学规格或数据协议。

显式区分 code_root（新 worktree）、asset_root（只读现有数据/预训练资产）、run_root（新输出）、archive_root（锁定旧依赖）。不要在相关模块已经 from ... import ROOT 后才 monkeypatch 全局 ROOT；资源绑定须发生在真实导入前或通过显式 adapter。不要复制一套大型数据和预训练权重。

统一接口：

~~~python
forward_from_hidden(h, attention_mask, return_aux=False)
# h [B,L,768], attention_mask [B,L]
ModelOutput(
    logits=...,  # [B]
    aux={
        "c": ...,  # [B,768]
        "u": ...,  # [B,768]
        "g": ...,  # [B,5]
        "e": ...,  # [B,5,320]
        "z": ...,  # [B,320]
    },
)
~~~

Hc/Hs 只在需要时按组取出诊断，不跨异长文档强行 stack。Documents 的 token 列表经分组 pad、前向，再按原逻辑样本顺序恢复；固定形状 c/u/g/e/z 堆叠后，**对整个逻辑 batch 计算一次损失**，不得按长度小组平均后再次无权平均。

正式训练前 commit 新代码，锁定 execution_code_ref 与依赖摘要。manifest 至少包括 attempt/variant/run/task_revision、实际导入路径、model/loss/shared/runner/encoder/归档依赖哈希、解析配置、数据与 split、encoder revision、初始化与 RNG、best/last 身份。HEAD 或候选目录名不能代替真实执行身份。

## 7. 必须通过的实现检查与 smoke

### 7.1 CPU 相关风险测试

使用小型合成 H 和有效掩码，验证：

1. 四组输出形状，B=1、单一 y 类别、极短文本、长度小于最大卷积宽度。
2. 右 padding 增加不改变有效输出；分组 padding/逐样本执行的恢复顺序正确。
3. ragged adapter 与等价 padded 路径的 logits、总 loss、相关梯度在预声明合理 FP32 容差内一致。
4. 给定相同 H，A 的有效前向/目标梯度与 legacy disentangled_moe 相符；比较对象不是旧 full，不要求 RNG 消耗与旧无效 CF 分支完全一致。
5. 双分支梯度表、GRL 表示侧反号与领域头正常方向；构造多组非退化输入，不能因一次 ReLU 零梯度误判。
6. 推理真假链不需要 y/d，不能通过 kwargs 或错误缓存泄漏标签。
7. 条件头共同初始化及无条件分支与原领域头初始函数一致。
8. 训练参数都恰好登记一次；优化器分组/lr/weight decay 与预期一致。
9. dual+旧 CF 明确拒绝；关闭项不消耗 donor/α RNG、不执行扰动路。
10. checkpoint 严格核对 variant/config/source 身份；错误版本加载拒绝。
11. 无有效组或单一类别不会 NaN；必要诊断记 unavailable，不伪造 0 分。

检查结论写 implementation_checks.json 和 gradient_checks.json，区分测试覆盖与未验证范围；通过 CPU 合成检查不等于正式训练成功。

### 7.2 真实数据 smoke

八项配置各最多 20 optimizer steps，使用本折固定 source_train ID，覆盖全部源域、真假标签、短文和跨 encoder 窗口的长文，不使用目标文本。正式训练前重置初始化和 RNG，不从 smoke 权重续训。

验收：路径/样本身份正确；forward/backward 有限；固定小批可以降低 BCE；参与训练模块有预期更新；显存和速度可记录；存储/重载后的源预测可核对；单 GPU 串行。局部普通 bug 修复可在原预算内复测，但不能把 smoke 当无限调参。

## 8. 独立源域诊断：与正式训练一样属于本次授权

只使用每项正式选定的 best checkpoint；不用最后 live 批代替。诊断的模型权重保持固定。

### 8.1 表示缓存与独立领域探针

缓存以下固定维度表示及样本 ID/y/d/长度：
- c、u。
- Hc 的 masked mean + masked max 拼接摘要。
- 每个 e_k，以及五专家输出拼接（1600 维）。
- z、g、每个专家经共享真假头得到的 logit、最终 logit。
- 不落盘整套全文 token H，控制存储。

probe 训练样本从 source_train 按 (d,y) 确定性抽样，每格最多 128 条；各方法使用相同 ID。source_train 子集再固定分成 probe_fit/probe_tune，不能在 source_val/target 拟合标准化。probe 最终检验使用 source_val，并逐组报告样本数。

领域探针：
- 固定线性分类器：对上述预声明表示分别评估；在真假类别内分别拟合/检验领域可辨认性，并报告全体诊断。
- 对 A/D 的 c、e 拼接、z 增加固定 input→128→ReLU→D_s 小 MLP 挑战，防止弱线性探针误导。
- 每个表示/条件最多一次固定线性拟合；上述 A/D 核心表示/条件最多一次固定 MLP 拟合。不要搜索模型宽度/层数/正则或对每个候选单独调参。
- 统一固定拟合配方与停止规则，在任何探针结果出现前写入 probe_protocol.json；可复用项目已有合适实现。神经探针最多 100 epoch，内部 probe_tune patience 10；线性优化最大迭代数预先固定。无超参网格。
- 按各有效源域召回率等权的 balanced accuracy 报告，附各域召回、每类/域 n、有效 D_s 和机会参考。缺少某一组记不可评估，不补 0 或当随机。
- 同时测真假任务是否保留；域探针下降但任务毁坏不算成功。
- source_val 曾参与 CIRM 选模，因此这是机制诊断，不能宣称全新的独立确认数据。

域头/探针高分说明该表示中有可读域信息；低分不能证明完全独立。条件探针用于避免把纯粹可由 y 解释的类别—域关联误记为额外领域残留。

### 8.2 专家与路由离线检查

源验证上，比较实际门控、等权混合、各单专家、top-1 以及可计算的移除专家诊断；记录 logit 绝对距离、误差重合、相关性、路由占比和任务指标。可算“逐样本最佳专家”的诊断上界，但明确它用真实标签，是潜在互补性的 oracle 分析，不是可部署路由器或正式模型成绩。

不因本轮路由熵/用量变化给专家贴语义名称。此阶段不新增能力标注数据、不引入 LLM 标注、不训练新专家。

## 9. 预声明支持/反驳判据与目标评估

本轮区分“实现完成”“机制证据”“性能结果”，不以提高分数作为任务完成条件。

探索性工程筛选门槛：D 相对 A，e 拼接或 z 的类条件领域探针域均衡准确率下降至少 3 个百分点，同时源验证域等权 Macro-F1 下降不超过 1 个百分点。按语言/折分别判断，并同时检查 MLP 挑战和任务保留。

此门槛不是理论保证或统计显著性阈值。若 A 的泄漏已接近机会水平，说明改进空间不足，记 inconclusive，不靠微小差异硬判。多表示结果全部报告，不只挑下降最大的那一项；明确“e 或 z”判据的探索筛选性质。

| 观测 | 允许的解释 |
|---|---|
| 任务改善且条件探针可辨信息减少，MLP 挑战也相容 | 对所测范围内的候选机制有支持，仍非因果识别或跨 seed 保证 |
| 分数升、探针不变 | 容量/优化等解释仍成立，不能宣称解耦成功 |
| 域信息下降但真假任务明显损失 | 抑制与任务保留存在冲突 |
| c 探针下降，e/z 仍高 | 池化约束可能未覆盖专家可读信息，下一轮候选问题，不立即扩结构 |
| B 优于 D 或 C 优于 D | 条件化或双映射未获预期支持，保留负结果，不预设 D 胜出 |
| 单 seed 小幅差异/判据互相矛盾 | 证据不足，正常归档 |

锁定八项配置、代码身份、best checkpoint、诊断协议后，再统一做一次目标评价。训练中不查看目标成绩来决定继续哪个候选、选择 epoch、调超参或阈值。若预算导致 partial，先锁定已完成集合和失败原因，再只评价该集合并明确缺失。

目标报告逐折给 Macro-F1、AUROC、Accuracy、真新闻误报率、假新闻召回率、预测为假比例；配对记录 source-val 结果及耗时/峰值显存/步数。不要合并中英文得到“总提升”；不与不同 B、冻结/长度/精度设置混成公平排行榜。

固定 checkpoint 的配对样本重采样可作为探索性误差描述，但不代表训练 seed 方差。单 seed 不宣称显著、稳定优越或成功掌握语义推理。本轮不自动扩种子/目标折以寻找正结果。

## 10. 资源、恢复与停止边界

- 正式 CIRM 配置上限：8；每项最多 20 epoch，patience 5。
- 各配置 smoke 最多 20 optimizer steps；固定小型 CPU 探针按第 8 节有限清单。
- 总 GPU 计算时间硬上限 **48 GPU 小时**，包含本轮 smoke、训练、GPU 表示提取/评价及恢复；不是预计耗时。单 GPU 串行，记录开始/结束/暂停与累计值。
- 新增本轮资产上限 **20 GiB**；保留既有 **25 GiB** 可用磁盘底线，并为原子保存留额外余量。
- 每项正式运行最多 **1 次同配置恢复/基础设施重试**，这是对上一轮“有限恢复”的保守落实；仍计入总时间/存储。记录恢复来源、retry_id、代码/配置身份。若需更多恢复或以代码修正后整套重训替代原正式集合，报告具体新增需求，不无限重启。
- best 权重全部本地保留、写位置/hash/retained_local；仅声明实际保留或备份状态。新任务 last/optimizer 可按明确策略只保留活动运行可恢复的一份，完成并核验 best 后清理本轮临时中间状态。绝不删除旧实验权重。
- OOM 先调整内部 encoder/downstream token budget，保持 B32、全文、BF16/FP32 等科学配置；保留变更身份与可比性说明，四格尽可能匹配实际执行方式。禁止静默截断、改 B 或精度。仍不可运行则归档阻塞。
- 输入资产/校验不符、关键实现检查不通过、资源忙、磁盘/时间触顶分别记录原因。实现/CPU 工作可继续；正式 GPU 工作不能抢占已有作业或越预算。
- 完成矩阵、达到预算或得到明确不可行证据即停止本轮。负结果、partial、blocked 都如实留档。扩大候选/seed/折/数据/核心损失、改变协议或默认模型属于新增范围。

## 11. 归档、PR 和交付物

按顺序完成：证据/环境核验 → 隔离实现 → CPU 检查 → 八配置 smoke → 锁定初始化/计划 → 源域选模训练 → best 重载和机制诊断 → 集中目标评价 → 全版本归档 → PR 与远端回读。

至少交付：

~~~text
CIRM-FND/variants/<四个 variant_id>/METHOD.md
CIRM-FND/variants/<四个 variant_id>/model.py
CIRM-FND/variants/<四个 variant_id>/loss.py
CIRM-FND/variants/<四个 variant_id>/configs/
cirm_attempts/...
tests/test_cirm_attempt.py
reports/issue-3/implementation_checks.json
reports/issue-3/gradient_checks.json
reports/issue-3/initialization_manifest.json
reports/issue-3/run_plan.json
reports/issue-3/<run_id>/run_manifest.json
reports/issue-3/paired_results.csv
reports/issue-3/probe_protocol.json
reports/issue-3/probe_results.csv
reports/issue-3/expert_diagnostics.csv
reports/issue-3/mechanism_review.md
~~~

路径可作不改变职责的局部整理，但回执必须给真实路径与完整 SHA。预测文件按现有数据分享规则：允许的 ID/标签/分数/域等可审计字段，原始新闻正文、预训练权重、checkpoint 不上传 GitHub。数据/权重保留与代码归档分开记录。

更新 variants/registry.yaml，保存四种结构、parent、Issue、执行代码、实际依赖、配置、全部运行/失败/负结果、best 位置/hash。创建并核验按项目规则不移动的架构标签（每个方法实现修订），不把技术上可变的 tag 说成已受平台保护。不要覆盖 proposed_v1。

在正常任务分支提交实现、方法说明和证据，创建一个关联本 Issue 的主要 PR；审查后再决定合并。champion.yaml 和旧默认执行入口保持原样。

在本地有实际证据时按规则维护 DECISIONS/OPEN_QUESTIONS/JOURNAL 与生成交接；不得仅改 CURRENT_STATE 时间制造新进度。将用户本次确认与本任务链接写入已接受决定，旧历史授权/快照不回溯改写。

本轮完成后使用 RESULT_TEMPLATE 回传：
- 实际完成与未完成、预算/恢复、真实命令、run ID；
- execution_code_ref、evidence_snapshot_commit、PR head、delivery_commit；
- 实际读回的路径与验证结果；
- 四格比较、机制支持/反驳/不足、容量/单 seed/探索性质等边界；
- 四种方法及失败归档、权重资产状态；
- 默认模型未变；新的研究建议保持 proposed，不自动执行。

## 12. 验收清单

- [ ] 已读规则、核对授权和 base SHA，在独立 worktree 接手；旧运行未受影响。
- [ ] 四格结构与损失符合规格，A 不是旧 full，CF 真正关闭。
- [ ] 初始化/采样配对和真实导入源码身份可核查。
- [ ] 相关 CPU/梯度测试及真实数据 smoke 有实际证据。
- [ ] 八项正式配置在预算内完成，或逐项诚实列明未执行/失败/阻塞；无隐藏重跑、扩 seed/折。
- [ ] source-only checkpoint 选择和统一目标评估口径保持一致。
- [ ] best 的独立条件领域探针、任务保留、专家诊断按冻结协议执行。
- [ ] 分开报告实现、机制和性能结论，不夸大单 seed 或低探针分数。
- [ ] 四种方法、负结果和失败都有完整执行来源、登记及资产状态。
- [ ] PR 和证据已推送并逐项远端读回；Issue 留最终交付回执。
- [ ] 默认模型未晋升、未自动合并；后续建议不变成新训练。
