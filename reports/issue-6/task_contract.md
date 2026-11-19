# 研究任务契约：CIRM 类别条件 MMD 替换 GRL

## 0. 身份、用户授权与网页端交付边界

~~~yaml
task_revision: 1
task_kind: research_attempt
attempt_id: issue-6
status: ready
current_stage: awaiting_local_codex_pickup
base_commit: c88f7bf306ea63ae93adf4cf850f369a8cf957d9
parent_variant: cirm_dual_cond_v1
execution_mode: launch_and_handoff
workflow: [implementation, validation, performance_preflight, source_only_training, diagnostics, locked_target_evaluation, analysis, archive]
allowed_actions: [implement_specified_methods, run_relevant_checks, finite_source_only_preflight, train_listed_configurations, fit_predeclared_probes, analyze_results, archive_all_versions, open_and_update_research_pr]
merge_scope: not_authorized
promotion: not_in_scope
remaining_scope_decisions: []
execution_code_ref: null
~~~ 

授权来自用户在本次网页研究会话的直接指令，日期为2026-11-18（Asia/Shanghai，精确消息时分未知）；本文件由ChatGPT代理转录并定稿，不冒充用户直接在GitHub发言。用户明确要求：

> 请以该固定版本第3节的完整指令作为本次任务要求，按第2节的有限预算包定稿并创建一个新的研究 Issue。
>
> 我授权这次有限尝试覆盖实现、必要检查、吞吐预检、指定训练、预声明诊断、分析和全版本归档。
>
> 常规实现选择和一套有依据的初始超参数请自主定稿，写明数学定义、梯度路径、固定条件、运行清单和验收判据，不逐项重复请示。
>
> 网页端先完成新Issue及任务契约，我再用实际Issue编号唤起本地Codex执行。

固定要求来源为 [SESSION_PROMPTS.md，第2–3节](https://github.com/MrLi258/CIRM-FND/blob/c88f7bf306ea63ae93adf4cf850f369a8cf957d9/docs/research_handoff/SESSION_PROMPTS.md)。本次实际用户指令使其中有限范围生效；过去保存、发布或阅读模板不构成历史训练授权。用户最新直接指令与本契约数字优先，未来模板变化不能扩大本次范围。

网页端只完成研究定稿、Issue和版本化契约交付。没有访问本机GPU、检查当前本机权重/进程、启动训练或刷新本机生成快照。状态ready仅表示任务边界足够明确；由用户以本Issue编号唤起本地Codex执行。一次Issue覆盖完整尝试，后续阶段无需重复授权；首次启动后按第9节交还，后续仍须用户再次唤起。

## 1. 必读规则、旧轮身份和主要问题

接手时读取最新AGENTS.md、docs/research_handoff/README.md、COLLABORATION.md、EXECUTION_POLICY.md、TASK_TEMPLATE.md、RESULT_TEMPLATE.md、DECISIONS.md、OPEN_QUESTIONS.md、SESSION_PROMPTS.md，以及CURRENT_STATE.md、HANDOFF_CURRENT.md、BACKGROUND.md、rounds/20261118_issue-3_closeout/NEXT_SESSION.md、CIRM-FND/variants/README.md和GIT_BACKUP.md。核对本Issue当前修订及最新评论。定稿时这些最新规则的完整main SHA为 **c88f7bf306ea63ae93adf4cf850f369a8cf957d9**，协作规范v0.3、执行约定v1.0；与用户指定模板没有数字差异。

| 旧轮身份 | 固定值或事实 |
|---|---|
| 旧Issue / PR | #3已closed/completed；#4已merged，不重开、不扩入旧八项 |
| 旧归档合并SHA | 99b34a6d4ca3fdb36b8f9ba3453abb619527813d |
| 原科学评审head | 70933389e2a4da39a58e8cfc381ec36aa8808218 |
| 原证据快照 | 173f30d34a2badfb033baf883913fc771f27cd6f |
| 旧实际训练源码 | c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0；还须核对manifest实际导入和源码哈希 |
| 新执行身份 | 本地实现完成后另行锁定完整SHA、导入文件/封存依赖、解析配置和哈希；不以网页契约提交代替 |

主要假设只有两项：同一独立双映射和公共训练配方下，以类别条件MMD替代仅作用c的条件GRL，是否减少额外可读领域信息并保留真假能力；在固定对齐总权重下将约束覆盖到c/e_all/z，是否改善专家联合和融合表示的测量。R0作为无内容对齐参照。

选择独立双映射是延续旧D的约束问题，不按旧目标域最高分挑结构。五专家面向跨领域通用真假线索，不按新闻领域分配、不预命名语义能力。不同时改路由、专家、反事实或其他机制，不增加研究核心问题。

证据入口均固定到原证据SHA：reports/issue-3/run_plan.json、probe_protocol.json、mechanism_result_analysis.md、两个D的run_manifest.json，以及docs/research_handoff/rounds/20261117_issue-3_dual_conditional/response.md。原评审见 [PR #4研究评审](https://github.com/MrLi258/CIRM-FND/pull/4#pullrequestreview-5950429609)。

## 2. 完整冻结的有限预算包

以下为上限，不要求耗尽，不继承旧Issue余额。

| 项目 | 本次冻结范围／上限 |
|---|---|
| 研究对象 | 仅CIRM，一个旧D独立双映射解耦器 |
| 比较组 | R0无内容对齐；R1类别条件GRL于c；R2类别条件MMD于c；R3类别条件MMD于c/e_all/z；共同保留BCE和L_s |
| 数据与随机性 | Weibo21 disasters、En-3 covid两折；train/split seed2021；纯正文、源域训练选模；不启动其他基线、seed或折 |
| 正式新训练 | 最多8个科学配置槽：R0/R2/R3各两折共6项，另最多两项匹配R1；严格可比已有结果优先复用 |
| 性能预检 | 每折最多8候选且累计20分钟GPU阶段时间，先触上限即停；B候选32/64/128/256；每候选最多3预热+10计时优化步 |
| 正式前smoke | 每个待训练科学配置合计最多20真实源数据优化步，全部计预算；试跑权重不进入正式初始化 |
| 正式训练 | 每项最多20epoch；源验证patience5；公共学习率/预热/采样等按第5节锁定 |
| 恢复 | 每正式槽最多1次相同科学配置恢复；不重置20epoch、patience或总预算；OOM仅按预定执行微批降额；恢复失败/耗尽默认停止整个队列 |
| 全部GPU阶段 | 累计最多48小时，包括预检、校准、smoke、训练、源验证、保存、恢复、表示提取及评价；其中至少4小时保留给再次唤起后的GPU后处理 |
| 独立探针 | 用户上限512个拟合槽位、累计CPU阶段8小时；本契约具体锁定480槽，剩余32不启用，不作补拟合/搜索 |
| 存储 | 本轮新增资产峰值最多20GiB；空闲底线25GiB并另留原子保存余量；保护已有数据/权重/工作树/队列 |
| 并发 | 默认单GPU串行；只能在同一预检候选和时间预算内比较最多2个本轮新作业的联合吞吐，确有收益且长文压力通过才可采用 |
| 阶段边界 | 首次实现/检查/预检/离线准备后启动并交还；离线队列仅训练、源验证、早停与保存/检查点验收；独立诊断、目标评价、分析、归档留再次唤起 |
| 合并／默认 | 建立并更新本轮研究PR；不自动合并、不晋升champion、不切换默认入口 |

GPU预算按现有闭合阶段的worker墙时之和保守计费，阶段内CPU/IO等待也计；并发同时报告设备墙时和worker时长总和，不能以设备墙时替代预算。独立CPU探针阶段单独关闭/开始账本；若仍包在GPU阶段内，两类适用预算均照计，不通过改阶段名漏计。

实施上限：实现前置GPU、预检/校准/smoke、正式训练及恢复合计不超过44小时；预留的4小时不自动转为训练。44小时优化阶段与48小时GPU总额的全局截止各至少提前15分钟、且不短于最近实测完整best/last原子保存时间进入正常退出；20分钟预检、5分钟校准和单fit截止使用各自上限内的收尾余量，不额外增加额度。探针最多7小时拟合上界加1小时CPU读取/标准化/审计/汇总/正常退出，总计仍8小时。CPU拟合默认串行、每fit最多4线程；CPU阶段按墙时计，并发若实施也按worker和计。

## 3. 四组、运行清单与复用门槛

| 组 | variant_id | 内容对齐 | parent_variant |
|---|---|---|---|
| R0 | cirm_dual_noalign_v1 | 无GRL/MMD | cirm_dual_cond_v1 |
| R1 | cirm_dual_cond_v1 | 旧D条件GRL，仅c | 保留历史proposed_v1谱系 |
| R2 | cirm_dual_cmmd_c_v1 | A(c) | cirm_dual_cond_v1 |
| R3 | cirm_dual_cmmd_cez_v1 | [A(c)+A(e_all)+A(z)]/3 | cirm_dual_cmmd_c_v1 |

R1若新跑，只新增配置/run身份，不假造新架构；R0/R2/R3分别保留方法版本。R3相对R2既扩大位置，也把c项权重降为原来的1/3，结论必须称“固定总权重下覆盖与权重重分配”，不能称c强度不变的纯位置增量。

完整新run_id为issue-6_加下列后缀，首轮r01；恢复另记retry_id=1及父run，不占新的科学配置槽，但消耗相同总预算。

| 顺序 | run后缀 | 协议/目标域 | train/split seed | 新跑上限/条件 |
|---|---|---|---|---|
| 1 | weibo21_disasters_R0_s2021_r01 | weibo21_lodo_v1 / disasters | 2021/2021 | ≤1；先查严格可比R0 |
| 2 | weibo21_disasters_R1_s2021_r01 | 同上 | 同上 | ≤1；仅本折需匹配R1时 |
| 3 | weibo21_disasters_R2_s2021_r01 | 同上 | 同上 | ≤1 |
| 4 | weibo21_disasters_R3_s2021_r01 | 同上 | 同上 | ≤1 |
| 5 | en3_covid_R0_s2021_r01 | en3_m3fend_lodo_v1 / covid | 2021/2021 | ≤1；先查严格可比R0 |
| 6 | en3_covid_R1_s2021_r01 | 同上 | 同上 | ≤1；仅本折需匹配R1时 |
| 7 | en3_covid_R2_s2021_r01 | 同上 | 同上 | ≤1 |
| 8 | en3_covid_R3_s2021_r01 | 同上 | 同上 | ≤1 |

复用行从新训练队列跳过，保留在完整比较矩阵中。未复用R0时，新训练数为6+需补R1的折数（0/1/2），即6/7/8；严格可比R0若存在还可减少，不能把节省槽位转用其他研究。固定顺序不得按源分数或目标成绩挑选继续项。

**R1候选复用身份：**

| 折 | reused_from | 原best SHA-256 |
|---|---|---|
| Weibo21 disasters | issue-3_weibo21_disasters_D_s2021_r01 | 6728a3570b61b6f064f780f93d95bf99ed4270c33571087dc59fef2698a2fab3 |
| En-3 covid | issue-3_en3_covid_D_s2021_r01 | 2867171d71111bd1d4db47630132baa2de1d5a1c8b8e267f63cde3c456228ca4 |

二者实际执行SHA均为c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0；manifest固定于原证据快照的reports/issue-3/<run_id>/run_manifest.json。历史记录为retained_local、backed_up=false，本地当前存在性尚未核验。旧#3没有R0，旧A/B无条件GRL不是R0也不是严格R1。

每折B32且科学配方、公共初始化、split/样本顺序、实际源码语义、precision/dropout、优化和源选模匹配，且best可按哈希加载时，优先复用旧R1。更大B、公共配方实质变化或必要旧资产缺失，使用该折预留R1槽；旧结果保留为历史。仅“B32相同”不足以通过。等价执行变化可能改变dropout RNG和浮点顺序，须披露；不能证实可比时补匹配R1，不把旧结果强行充作严格对照。

## 4. 数学定义、核与梯度契约

### 4.1 固定主链

正文x_i，真实标签y_i∈{0,1}（0真/1假），源域d_i。源域数中文8、英文2。H∈R^(B×L×768)，a为有效token掩码。

~~~math
Hc_it = a_it ReLU(Wc H_it + bc)
Hs_it = a_it ReLU(Ws H_it + bs)
c_i = sum_t(a_it Hc_it) / sum_t a_it
u_i = sum_t(a_it Hs_it) / sum_t a_it
e_ik = Expert_k(Hc_i), k=0,...,4
e_all_i = concat(e_i0,...,e_i4)
g_i = softmax(Router(c_i))
z_i = sum_k g_ik e_ik
logit_i = w^T z_i + b
~~~

双映射均Linear(768,768)+ReLU，独立参数、Kaiming uniform(ReLU)、bias0，映射前后清零padding。router=768→128→5，ReLU；5个独立TextCNN，卷积宽度1/2/3/5/10、每宽64通道、有效窗口max pooling，各320维；e_all为1600维，z为320维，分类头Linear(320,1)。领域相关头Gs=768→128→D_s、ReLU，读取u。所有五专家实际执行。没有新LayerNorm、残差、投影头、dropout、正交/重构/互信息正则。

### 4.2 有效组与平方MMD

只用当前完整逻辑批的真实source_train标签/域分组。I_(d,y)={i:d_i=d,y_i=y}，n_(d,y)=|I_(d,y)|。n按已锁定sampler产生的样本位置计；同时记录unique ID数及重复率。有效组还须至少有两个不同sample ID，避免重复同一记录冒充两个样本。P_y={(d,d'):d<d',两组n≥2且各有≥2个不同ID}；Y_v={y:|P_y|>0}。

~~~math
MMD_b^2(V,W)
 = sum_(p,p') k(v_p,v_p') / m^2
 + sum_(q,q') k(w_q,w_q') / n^2
 - 2 sum_(p,q) k(v_p,w_q) / (m n)

A(r) = mean_(y in Y_v) mean_((d,d') in P_y)
       MMD_b^2(r[I_(d,y)], r[I_(d',y)])
~~~

带对角项、有偏的经验平方估计，不改为无偏U统计或线性近似。域对等权、再有效真假类别等权，不能按大组样本数加权。缺组只跳过该对/类别；全无有效对时返回与r相连的可微零值（0*r.sum()），累计缺组/零步计数；不回退为无条件对齐、不补目标/伪标签、不改变采样、不跨步引入memory bank。不额外使不同专家彼此相等。

核距离/求和用FP32。平方距离仅对浮点负残差clamp_min(0)；MMD原始值记录，若位于[-1e-6,0)可截到0；小于-1e-6或非有限视为实现/数值失败，保存并停止。必要的小型参考实现可用FP64核对，但正式精度不变。

### 4.3 唯一初始核尺度与权重，无搜索

每折先在共同未训练D初始化上校准一次：source_train每(d,y)按sha256("2021|mmd-calibration|"+sample_id)升序最多16个不同ID，中文总≤256、英文总≤64；以eval/no_grad完整正文一次提取c/e_all/z。先检查全部校准表示与全部距离有限，不得过滤NaN/Inf后继续。每表示r的q_r取这些向量全部非对角、严格正平方欧氏距离的中位数；保存正/零距离比例及分位数。

~~~math
alphas = {0.25, 0.5, 1, 2, 4}
sigma_(r,alpha)^2 = alpha * q_r
k_r(v,w) = (1/5) sum_alpha exp(-||v-w||^2 / (2 alpha q_r))
lambda_align = 0.1
~~~

q_r冻结为常数，R2/R3用同一折同一尺度；不按训练/验证/目标结果重估，不做只供损失用的逐样本归一化或可学习投影。q_r≤1e-12、没有正距离或非有限则校准失败，不换核/补样本继续。校准每折最多5分钟，**计入本折20分钟预检与总48小时，未额外增加预检时间**；一次校准不是额外训练，也不产生可用的训练权重。保存ID、初始化hash、q、五尺度和实现hash；正式前重置全部训练状态。

λ=.1为本轮单一工程初值：五核均值在[0,1]，每A在[0,2]，三处平均仍在[0,2]，满预热后对齐标量贡献至多.2；以随机二分类BCE约.693作量级参照。此理由不保证梯度大小，也不声称与GRL的.1等强或是论文已验证的CIRM最佳参数。若效果弱/损害任务，按预声明结果归档，不自动调λ/带宽。

### 4.4 损失和辅助预热

~~~math
L_cls = mean_i BCEWithLogits(logit_i,y_i)
L_s = mean_i CE(Gs(u_i),d_i)

R0: L = L_cls + s(t) * 0.1 L_s
R1: L = L_cls + s(t) * [0.1 L_s + 0.1 L_adv]
R2: L = L_cls + s(t) * [0.1 L_s + 0.1 A(c)]
R3: L = L_cls + s(t) * [0.1 L_s + 0.1 (A(c)+A(e_all)+A(z))/3]

S = ceil(N_source_train / B)
s(t) = min(1,max(0,(t-S)/(2*S))), t = 1,2,...
~~~

第一轮辅助系数为0，随后两轮线性升到1；t等于旧0基index+1，第S次更新系数0、第S+1次为1/(2S)、第3S次为1。沿用旧实际函数，不是学习率warmup。新B改变S和实际优化器更新数，须报告样本/token暴露、best/last步、辅助累计暴露，不能宣称固定epoch等于同等更新数。

R1条件GRL严格沿旧D：ρ=GRL(c)，GRL前向恒等、表示侧反向乘-1；q=ReLU((1-y)(A0ρ+b0)+y(A1ρ+b1))，共享输出Vq+v计算正CE。两第一仿射由同一未训练原头复制，输出共享；不把正CE再取负，不双乘.1。R0/R2/R3不执行内容域头或GRL；保留惰性兼容参数时不得产生额外loss/forward/优化更新。

| 单独损失 | 直接接受梯度的模块 | 无该损失直接梯度的模块 |
|---|---|---|
| L_cls | 真假头、router、全部experts、内容映射、encoder | 领域映射、Gs、内容域头 |
| L_s | Gs、领域映射、encoder | 内容映射、router、experts、真假头 |
| R1 L_adv | 内容域头正常梯度；c/内容映射/encoder反转梯度 | 领域映射、Gs、router、experts、真假头 |
| A(c) | 内容映射、encoder | router、experts、真假头、领域映射、Gs |
| A(e_all) | 全部experts、内容映射、encoder | router、真假头、领域映射、Gs |
| A(z) | router及全部experts、内容映射、encoder | 真假头、领域映射、Gs |

共享encoder更新间接影响其他分支不等于有直接梯度。MMD不经GRL、不整路detach；真假y/d仅训练辅助/诊断分组使用，不进入正式推理主链。

编码器/下游可微批执行，但收集完整逻辑批可微c/e_all/z后**一次计算完整MMD**。独立微批MMD平均的梯度累积不等价，不得冒充大B。重计算/表示梯度缓存仅在损失与参数梯度等价检查通过、dropout/RNG处理可审计后采用。BCE和L_s按真实样本数归一化。CF必须完全不执行donor/alpha/扰动/二次前向，旧route/pred一致性和specialization关闭。

## 5. 固定训练条件与初始化

| 项目 | 锁定值 |
|---|---|
| 中文encoder | hfl/chinese-roberta-wwm-ext @ 5c58d0b8ec1d9014354d691c538661bf00bfdb44 |
| 英文encoder | FacebookAI/roberta-base @ e2da8e2f811d1448a5b465c236feacd80ffbac7b |
| encoder/长度 | 参与微调；纯正文不截断，独立不重叠最多510正文token窗口编码后拼接；不是全文无限全局注意力 |
| precision/dropout | CUDA BF16 encoder、FP32下游/核；encoder train_on/eval_off，原TF32/算子设置锁定；不以换精度/关dropout提速 |
| 优化器 | AdamW betas(.9,.999)、eps1e-8、fused=True；encoder lr2e-5，其余3e-4；wd.01，bias/一维参数不衰减；global clip1；无LR scheduler |
| 采样 | 旧BalancedSampler，仅源域均衡，域内自然真假比例；不改成(d,y)均衡；同折四组共享完整逻辑批成员/顺序 |
| 公共B | 每折在32/64/128/256实测后锁定，同折四组相同；不自动线性放大学习率 |
| 执行起点 | 旧encoder token budget2048、downstream4096；允许预算内优化微批/数据路径，最终记录实际值 |
| max epoch/patience | 20/5 |
| 选模 | 源验证各域Macro-F1等权均值最高；平局较低样本均值BCE；再平局更早权重 |
| 阈值/协议 | .5；旧去重/冲突标签处理、data_view、域ID、split哈希不变；目标不进入训练、供体、早停、阈值、调参或性能预检 |

共同未训练初始化按旧D的common/dual参数子集复制；模型初始化RNG、训练RNG和sampler RNG分离，模型构造后恢复/重置匹配训练RNG。正式从未训练初始化重启，不从旧best、预检、smoke或前一组权重继续。

| 折 | common tensor SHA-256 | dual tensor SHA-256 |
|---|---|---|
| Weibo21 | 6755290987972616b5b090fb22124e995239771e985b9a064b8ea1b41cc7960e | e292ea708d48b0e229356aaf5a8b1e4d8f1a383eea80d76a1af398765a114169 |
| En-3 | dd0a4d06b64c6a2ed194c6d6e55724a9d08899437f5bf791b7033fb2dfdb6d57 | 7938c2b7892828a448ee19202dba3a60399a2d0e10b964c4de6402282605258b |

原初始化文件缺失可按旧锁定make_initialization重建并核对tensor hash；不能只“设seed2021”便声称配对。若无法复建，记录实际共同初始化，并使用该折R1匹配槽，不能把旧R1认作严格配对。禁止给某组训练过的初始化；不为追分反复更换初始化。

B32旧采样npy SHA中文88c796cdb93ce6bef837049a894b5d05c9ec6bbe50645d32428575a5f7a24b94，英文7f21c756d64cb1b8d4e493a57549fb17a8aff76105362af4495c751fdcafedab；完整sample-ID顺序、输入排序hash见原run_plan。更大B用相同算法/seed预生成最多20epoch顺序并封存；长度打包只在既定逻辑批内操作，恢复原样本顺序。文件序列化与tensor/样本序列hash分别记录，不承诺CUDA逐bit轨迹一致。

## 6. 吞吐预检、公共配方锁定与实现检查

本地先核验实际设备/空闲资源及旧作业，不依赖历史截图；目标硬件历史记录为RTX5060Ti16GB、32GB RAM、Ryzen5 9600X。资源忙先完成不受影响的CPU工作，记录waiting_for_resource后交还，不抢占、不建立后台等待服务。

1. 每折候选登记具体B、encoder/下游token预算、checkpoint重计算策略、数据加载workers/prefetch及并发形态。改变执行配方即新候选，OOM/失败也占候选/时间；并发联合测试中每个worker配置均计候选，最多2个新作业，worker耗时相加计预算。
2. 预检优先用最重R3，显式覆盖s=1的完整辅助计算，不能只计第一轮s=0快路径；预生成仅用于性能预检的共同source_train样本ID流，普通/长文覆盖，各候选B沿同一流分组，记录实际样本/token数和长度分布，比较samples/s、有效正文tokens/s，不仅比秒/step。该共同流不等同正式BalancedSampler顺序；正式每个B单独生成旧算法采样表，最终同折四组共用入选B的完整表。每候选≤3预热+10计时步，CUDA同步计时、加载/重编译/IO均计时；正常/长文压力在同一步数上限内安排。
3. 可优化确定性预分词缓存、适量workers/prefetch/pinned memory、向量化、窗口微批/下游token budget、保留/减少activation checkpointing；不升级共享环境，不删正文、不改有效mask/采样/precision/dropout。编译/新内核只在已锁定环境兼容且同一预算内可验证时使用。
4. 记录端到端吞吐、每步/预计每轮时间、padding、CPU/IO等待、allocated/reserved峰值、整卡空余、长文压力、有效(d,y)组/域对和失败。整卡先保留约2GiB作为压力检查起点，按实际桌面/峰值确认；不是承诺固定安全余量。
5. 用最多20epoch的保守整轮耗时估算比较已测可行配方，计入smoke/校准、全部方法训练/源验证/存盘以及新R1成本，并列典型早停估计及假设。不得为保留B32旧R1放弃明确降低整轮耗时的方案；也不能隐藏大B额外R1。预算内自主选最短整轮估计、实测吞吐有依据的配置；无法区分时选资源余量更稳且额外工作更少者。不以短试跑F1或目标表现选择。
6. 用源标签CPU读取预生成最多20epoch采样表，计算每类有效配对步占比和每域对覆盖。预检可行性门：每类在辅助活跃步至少50%有有效配对，对每个y分别要求全部D_s(D_s−1)/2个预期域对在活跃计划内各至少出现一次；不达门槛的B不作为成功候选。所有已测B都不满足或缺源类组，保存不可行证据，不偷偷换采样。这是本轮预声明可行性门，不是文献保证。正式机制判定按该best的selected_step之前、s>0的实际记录核对覆盖；不能用best之后的更新替best补足暴露。无活跃步、提前选中best或早停造成覆盖不足均记inconclusive，不事后补训练。
7. 最终配方在所有待训练配置上分别做合计≤20真实优化步smoke；验证完整窗口、真实有效组、s=0和s=1分项、数值/梯度、源验证及best/last保存重载。复用R1只做身份/加载/无更新兼容检查；若最终决定新训R1则正常计入本配置smoke。
8. 预检结束冻结每折公共B、采样表、执行配方、已验证OOM执行微批降额阶梯及证据、R1复用/补跑决定、q尺度、运行顺序、预算与源码到run_plan.json/performance_lock.json。降额验证也包含在原预检候选/时间和每配置20步smoke内，正式OOM不额外开试跑。预检解析已授权分支不增加task_revision或重新审批；修改科学目标/预算仍需显式修订与新增授权。

必要检查围绕风险：手算/向量化MMD一致，组顺序/样本置换不变，非等长组、单样本/缺类/全缺组、相同经验样本多重集V=W时零值（独立同分布有限样本不要求经验值为零）、五核平均、微批与整批损失/梯度；对每个损失验证上表梯度去向、GRL符号、padding；同初始化主链logit、CF完全关闭、target不可访问、resume/计费/原子保存/幂等锁。合成FP64参考建议atol1e-8/rtol1e-6，FP32实现atol1e-5/rtol1e-4，实际BF16整批/重算另存量化误差并解释，不能简单提高容差掩盖错梯度。只做这些相关检查，不把测试数量当科学验收。

全GPU阶段内轻量记录loss分量、有效对和样本计数；梯度诊断只在每待训配置smoke中的最多3个已计数真实批（s=1）、以及再次唤起后每best最多3个固定源批进行，不更新best参数。后者记入4小时后处理GPU预算。记录共享encoder最后一层、内容映射、router、expert等分项梯度norm与加权aux/BCE比；禁止用观测结果自动调权。

## 7. 预声明诊断：480槽、最佳权重、一次锁定目标评价

所有诊断只在源选best冻结eval权重上进行，不能使用last/live末批冒充best。冻结指不更新参数；预声明梯度诊断可临时启用所需autograd、保持eval且不调用optimizer.step，结束清空梯度并核对权重hash，计算计入后处理预算。新诊断协议issue-6-source-probes-v1，不覆盖旧444槽。训练复用R1仍纳入新协议；仅确切相同checkpoint/样本/schema/精度的表示缓存可复用，旧协议拟合结果不因“已算过”被混用。

### 7.1 表示、数据和精确拟合清单

17表示为c、u、hc_summary、e_0…e_4、e_all、z、g、expert_logit_0…4、final_logit。e_all对应旧e_concat同一拼接；hc_summary为masked mean和masked max拼接，不代表所有Hc信息。缓存FP32，不保存完整token H或原始新闻；源训练固定样本和source_val全量，目标不进缓存。

| 探针 | 清单 | 最大槽位 |
|---|---|---:|
| 线性域探针 | 8best×17表示×all/y0/y1 | 408 |
| 条件MLP域探针 | 8best×c/e_all/z×y0/y1 | 48 |
| 线性真假任务探针 | 8best×c/e_all/z，预测y，不再以y条件化 | 24 |
| 合计 | 每best60，432线性+48MLP | 480 |

每(d,y)从source_train按sha256("2021|select|"+sample_id)排序最多128条；按sha256("2021|tune|"+sample_id)重排，n≥2时前max(1,floor(.25*n))为probe_tune，其余probe_fit；n<2仅fit并按缺组规则判不可评估。四组共享ID/角色。标准化均值和总体std只在probe_fit估计，std<1e-12置1，不重新拟合到fit+tune；线性用float64，MLP FP32。

线性域槽要求fit和source_val含全部预期域；MLP额外要求tune含全部预期域；线性任务探针的fit和source_val须含真假两类，tune不用来选择线性参数。缺组记unavailable，不填0、不减小预期域数；不得补抽或从source_val借样本。source_val仅最终测试，但此前参与CIRM选模，因此不是独立确认。

### 7.2 单次拟合、收敛和CPU上限

线性：sklearn LogisticRegression，C1、lbfgs、tol1e-4、max_iter1000、class_weight=None、random_state2021，单槽≤45秒。
MLP：Linear(dim,128)→ReLU→Linear(128,D_s)，CPU AdamW betas(.9,.999)/eps1e-8、lr1e-3、wd1e-4、B64、seed2021、无dropout/scheduler，最多200epoch、patience15、单槽≤120秒；仅按probe_tune样本平均CE选择严格最小best，平局更早；patience使用独立的显著改善参考：tune CE较该参考下降至少1e-4才更新参考并清零stale，否则stale加1；strict-best按任何严格下降独立保存，避免两套计数混淆。

432×45+48×120=25,200秒=7小时，含fit子进程启动、标准化、拟合、预测和结果保存的单槽时间；另最多1小时独立CPU诊断调度/读取/审计/汇总，总8小时。用可中止子进程执行，下一槽前检预算，硬截止前留至少5分钟保存。每槽先持久化claim，失败/超时/中断仍消耗槽和时间，不自动重复；480以外的32槽不使用。相同协议/哈希的已完成槽可幂等复用。

线性仅正常返回、参数有限、无ConvergenceWarning且n_iter<1000称操作性收敛。MLP仅在验证patience平台触发且参数有限称平台停止；到200epoch/时间上限而未触发平台标未收敛，保留完整曲线/best轮。平台停止不证明全局最优。用于正向筛选的必要槽未收敛即inconclusive，不能凭低BA宣布信息消失。

拟合顺序先两折、R0/R1/R2/R3配对的核心条件域探针及任务探针，再按固定17表示顺序补其他线性槽；同一优先层按上述固定组序执行。不能按结果放弃不利槽或补更多优化。

### 7.3 无额外拟合的机制与专家诊断

17种表示在固定source_train诊断子集及全source_val记录范数/方差、类内方差/类中心距离；核、距离中位数/q和类内跨域MMD只对有q的c/e_all/z计算。核统计使用已固定source_train诊断子集，以及source_val各(d,y)按sha256("2021|mmd-diagnostic|"+sample_id)升序最多128条，不额外拟合或调整模型；保存两个样本清单。距离/核使用≤256×256分块Gram/距离，禁止N×N×dim广播；中位数可从这些有限子集的完整非对角距离精确计算，不另抽随机种子。训练记录每类有效组/对/零步及重复ID率。尺度比的分子与q同为非对角严格正平方欧氏距离中位数；若当前无正距离，记比值0及常量表示告警，不过滤非有限数据。五核平均与每个带宽的极端核比例均保存，告警按五核平均：训练每epoch最后一个逻辑批只用已有输出记录一次（无额外模型前向），<1e-4或>.9999占比>95%连续3次记录为持续饱和；best固定子集单次越界也记诊断告警。尺度比<1e-3或>1e3均记尺度漂移，不自动调参。这些训练末批统计只描述该批，不能冒充best或全验证统计。类内方差降低本身不等于失败；必须结合真假信息保留，低MMD本身不算成功。

这些统计、干预和审计的CPU计算也计入8小时CPU阶段，GPU实现则计入4小时后处理GPU额度及适用阶段口径；时间不足标未评估，不自动加时。任务探针测试和专家干预仍用全source_val。路由报告mean_gate、top1_fraction、mean_entropy及按(d,y)分解。每best固定14专家干预：actual、equal_weight、top_1、single_0…4、remove_0…4、oracle_min_bce_uses_true_y；共112行。10专家对/best，共80行，报告logit相关和错误集合Jaccard。remove残余门控任一样本≤1e-12则该干预unavailable；常量相关/空错误并集等保留null。oracle用真实y仅作诊断，不是可部署预测，也不称Macro-F1严格上界。干预只用保存的专家输出/门控/共享头，不新增训练。

### 7.4 目标评价

再次唤起后，先完成源best身份和预声明诊断核验，冻结target_evaluation_lock.json列出两个折全部四组的best、配置/预测来源、固定.5阈值、评价代码hash和指标。对新best仅一次锁定目标评价；严格复用R1时核验旧best和target预测/哈希后复用原评价，不为凑数重测。技术失败可在未生成有效结果且有明确记录时幂等完成同一评价，不能重新挑checkpoint或阈值。

报告目标Macro-F1、AUROC、accuracy、真新闻误报、假新闻召回、预测为假比例、样本量和混淆矩阵。目标不参与核尺度/λ/B/专家/判据/继续项选择，不承担机制通过门。F1与AUROC方向相反须并列说明。全量预测用于保存指标复核；不新增bootstrap、seed或阈值搜索。

## 8. 预先验收与支持／反驳判据

分别对每折、每表示定义B_(m,r,k)=(BA_y0+BA_y1)/2，BA是对全部预期源域等权的召回率；中文chance=1/8，英文=1/2。两类各自报告，缺任一类不算条件均值。定义下降Δ_(a→b)=B_a-B_b；所有百分点阈值用0–1值记。

工程筛选沿旧3pp门槛，不是统计显著性：所需探针操作性收敛且可评估，基线线性条件BA>chance+.03，线性下降≥.03，相应条件MLP下降>0。若MLP下降Δ<0，记跨探针冲突/inconclusive，另报告挑战证据；Δ=0不满足同向门槛，记not_supported；不能择优只报线性。near-chance、缺组、未收敛、有效组覆盖不足同样inconclusive。

所有正向机制筛选还须同时满足：正式源验证域等权Macro-F1下降≤.01；对应比较c/e_all/z三个任务探针在合并source_val样本上的Macro-F1和AUROC各下降≤.01；任务probe F1采用固定.5概率阈值，AUROC采用连续decision_function或P(y=1)，不能以二值预测算AUC。任务probe合并样本指标与正式源域等权主指标分开，不改阈值“修复”任务保留。小幅阈值取舍完整报告。门槛只是本轮保守筛选，不宣称等价性/非劣性统计检验。

| 问题 | 固定比较和支持条件 | 反驳／不足 |
|---|---|---|
| 换约束形式是否改善c | R2相对R1，c满足域探针3pp+MLP同向及上述任务保留；e_all/z全报 | 充分可评估而不达阈值=not_supported；任务保留失败=task_retention_failed |
| 扩覆盖与重分权是否改善下游 | R3相对R2，e_all和z必须AND满足域门槛；c的线性与MLP条件BA不能反升>.01；任务保留全通过 | 仅一处改善不能称覆盖增量成立；不掩盖c权重降至1/3 |
| 相对无对齐是否抑制完整测量路径 | R3相对R0，c/e_all/z三处必须AND满足域门槛和任务保留 | 不能套用旧e_all OR z规则宣称三处成立；不证明所有Hc统计独立 |
| 相对实际GRL对照的整体结果 | 完整单列R3−R1、R2−R0、R1−R0及源/目标指标 | 不用总体差值替代前两项分解；跨折方向不合并成“总体提升” |

验收分三层：
- 归档验收：范围、实现/梯度、复用身份、有限执行/预算、诊断/未评估项、全部版本/负结果/失败与证据可追溯即可；分数不提高也可通过。
- 机制判断：按上表逐折逐比较给exploratory_support / not_supported / task_retention_failed / inconclusive；可同时存在尺度/路由等限制。
- 默认晋升：本轮未授权，始终not_in_scope；研究PR待评审，不自动合并。

单train seed、旧目标已被观察、source_val选模/诊断复用、旧探针59中文收敛警告/3英文MLP触顶、旧英文D近单expert2（mean_gate约99.996740%）、初始数值轨迹和早停/辅助暴露不同等限制继续保留。新统一探针不改写旧警告，近均衡路由也不证明语义专家。只换GRL为成熟MMD技术不提前宣称强方法创新或稳定泛化优势。

## 9. launch_and_handoff、失败处理与存储门禁

### 9.1 启动前

使用本任务分支codex/issue-6-conditional-mmd的独立worktree、新run_root/report_root/lock。只读引用asset_root和锁定archive_root，不改旧训练工作树、环境、输出或启动器。不得直接执行旧Issue #3 driver；旧资源代码含issue-3身份/锁，必须参数化或用本轮隔离实现。并发采用前先实现原子worker计费和唯一队列拥有者；不复用旧单active ledger冒充正确并发计费。

所有待运行配置的encoder/tokenizer、数据/split、依赖/脚本提前本地可加载且hash匹配；local_files_only=True、适用时导入前HF_HUB_OFFLINE=1，外部跟踪关闭或离线；检查全部在线依赖。队列不得安装依赖、拉代码、下载权重或依赖GitHub连通才能进入下一项。执行源码/配置优先启动前提交并远端核验；联网失败如实记未同步，不让网络重试阻断已获授权本地队列。

在计划中写明前置/训练/恢复44小时、后处理4小时、CPU8小时和储存余量的保守估算。若已预计整个锁定清单不能在上限内完成，先选已测可行更快配方；仍不足则不发出明知超额的完整无人处理队列，完成准备并报告具体缺口。不得为了赶时间删方法、降epoch上限后混称原实验、缩正文或按目标选保留项。估计可行也不保证无意外，持续本地预算门自动停止并留partial证据。

### 9.2 实际独立启动和有限验收

在独立可见终端运行真正队列驱动，日志查看窗不算。确认启动方式/进程父链/宿主或Job Object边界；必要时用同一路径做无害独立性试验，不通过关闭Codex、杀训练或改系统安全设置验证。不创建管理员服务、计划任务或常驻代理。

启动观察最多5分钟。验收需：只有一个合法队列；queue/worker PID+创建时间+命令行/代码及输出目录可核验；真实source_train至少一个optimizer step完成，loss有限、日志/状态已更新；源验证与保存路径此前由smoke验证；实际训练终端角色和离线检查可追溯。

达成即保存RESULT_TEMPLATE 2.1启动回执并**立即结束本轮响应**，不持续轮询到epoch或队列结束。回执含实际Issue修订、execution SHA、计划hash、Python/工作树、终端标题、进程身份、观察时间(+08:00)、B/微批/吞吐依据、R1决定、日志/状态/checkpoint绝对路径、预算、完成/失败标记和再次唤醒提示。标agent_state=handed_back_to_user、awaiting_user_resume=true。

超时仍未见真实优化步，可据实记starting_unverified，给出观察与标记；不得再启动第二个队列或声称verified_started。不能可靠建立独立路径时，完成本轮专用可双击启动器和全部离线准备，明确ready_for_user_launch、请用户从桌面启动；这是技术交接，不重新审批研究范围。不夸大对断网、宿主退出、睡眠/重启/关闭训练终端的生存保证。

### 9.3 本地自动队列、恢复与硬停止

每run状态pending/running/completed/failed/budget_stopped，追加日志、原子状态、互斥锁、退出码/异常。自动源验证、早停和best/last照常，不因助手不监督而取消。锁定序列完成显式TRAINING_COMPLETE；失败显式PARTIAL/FAILED；预算/空间停止显式BUDGET_STOPPED，终端保留可读结论。此标记不等于整个研究完成。

OOM最多消耗该run一次恢复：从最近完整可恢复last继续（未有last且尚无成功正式更新时允许同一未训练初始化的唯一恢复），只将encoder和/或下游执行token预算按1/2降额至本机已验证可行值；最小单窗口/文档仍失败则停。逻辑B、采样成员、模型/损失、全文、precision/dropout、优化和q不变。记录retry_id、失败/重放步骤/token与新执行微批；若必须改科学配置则停止。对非有限loss/梯度、输入/代码身份漂移、缺资产默认不自动重试；整队列停止并保存证据。恢复不能重置早停/训练步、补做额外epoch；非OOM可恢复中断须在再次唤起核验后用同一一次恢复额度。

预算由本地程序每阶段/每步/每保存前检查，预估下一工作单元+原子保存余量不满足则不启动该单元；有独立硬截止保证不会因助手离线无限运行。突发失败保存最近完整状态和失败原因，不覆盖有效best。预算耗尽不“借”旧Issue或未用probe槽。

### 9.4 20GiB新增峰值和25GiB空闲底线

登记所有新增根：输出、reports、初始化包、分词/表示缓存、日志、临时checkpoint及任何本轮复制资产；不能仅扫run_root而漏外部缓存。不要复制已有大型数据/预训练权重，读取原资产并记录身份。

每次写入前计算P：相对当前已计量用量的新增峰值字节，包括新旧best/last并存需要的完整.tmp及待写文件，不重复计算已计入现有用量的旧文件；须同时满足“新增现有用量+P≤20GiB”和“free−P≥25GiB+R”，R至少max(1GiB, 下一次完整best+可恢复last的估计写入体积)，并按实测序列化大小上调。保存/验证/启动下一run也核对未来计划资产；不能只留固定几百MiB假称足够保存。

每未完成run最多保留一个best和一个可恢复last；last含模型、优化器、epoch/step、RNG、sampler、早停/选模计数和预算。所有成功best在本轮内及归档时保留。仅本轮自己生成的、已验证best可重载且正式run验收completed后的last/optimizer可按预声明策略清理；记录hash与not_retained状态，保留失败/未完成的恢复资产。仅滚动替换本轮临时/中间文件，绝不删任何旧资产。存不下则停止并如实报告。

### 9.5 再次唤起

用户看终端结束后用同Issue编号唤起。先读启动回执、当前修订、锁定计划和manifest，核验真实进程身份/创建时间/锁与产物，防重复启动。仍运行则简短带时间回报后交还；已结束则在原预算/恢复额度完成诊断、锁定目标评价、分析和归档。长恢复/后处理仍使用同样有限队列、启动验收后交还，不恢复长期在线监督。

## 10. 交付物、全版本归档与完成条件

本轮一个主要研究PR，网页端可先发布契约草稿PR，本地后续继续同分支/PR。不按阶段或R0/R2/R3另开训练Issue，不合并，不更改champion/runtime默认。

至少交付：
1. 本固定契约、接手/启动/再接手回执；本地锁定run_plan、resolved configs、performance_lock、kernel_calibration、probe_protocol、target_evaluation_lock。
2. 三个新variant的METHOD/实现/配置与准确父版本；R1保持历史方法身份；必要loader/runner/离线一键启动器、相关检查结果及真实smoke边界。
3. 每run/每retry manifest，实际执行SHA和全部真实导入含runtime_source的哈希、环境/encoder/tokenizer/data/split/初始化/采样/precision/dropout/选模身份。
4. 全部预算账本、峰值/空间、真实吞吐和R1复用/补跑理由；成功、失败、恢复、未执行/不可评估项，不隐去负结果。
5. 源/目标指标和预测、固定best独立probe逐槽收敛/预算记录、机制/梯度/核/专家干预报告；按折报告主比较，使用同一口径重算验证。
6. 更新variants/registry.yaml索引；每个方法/实现固定完整源码提交与不移动标签（只有实际创建并远端读回后登记）；checkpoint位置/哈希及retained_local/backed_up/not_retained/unknown。代码归档不等于权重备份。
7. docs/research_handoff/rounds/20261118_issue-6_conditional-mmd/response.md和delivery.md；按实际事实维护DECISIONS/OPEN_QUESTIONS/JOURNAL。仅在本机真实数据核验后按AGENTS刷新生成快照；网页契约发布不改CURRENT_STATE/HANDOFF_CURRENT时间。
8. 提交、推送、远端按完整SHA读回文件与Issue/PR，回传delivery/evidence/reviewed SHA及访问边界；用RESULT_TEMPLATE分别给归档/机制/默认结论。推送或读回失败如实写待同步，不声称已交付。

完成标准是固定有限清单完成，或到预声明不可行/预算/失败停止点且留下可验收负结果/partial记录；不以“直到超过最好成绩”循环。新结构、更多seed/折、超预算、改变核心配方、默认晋升等只提交具体增量决定，不自动执行。

## 11. 方法依据与适用边界

- [Gretton et al., A Kernel Two-Sample Test, JMLR 2012](https://jmlr.org/papers/v13/gretton12a.html)：核均值差异/MMD的基础。这里固定有对角经验平方估计，有限样本偏差必须披露。
- [RDCM作者全文](https://arxiv.org/html/2311.14315v1)：源域间MMD的领域泛化思路；原方法是多模态联合对齐，本任务纯文本适配不复现原整套方法。
- [CANMD作者全文](https://arxiv.org/html/2208.09578v4)：类别感知MMD的参考；原任务含目标域适应、伪标签/校准和类间项，本轮只借类别条件类内跨源对齐，不引入这些目标使用/额外项。

五带宽、初始校准样本数、λ=.1、探针时间及工程筛选门槛是本契约自主预声明选择；不是引文证明的CIRM最佳参数。源域间+类别条件+CIRM判别路径覆盖的组合是否有效，正是本轮待验证内容。

固定规则导航：[AGENTS](https://github.com/MrLi258/CIRM-FND/blob/c88f7bf306ea63ae93adf4cf850f369a8cf957d9/AGENTS.md)；[协作规范](https://github.com/MrLi258/CIRM-FND/blob/c88f7bf306ea63ae93adf4cf850f369a8cf957d9/docs/research_handoff/COLLABORATION.md)；[执行约定](https://github.com/MrLi258/CIRM-FND/blob/c88f7bf306ea63ae93adf4cf850f369a8cf957d9/docs/research_handoff/EXECUTION_POLICY.md)；[科学交接](https://github.com/MrLi258/CIRM-FND/blob/c88f7bf306ea63ae93adf4cf850f369a8cf957d9/docs/research_handoff/rounds/20261118_issue-3_closeout/NEXT_SESSION.md)。
