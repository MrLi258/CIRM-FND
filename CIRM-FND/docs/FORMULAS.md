# CIRM-FND 公式与代码对应

记号：H[B,L,h]为真实encoder最终层Token表示；a[B,L]为有效Token掩码；logit[B]未经过Sigmoid。标签0=real、1=fake。

CIRM编号对应用户Method草稿；DEAR/MERMAID注明原文编号。其他前缀编号是本文档对当前适配实现的局部编号，不冒充论文原始式号。

| 公式编号 | 当前实现的数学操作 | 代码／形状／边界 |
|---|---|---|
| (1) | S={(x_i,y_i,d_i)}，训练只包含源域 | common/data.py: select_records、BalancedSampler；d为源域索引，不是目标推理输入。 |
| (2) | H=Fθ(x,a)；H←a⊙H | common/modules.py: TextModel；common/data.py: get_features。真实 encoder 冻结/eval，H[B,L,768]。 |
| (3) | M=σ(W₂ tanh(W₁H+b₁)+b₂)⊙a | model.py: mask_net；768→128→1，M[B,L,1]，无额外 LayerNorm。 |
| (4) | Hc=M⊙H；Hs=(1−M)⊙H | model.py: hc/hs；互补代数关系不等于已证明因果解耦。 |
| (5) | c=Pool(Hc,a)；u=Pool(Hs,a) | common/modules.py: mean_pool；c/u[B,768]，除以有效长度。 |
| (6) | q_s=softmax(D_s(u))；q_c=softmax(D_c(GRL(c))) | model.py: specific/invariant；loss.py 调用；两个头均768→128→Ds。 |
| (7) | L_s=CE(D_s(u),d)；L_a=CE(D_c(GRL(c)),d) | loss.py；两项正号相加，GRL内部已反转梯度。 |
| (8) | g=softmax(MLP(c)) | model.py: router；768→128→5，g[B,5]。 |
| (9) | v_{k,w}=max_valid ReLU(Conv_{k,w}(Hc)) | common/modules.py: TextCNN；w={1,2,3,5,10}，64通道；屏蔽无效窗口。 |
| (10) | e_k=concat_w v_{k,w} | e_k[B,320]；五专家参数独立。 |
| (11) | z=Σ_k g_k e_k | model.py；z[B,320]。 |
| (12) | p=σ(wᵀz+b)；P=[1−p,p] | model.py 返回 logits；common/modules.py: distribution；正类是假新闻。 |
| (13) | L_cls=mean BCEWithLogits(logit,y) | loss.py；基础分类项不乘辅助预热 scale。 |
| (14) | U_j=Broadcast(sg(u_j)) | loss.py: donors/perturb；j来自同batch、同标签、不同源域。 |
| (15) | H~=sg(Hc+(1−α)Hs+α(1−M)u_j)⊙a | loss.py: perturb；α~U[0,alpha_max]。整个构造停止梯度，padding再次置零。 |
| (16) | M~=Gφ(H~)；Hc~=M~⊙H~ | loss.py 调用同一 model.forward_from_hidden；仍对共享参数有梯度。 |
| (17) | c~=Pool(Hc~,a)；g~=Rω(c~) | 重新计算路由，不对已得到的 clean gate 做静态扰动。 |
| (18) | e_k~=E_k(Hc~)；z~=Σ_k g_k~e_k~ | 同一组五专家与分类器，无第二套模型参数。 |
| (19) | p~=σ(wᵀz~+b)；P~=[1−p~,p~] | 不重新执行冻结 encoder。 |
| (20) | JS(p,q)=½KL(p\|\|m)+½KL(q\|\|m)，m=(p+q)/2 | common/modules.py: js；FP32、eps=1e-8，逐样本返回。 |
| (21) | L_r=mean_valid JS(sg(g),g~)；L_p=mean_valid JS(sg(P),P~) | 仅有合法 donor 的 anchors；空集合为同设备零标量。草稿 λ_cf·β 拆为独立 prediction 权重。 |
| (22) | L_sp=mean_i H(g_i)−H(mean_i g_i) | loss.py；负值合法，不取绝对值；同时记录样本熵与batch熵。 |
| (23) | L=L_cls+s(t)(λ_sL_s+λ_aL_a+λ_rL_r+λ_pL_p+λ_spL_sp) | 默认系数 .1/.1/1/1/.01；scale由训练器提供。pilot前10步scale=0，接着20步线性至1。 |

训练目标读取标签/源域；纯正文模型的推理前向不读取它们。MDFEND/M3FEND是已知域/额外输入参考，必须使用reference入口。

固定结构与全部实验参数见 [EXPERIMENT_PARAMETERS.md](EXPERIMENT_PARAMETERS.md)。模型只定义下游head，encoder封装与缓存属于共享层。

必要实现差异：同标签donor从草稿可选改为计划必选；一致性按有效配对而非全B平均；反事实构造后重置padding；域内采样采用自然标签分布。原PDF保持不变，原始对齐记录见 METHOD_ALIGNMENT.md。
