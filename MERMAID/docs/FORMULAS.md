# MERMAID 公式与代码对应

记号：H[B,L,h]为真实encoder最终层Token表示；a[B,L]为有效Token掩码；logit[B]未经过Sigmoid。标签0=real、1=fake。

CIRM编号对应用户Method草稿；DEAR/MERMAID注明原文编号。其他前缀编号是本文档对当前适配实现的局部编号，不冒充论文原始式号。

| 公式编号 | 当前实现的数学操作 | 代码／形状／边界 |
|---|---|---|
| 阶段构造 | Ds 个 base，Ds(Ds−1) 个有序 adapt，merge，domain pretrain，joint | trainer.py；Weibo21留一域时8+56+2=66个可训练阶段；merge不执行AdamW。 |
| 原文(1) | L_expert=mean[w_y BCE(expert(x),y)]+1e−5\|\|θ_expert\|\|₁；w_y=N/(2N_y) | base在本域base子集；i→j从base_i恢复，在j的adapt子集训练。x=mean valid token H。 |
| TIES | merged_j=TIES(base_j,{adapt_i_j}_{i≠j}) | 作者get_models；K=35%、dis-mean、λ=1；无target-trained祖先。 |
| 原文(2) | L_domain_pre=CE(D(v),d)−.1 Σ_k[.5−abs(.5−softmax(D(v))_k)] | v=pre_gate(x)，768→1024→1024→64；专家冻结且eval。 |
| 原文(3)–(7) | g=softmax(G(v))；p=Σ_k g_k p_k；L_sel=mean[abs(y−p_k)g_k+(1−abs(y−p_k))(1−g_k)] | model.py 概率混合；trainer.py 专家选择辅助项。 |
| 联合目标 | L=BCE(p,y)+1e−5\|\|θ_trainable\|\|₁+.5 L_sel+.1 CE(D(v),d) | 训练pre_gate/domain_detector/gate；不更新合并后的experts。 |

训练目标读取标签/源域；纯正文模型的推理前向不读取它们。MDFEND/M3FEND是已知域/额外输入参考，必须使用reference入口。

固定结构与全部实验参数见 [EXPERIMENT_PARAMETERS.md](EXPERIMENT_PARAMETERS.md)。模型只定义下游head，encoder封装与缓存属于共享层。
