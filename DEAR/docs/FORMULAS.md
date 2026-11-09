# DEAR 公式与代码对应

记号：H[B,L,h]为真实encoder最终层Token表示；a[B,L]为有效Token掩码；logit[B]未经过Sigmoid。标签0=real、1=fake。

CIRM编号对应用户Method草稿；DEAR/MERMAID注明原文编号。其他前缀编号是本文档对当前适配实现的局部编号，不冒充论文原始式号。

| 公式编号 | 当前实现的数学操作 | 代码／形状／边界 |
|---|---|---|
| 原文(1)–(3) | v_g=W_g tanh(W_pool H_CLS)；V_l=W_lH；Att(Q,K,V)=softmax(QKᵀ/√128)V | model.py：global、global→local、local→local；单注意力头与有效padding mask。 |
| 聚合实现 | r=Σ_j softmax_j(mean_features(v_j))·v_j；c=ReLU(G_c r)，e=ReLU(G_e r) | 三视角聚合与两个128维generator；global→local按有效query数累计，local→local按有效query求和。 |
| 原文(4)/(6) | c'=αc+(1−α)AdaIN(e_j,c)；e'=βe+(1−β)AdaIN(c_j,e) | 默认paper AdaIN；α、β逐样本Uniform[0,1]；随机batch配对；AdaIN按特征维均值/总体标准差，eps=1e-5。 |
| 原文(5)/(7)/(8) | L_rep=CE(C(c'),y)+CE(C(e'),y_j)+.4[CE(D(e'),d)+CE(D(c'),d_j)] | trainer.py: representation_cp；全部下游投影、generator、discriminator更新；encoder仍冻结。 |
| 原文(9) | L_keep=CE(C(c),y)+CE(D(e),d) | trainer.py: refinement；只更新两个generator，其他参数冻结。 |
| 原文(10)/(11) | L_confuse=CE(C(e),y_rand)+CE(D(c),d_rand)；L_ref=.6 L_keep+.4 L_confuse | 随机标签均匀采样；冻结的discriminators保持eval，梯度仍穿过它们更新generator。 |
| Gaussian 对照 | c'=c+N(0,1)·std_batch(e)；e'=e+N(0,1)·std_batch(c) | dear_public_gaussian.yaml 只替换扰动，仍保留两阶段；不是逐字节公共代码复现。 |

训练目标读取标签/源域；纯正文模型的推理前向不读取它们。MDFEND/M3FEND是已知域/额外输入参考，必须使用reference入口。

固定结构与全部实验参数见 [EXPERIMENT_PARAMETERS.md](EXPERIMENT_PARAMETERS.md)。模型只定义下游head，encoder封装与缓存属于共享层。
