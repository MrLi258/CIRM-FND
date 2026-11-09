# MDFEND 公式与代码对应

记号：H[B,L,h]为真实encoder最终层Token表示；a[B,L]为有效Token掩码；logit[B]未经过Sigmoid。标签0=real、1=fake。

CIRM编号对应用户Method草稿；DEAR/MERMAID注明原文编号。其他前缀编号是本文档对当前适配实现的局部编号，不冒充论文原始式号。

| 公式编号 | 当前实现的数学操作 | 代码／形状／边界 |
|---|---|---|
| MDF-1 | α=softmax(mask(W_aH+b_a))；v=Σ_t α_t H_t | model.py: attention；学习型注意力池化。 |
| MDF-2 | g=softmax(MLP([embedding(d),v])) | 已知领域d必须提供；输入1536→384→5，与纯正文DG分轨。 |
| MDF-3 | z=Σ_k g_k TextCNN_k(H)；logit=MLP_BN(z) | 五专家无卷积ReLU；classifier320→384→1、BN/ReLU/dropout=.2；L=BCE。 |

训练目标读取标签/源域；纯正文模型的推理前向不读取它们。MDFEND/M3FEND是已知域/额外输入参考，必须使用reference入口。

固定结构与全部实验参数见 [EXPERIMENT_PARAMETERS.md](EXPERIMENT_PARAMETERS.md)。模型只定义下游head，encoder封装与缓存属于共享层。
