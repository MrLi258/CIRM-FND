# GroupDRO 公式与代码对应

记号：H[B,L,h]为真实encoder最终层Token表示；a[B,L]为有效Token掩码；logit[B]未经过Sigmoid。标签0=real、1=fake。

CIRM编号对应用户Method草稿；DEAR/MERMAID注明原文编号。其他前缀编号是本文档对当前适配实现的局部编号，不冒充论文原始式号。

| 公式编号 | 当前实现的数学操作 | 代码／形状／边界 |
|---|---|---|
| GDRO-1 | R_d=mean_{i:domain_i=d} BCE_i | loss.py: risks；默认 ERM，也有 PlainMoE 对照骨干。 |
| GDRO-2 | log q_d ← log q_d + .01·sg(R_d)，再减 logsumexp | model.py 中初始 q=1/Ds；loss.py 无梯度更新 q，buffer 随checkpoint恢复。 |
| GDRO-3 | L=Σ_d sg(q_d)·R_d | loss.py；使用本步更新后的 q；当前不使用 s(t) 预热 q。 |

训练目标读取标签/源域；纯正文模型的推理前向不读取它们。MDFEND/M3FEND是已知域/额外输入参考，必须使用reference入口。

固定结构与全部实验参数见 [EXPERIMENT_PARAMETERS.md](EXPERIMENT_PARAMETERS.md)。模型只定义下游head，encoder封装与缓存属于共享层。
