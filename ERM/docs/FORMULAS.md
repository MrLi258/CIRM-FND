# ERM 公式与代码对应

记号：H[B,L,h]为真实encoder最终层Token表示；a[B,L]为有效Token掩码；logit[B]未经过Sigmoid。标签0=real、1=fake。

CIRM编号对应用户Method草稿；DEAR/MERMAID注明原文编号。其他前缀编号是本文档对当前适配实现的局部编号，不冒充论文原始式号。

| 公式编号 | 当前实现的数学操作 | 代码／形状／边界 |
|---|---|---|
| ERM-1 | z = Σ_t a_t H_t / Σ_t a_t | model.py: mean_pool；z[B,h]，仅有效 Token 进入平均。 |
| ERM-2 | logit = wᵀz+b；L = mean BCEWithLogits(logit,y) | model.py: classifier；loss.py → common.losses，输入标签 0=real、1=fake。 |

训练目标读取标签/源域；纯正文模型的推理前向不读取它们。MDFEND/M3FEND是已知域/额外输入参考，必须使用reference入口。

固定结构与全部实验参数见 [EXPERIMENT_PARAMETERS.md](EXPERIMENT_PARAMETERS.md)。模型只定义下游head，encoder封装与缓存属于共享层。
