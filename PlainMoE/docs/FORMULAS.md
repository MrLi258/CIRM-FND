# PlainMoE 公式与代码对应

记号：H[B,L,h]为真实encoder最终层Token表示；a[B,L]为有效Token掩码；logit[B]未经过Sigmoid。标签0=real、1=fake。

CIRM编号对应用户Method草稿；DEAR/MERMAID注明原文编号。其他前缀编号是本文档对当前适配实现的局部编号，不冒充论文原始式号。

| 公式编号 | 当前实现的数学操作 | 代码／形状／边界 |
|---|---|---|
| MoE-1 | g=softmax(W₂ ReLU(W₁ Pool(H,a)+b₁)+b₂) | model.py: router；h→128→5，不输入 domain ID。 |
| MoE-2 | E_k=TextCNN_k(H)，k=1…5 | model.py: experts；独立参数；E[B,5,320]。 |
| MoE-3 | z=Σ_k g_k E_k；logit=wᵀz+b；L=BCE | model.py: 门控融合。默认没有 CIRM mask/CF/专门化项。 |
| MoE-GRL | L=BCE + .1·s(t)·CE(D(GRL(z)),d) | 仅 configs/grl_z.yaml 开启；领域头320→128→Ds，GRL为-1。 |

训练目标读取标签/源域；纯正文模型的推理前向不读取它们。MDFEND/M3FEND是已知域/额外输入参考，必须使用reference入口。

固定结构与全部实验参数见 [EXPERIMENT_PARAMETERS.md](EXPERIMENT_PARAMETERS.md)。模型只定义下游head，encoder封装与缓存属于共享层。
