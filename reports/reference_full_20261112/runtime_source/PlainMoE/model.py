"""MoE-1/2/3：正文均值路由、五个 TextCNN、门控融合；无领域 embedding。

输入 H[B,L,h]、a[B,L]；完整公式和维度见 docs/FORMULAS.md。
保留原模块参数名称以兼容既有 checkpoint。
"""

import torch
from torch import nn
from common.modules import HeadBase, ModelOutput, TextCNN, mean_pool, mlp


class Model(HeadBase):
    def __init__(self, h=768, num_domains=8, grl_z=False, **kwargs):
        super().__init__()
        self.experts = nn.ModuleList(TextCNN(h) for _ in range(5))
        self.router = mlp(h, 128, 5)
        self.classifier = nn.Linear(320, 1)
        if grl_z:
            self.domain_head = mlp(320, 128, num_domains)

    def forward_from_hidden(self, h, a, return_aux=False, **kwargs):
        # MoE-1：g=softmax(MLP(Pool(H,a)))，仅由正文决定。
        g = self.router(mean_pool(h, a)).softmax(-1)
        # MoE-2：五个独立 CNN → [B,5,320]。
        e = torch.stack([m(h, a) for m in self.experts], 1)
        # MoE-3：z=Σ g_k e_k；无 CIRM mask 或 CF 训练。
        z = (g.unsqueeze(-1) * e).sum(1)
        return ModelOutput(self.classifier(z).squeeze(-1), dict(g=g, e=e, z=z))
