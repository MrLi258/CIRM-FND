"""MDF-1/2/3：已知域 embedding 与注意力文本共同路由的参考模型。

输入 H[B,L,h]、a[B,L]；完整公式和维度见 docs/FORMULAS.md。
保留原模块参数名称以兼容既有 checkpoint。
"""

import torch
from torch import nn
from common.modules import HeadBase, ModelOutput, TextCNN, mlp


class Model(HeadBase):
    def __init__(self, h=768, num_domains=9, **kwargs):
        super().__init__()
        self.attention = nn.Linear(h, 1)
        self.domain_embedder = nn.Embedding(num_domains, h)
        self.unseen_mean_domain = kwargs.get("unseen_mean_domain", False)
        self.router = mlp(h * 2, 384, 5)
        self.experts = nn.ModuleList(TextCNN(h, relu=False) for _ in range(5))
        self.classifier = nn.Sequential(
            nn.Linear(320, 384),
            nn.BatchNorm1d(384),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(384, 1),
        )

    def domain_embedding(self, domain):
        if not self.unseen_mean_domain:
            return self.domain_embedder(domain)
        if self.training:
            # Unknown IDs are never valid for source training.
            return self.domain_embedder(domain)
        known = self.domain_embedder(domain.clamp_min(0))
        fallback = self.domain_embedder.weight.mean(0, keepdim=True)
        return torch.where(domain[:, None] == -1, fallback, known)

    def forward_from_hidden(self, h, a, return_aux=False, domain=None, **kwargs):
        if domain is None:
            raise ValueError("MDFEND requires known domain; forbidden in dg_main")
        # MDF-1：学习型注意力池化 H，屏蔽 padding。
        weights = (
            self.attention(h)
            .squeeze(-1)
            .masked_fill(~a.bool(), float("-inf"))
            .softmax(-1)
        )
        pooled = (h * weights.unsqueeze(-1)).sum(1)
        # MDF-2：concat(已知域 embedding, pooled text) → 5 维门控。
        g = self.router(torch.cat((self.domain_embedding(domain), pooled), -1)).softmax(
            -1
        )
        e = torch.stack([m(h, a) for m in self.experts], 1)
        # MDF-3：五个 linear-convolution 专家融合；额外已知域输入决定参考身份。
        z = (g.unsqueeze(-1) * e).sum(1)
        return ModelOutput(self.classifier(z).squeeze(-1), dict(g=g, e=e, z=z))
