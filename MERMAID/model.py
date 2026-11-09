"""MERMAID-encoder-controlled：领域专家与 dense gate；阶段训练见 trainer.py。

输入 H[B,L,h]、a[B,L]；完整公式和维度见 docs/FORMULAS.md。
保留原模块参数名称以兼容既有 checkpoint。
"""

import torch
from torch import nn
from common.modules import HeadBase, ModelOutput, mean_pool


class Expert(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(h, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Model(HeadBase):
    def __init__(self, h=768, num_domains=8, **kwargs):
        super().__init__()
        self.experts = nn.ModuleList(Expert(h) for _ in range(num_domains))
        self.pre_gate = nn.Sequential(
            nn.Linear(h, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 64),
            nn.ReLU(),
        )
        self.domain_detector = nn.Linear(64, num_domains)
        self.gate = nn.Linear(64, num_domains)
        self.lineage = []

    def train(self, mode=True):
        super().train(mode)
        for e in self.experts:
            # 合并后的专家冻结时禁用 dropout；不把冻结误当作只 requires_grad=False。
            if not any(p.requires_grad for p in e.parameters()):
                e.eval()
        return self

    def forward_from_hidden(self, h, a, return_aux=False, **kwargs):
        x = mean_pool(h, a)
        representation = self.pre_gate(x)
        d = self.domain_detector(representation)
        # 论文式 (3)–(7) 的门控路径；预测阶段不需要真实领域 ID。
        gates = self.gate(representation).softmax(-1)
        predictions = torch.stack([e(x).sigmoid() for e in self.experts], 1)
        # 概率混合 p=Σg_k sigmoid(logit_k)，与 logits 混合不同。
        p = (gates * predictions).sum(1).clamp(1e-7, 1 - 1e-7)
        return ModelOutput(
            torch.logit(p), dict(g=gates, expert_prob=predictions, domain_logits=d, z=x)
        )
