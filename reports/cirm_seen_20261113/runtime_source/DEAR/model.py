"""DEAR-paper-reimplementation：原论文式 (1)–(6) 的多粒度与交叉扰动网络。

输入 H[B,L,h]、a[B,L]；完整公式和维度见 docs/FORMULAS.md。
保留原模块参数名称以兼容既有 checkpoint。
"""

import torch
from torch import nn
import torch.nn.functional as F
from common.modules import HeadBase, ModelOutput


class Model(HeadBase):
    def __init__(self, h=768, num_domains=8, dear_perturbation="adain", **kwargs):
        super().__init__()
        self.pooler = nn.Linear(h, 128)
        self.local = nn.Linear(h, 128)
        self.global_projection = nn.Linear(128, 128)
        self.content_generator = nn.Linear(128, 128)
        self.event_generator = nn.Linear(128, 128)
        self.content_discriminator = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2)
        )
        self.event_discriminator = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, num_domains)
        )
        self.perturbation = dear_perturbation

    def forward_from_hidden(self, h, a, return_aux=False, **kwargs):
        # 原论文式 (1)–(3)：CLS 全局视角、global→local、local→local 三个视角。
        global_ = self.global_projection(torch.tanh(self.pooler(h[:, 0])))
        local = self.local(h) * a.unsqueeze(-1)
        g_att = (
            (global_[:, None, :] @ local.transpose(1, 2) / (128**0.5))
            .masked_fill(~a[:, None, :].bool(), float("-inf"))
            .softmax(-1)
        )
        # global→local 同一 query 按有效 query 数累计，替代公共代码硬编码 512。
        gl = (g_att @ local).squeeze(1) * a.sum(1, keepdim=True)
        ll_att = (
            (local @ local.transpose(1, 2) / (128**0.5))
            .masked_fill(~a[:, None, :].bool(), float("-inf"))
            .softmax(-1)
        )
        ll = ((ll_att @ local) * a.unsqueeze(-1)).sum(1)
        perspectives = torch.stack((global_, gl, ll), 1)
        # 式 (1)–(3)：三视角特征均值 softmax 权重，再做加权聚合。
        weights = perspectives.mean(-1).softmax(-1)
        representation = (weights.unsqueeze(-1) * perspectives).sum(1)
        # content/event generators，各输出 128 维；这两个分支在 refinement 中继续训练。
        c = F.relu(self.content_generator(representation))
        e = F.relu(self.event_generator(representation))
        logits = self.content_discriminator(c)
        return ModelOutput(
            logits[:, 1] - logits[:, 0], dict(c=c, e=e, z=representation)
        )

    def cross_perturb(self, c, e, generator):
        # 式 (4)/(6)：当前源 batch 随机交叉配对；这不是 CIRM 的同标签跨域 donor 规则。
        index = torch.randperm(len(c), generator=generator).to(c.device)
        # Gaussian 是单列公共代码扰动对照；默认采用下面的 paper AdaIN 分支。
        if self.perturbation == "gaussian":
            cp = c + torch.randn(c.shape, generator=generator).to(c.device) * e.std(
                0, unbiased=False
            )
            ep = e + torch.randn(e.shape, generator=generator).to(e.device) * c.std(
                0, unbiased=False
            )
        else:

            def adain(content, style):
                return (content - content.mean(-1, keepdim=True)) / (
                    content.std(-1, unbiased=False, keepdim=True) + 1e-5
                ) * style.std(-1, unbiased=False, keepdim=True) + style.mean(
                    -1, keepdim=True
                )

            alpha = torch.rand((len(c), 1), generator=generator).to(c.device)
            beta = torch.rand((len(c), 1), generator=generator).to(c.device)
            # 式 (4)/(6)：按印刷公式的 AdaIN(e_j,c_i) 与 AdaIN(c_j,e_i) 顺序。
            cp = alpha * c + (1 - alpha) * adain(e[index], c)
            ep = beta * e + (1 - beta) * adain(c[index], e)
        return cp, ep, index
