"""CIRM-FND 下游检测网络：Method 草稿式 (3)–(12)、(16)–(19)。

编码器式 (2) 位于 common.modules.TextModel / common.data.get_features。
本类接收 H[B,L,h] 和有效 Token 掩码 a[B,L]；训练目标位于本目录 loss.py。
推理只使用正文表示。specific/invariant 领域头仅在训练损失中调用。
保留已验收 checkpoint 的模块名、构造顺序和 state_dict key。
"""

import torch
from torch import nn
from common.modules import HeadBase, ModelOutput, TextCNN, mean_pool, mlp


class Model(HeadBase):
    """共享 mask → 五专家 → 内容路由 → 二分类的单路前向。

    h=768；mask/router/领域头隐藏维度 128；5 个专家各输出 320 维。
    两个 unmasked_* 开关仅用于消融，默认均为 False。
    """

    def __init__(
        self,
        h=768,
        num_domains=8,
        unmasked_expert_input=False,
        unmasked_router_input=False,
        **kwargs,
    ):
        super().__init__()
        # 式 (3)：每个 Token 一个标量；Sigmoid 在 forward 中执行。
        self.mask_net = nn.Sequential(nn.Linear(h, 128), nn.Tanh(), nn.Linear(128, 1))
        # 式 (8)：只读取候选不变分支 c，不使用领域 embedding。
        self.router = mlp(h, 128, 5)
        # 式 (9)–(10)：参数独立的专家；窗口 [1,2,3,5,10]，各 64 通道。
        self.experts = nn.ModuleList(TextCNN(h) for _ in range(5))
        # 式 (12)：输出 logit，损失函数内使用稳定 BCEWithLogits。
        self.classifier = nn.Linear(320, 1)
        # 式 (6)–(7)：GRL 位于 loss.py 中 c → invariant 的路径。
        self.specific = mlp(h, 128, num_domains)
        self.invariant = mlp(h, 128, num_domains)
        self.unmasked_expert_input = unmasked_expert_input
        self.unmasked_router_input = unmasked_router_input

    def forward_from_hidden(self, h, a, return_aux=False, **kwargs):
        """返回 logits[B] 和 aux；clean/perturbed 两路调用同一模型实例。

        return_aux 保留统一接口；当前始终提供 aux。mask[B,L,1]；
        hc/hs[B,L,h]；c/u[B,h]；g[B,5]；e[B,5,320]；z[B,320]。
        kwargs 中的领域元数据不参与本前向。
        """
        # 式 (2) padding 约定和式 (3)：无效 Token 与其 mask 均置零。
        h = h * a.unsqueeze(-1)
        mask = self.mask_net(h).sigmoid() * a.unsqueeze(-1)
        # 式 (4)：互补分解；式 (5)：按有效 Token 长度归一化。
        hc = mask * h
        hs = (1 - mask) * h
        c = mean_pool(hc, a)
        u = mean_pool(hs, a)
        # 式 (8)：内容路由。消融显式改为未分解的均值表示。
        router_input = mean_pool(h, a) if self.unmasked_router_input else c
        g = self.router(router_input).softmax(-1)
        # 式 (9)–(11)：独立专家、门控加权融合。
        expert_input = h if self.unmasked_expert_input else hc
        e = torch.stack([expert(expert_input, a) for expert in self.experts], 1)
        z = (g.unsqueeze(-1) * e).sum(1)
        # 式 (12)；输入为扰动 H 时，同一计算顺序实现式 (16)–(19)。
        return ModelOutput(
            self.classifier(z).squeeze(-1),
            dict(mask=mask, hc=hc, hs=hs, c=c, u=u, g=g, e=e, z=z),
        )
