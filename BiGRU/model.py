"""GRU-1/2：按真实长度打包的双向 GRU → masked mean → 线性 logit。

输入 H[B,L,h]、a[B,L]；完整公式和维度见 docs/FORMULAS.md。
保留原模块参数名称以兼容既有 checkpoint。
"""

from torch import nn
from common.modules import HeadBase, ModelOutput, mean_pool


class Model(HeadBase):
    def __init__(self, h=768, num_domains=8, **kwargs):
        super().__init__()
        self.gru = nn.GRU(h, 256, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(512, 1)

    def forward_from_hidden(self, h, a, return_aux=False, **kwargs):
        # GRU-1：打包真实序列长度，双向各 256 隐藏单元，padding 不进入循环。
        p = nn.utils.rnn.pack_padded_sequence(
            h, a.sum(1).cpu(), batch_first=True, enforce_sorted=False
        )
        p, _ = self.gru(p)
        z, _ = nn.utils.rnn.pad_packed_sequence(
            p, batch_first=True, total_length=h.shape[1]
        )
        # GRU-2：解包后 [B,L,512]，masked mean 得 [B,512]。
        z = mean_pool(z, a)
        return ModelOutput(self.classifier(z).squeeze(-1), {"z": z})
