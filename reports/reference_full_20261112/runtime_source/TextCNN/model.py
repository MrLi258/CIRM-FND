"""CNN-1/2：多尺度有效卷积窗口最大池化 → 线性 logit。

输入 H[B,L,h]、a[B,L]；完整公式和维度见 docs/FORMULAS.md。
保留原模块参数名称以兼容既有 checkpoint。
"""

from torch import nn
from common.modules import HeadBase, ModelOutput, TextCNN


class Model(HeadBase):
    def __init__(self, h=768, num_domains=8, **kwargs):
        super().__init__()
        self.features = TextCNN(h)
        self.classifier = nn.Linear(320, 1)

    def forward_from_hidden(self, h, a, return_aux=False, **kwargs):
        # CNN-1：有效窗口池化得到 [B,320]；CNN-2：线性二分类。
        z = self.features(h, a)
        return ModelOutput(self.classifier(z).squeeze(-1), {"z": z})
