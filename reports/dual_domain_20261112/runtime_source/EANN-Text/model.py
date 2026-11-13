"""EANN-1/2：CNN 特征同时供真假头和训练专用 GRL 领域头使用。

输入 H[B,L,h]、a[B,L]；完整公式和维度见 docs/FORMULAS.md。
保留原模块参数名称以兼容既有 checkpoint。
"""

from common.modules import HeadBase, ModelOutput, TextCNN, mlp


class Model(HeadBase):
    def __init__(self, h=768, num_domains=8, **kwargs):
        super().__init__()
        self.features = TextCNN(h)
        self.classifier = mlp(320, 384, 1)
        # EANN-2：训练专用 Ds 类领域头；GRL(z) 和 0.1 辅助权重见 loss.py。
        self.domain_head = mlp(320, 384, num_domains)

    def forward_from_hidden(self, h, a, return_aux=False, **kwargs):
        # EANN-1：共享 CNN 表示 z[B,320]，真假头与领域头均有 384 隐藏单元。
        z = self.features(h, a)
        return ModelOutput(self.classifier(z).squeeze(-1), {"z": z})
