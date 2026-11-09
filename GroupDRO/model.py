"""GroupDRO 网络与可恢复域权重 log_q；风险更新见本目录 loss.py。

输入 H[B,L,h]、a[B,L]；完整公式和维度见 docs/FORMULAS.md。
保留原模块参数名称以兼容既有 checkpoint。
"""

import torch
from common.registry import load_model_class


class Model(load_model_class("erm")):
    def __init__(self, num_domains=8, **kwargs):
        super().__init__(num_domains=num_domains, **kwargs)
        # GDRO-2：log q 初始化为 -log(Ds)，作为 buffer 随 best/last 恢复。
        self.register_buffer(
            "log_q", torch.full((num_domains,), -torch.tensor(float(num_domains)).log())
        )

    def __new__(cls, backbone="erm", num_domains=8, **kwargs):
        if backbone == "plain_moe":
            m = load_model_class("plain_moe")(num_domains=num_domains, **kwargs)
            m.register_buffer(
                "log_q",
                torch.full((num_domains,), -torch.tensor(float(num_domains)).log()),
            )
            return m
        return super().__new__(cls)
