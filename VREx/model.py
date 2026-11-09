"""VREx 的网络与 ERM/PlainMoE 共享；算法差异定义于本目录 loss.py。

输入 H[B,L,h]、a[B,L]；完整公式和维度见 docs/FORMULAS.md。
保留原模块参数名称以兼容既有 checkpoint。
"""

from common.registry import load_model_class


class Model(load_model_class("erm")):
    def __new__(cls, backbone="erm", **kwargs):
        if backbone == "plain_moe":
            return load_model_class("plain_moe")(**kwargs)
        return super().__new__(cls)
