"""EANN-Text 的分类目标入口。

基础 BCE 复用 common.losses；EANN-Text 或 grl_z=True 的 PlainMoE
额外使用 0.1×scale×CE(D(GRL(z)),domain)。公式及参数见 docs/FORMULAS.md。
本文件是有意保留的薄入口，避免各模型复制同一个数值稳定 BCE。
"""

from common.losses import classification_objective as objective
