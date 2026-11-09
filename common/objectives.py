"""训练目标分发；具体方法的研究逻辑在 <模型目录>/loss.py。

donors/perturb 保留旧导入接口，真实实现归 CIRM-FND 所有。
"""

from common.registry import load_component


def objective(model, h, a, y, d, cfg, donor_rng, alpha_rng, scale=1.0):
    """统一损失接口：返回可反向 loss 和已脱离图的日志字典。"""
    return load_component(cfg["model_id"], "loss").objective(
        model, h, a, y, d, cfg, donor_rng, alpha_rng, scale
    )


def donors(y, d, generator):
    """兼容旧机制测试入口；仅 CIRM 使用。"""
    return load_component("cirm_fnd", "loss").donors(y, d, generator)


def perturb(aux, a, index, alpha):
    """兼容旧机制测试入口；仅 CIRM 使用。"""
    return load_component("cirm_fnd", "loss").perturb(aux, a, index, alpha)
