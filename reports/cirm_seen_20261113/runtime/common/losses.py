"""跨模型复用的基础目标；CIRM、VREx、GroupDRO 逻辑位于各自 loss.py。"""

import torch
import torch.nn.functional as F
from common.modules import grl


def scalar_statistics(stats):
    """日志只保存脱离计算图的标量；主 loss 仍保留反向图。"""
    return {
        key: value.detach().item() if isinstance(value, torch.Tensor) else value
        for key, value in stats.items()
    }


def classification_objective(model, h, a, y, d, cfg, donor_rng, alpha_rng, scale=1.0):
    """L_cls=mean BCE(logit,y)，可选 EANN/PlainMoE GRL(z) 领域辅助项。"""
    output = model.forward_from_hidden(h, a, return_aux=True, domain=d)
    bce = F.binary_cross_entropy_with_logits(
        output.logits.float(), y.float(), reduction="none"
    )
    loss = bce.mean()
    stats = {"cls": loss}
    if cfg["model_id"] == "eann_text" or cfg.get("grl_z", False):
        stats["domain_adv"] = F.cross_entropy(
            model.domain_head(grl(output.aux["z"])).float(), d
        )
        loss = loss + 0.1 * scale * stats["domain_adv"]
    stats["total"] = loss
    return loss, scalar_statistics(stats)
