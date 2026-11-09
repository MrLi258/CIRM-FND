"""VREx 源域风险目标；所有源域必须同时出现在逻辑 batch。"""

import torch
import torch.nn.functional as F
from common.losses import scalar_statistics


def objective(model, h, a, y, d, cfg, donor_rng, alpha_rng, scale=1.0):
    output = model.forward_from_hidden(h, a, return_aux=True, domain=d)
    bce = F.binary_cross_entropy_with_logits(
        output.logits.float(), y.float(), reduction="none"
    )
    stats = {"cls": bce.mean()}
    # VREx-1 / GDRO-1：先在域内平均；域间等权，不能按域样本量混成一个均值。
    risks = torch.stack([bce[d == i].mean() for i in range(cfg["num_domains"])])
    assert torch.isfinite(risks).all()
    # VREx-2：等权源风险均值 + scale × Var(R_d)，unbiased=False。
    stats["risk_variance"] = risks.var(unbiased=False)
    loss = risks.mean() + scale * stats["risk_variance"]

    stats["total"] = loss
    return loss, scalar_statistics(stats)
