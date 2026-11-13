"""GroupDRO 源域风险目标；所有源域必须同时出现在逻辑 batch。"""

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
    # GDRO-2：log q_d ← log q_d + η sg(R_d)，η=.01；再做 log-sum-exp 归一化。
    with torch.no_grad():
        model.log_q.add_(0.01 * risks.detach())
        model.log_q.sub_(torch.logsumexp(model.log_q, 0))
    # GDRO-3：冻结 q 的梯度，用加权域风险更新分类网络。
    loss = (model.log_q.exp().detach() * risks).sum()
    stats["q"] = model.log_q.exp().tolist()

    stats["total"] = loss
    return loss, scalar_statistics(stats)
