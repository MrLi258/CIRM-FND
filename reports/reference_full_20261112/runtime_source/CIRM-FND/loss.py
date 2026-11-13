"""CIRM-FND 专属训练目标：Method 式 (6)–(7)、(13)–(23)。

与 model.py 分离的原因：推理不需要真假标签、领域标签或 donor。
仅当前 source_train batch 可参与配对；验证集和目标域不能传入这里。
"""

import torch
import torch.nn.functional as F
from common.modules import distribution, entropy, grl, js
from common.losses import scalar_statistics


def donors(y, d, generator):
    """从当前 batch 选同标签、不同源域 donor，返回索引和有效配对 mask。

    草稿 3.5.1 的同标签条件由计划固定为必选；无 donor 的 anchor 指向自身，
    但会从一致性项的平均中排除。独立 CPU generator 状态随 checkpoint 保存。
    """
    chosen, valid = [], []
    for i in range(len(y)):
        candidates = torch.where((y == y[i]) & (d != d[i]))[0].cpu()
        available = len(candidates) > 0
        valid.append(available)
        chosen.append(
            int(candidates[torch.randint(len(candidates), (1,), generator=generator)])
            if available
            else i
        )
    return torch.tensor(chosen, device=y.device), torch.tensor(valid, device=y.device)


def perturb(aux, a, index, alpha):
    """式 (14)–(15)：H~=sg(Hc+(1-α)Hs+α(1-M)u_donor)。

    u[index,None,:] 将 [B,h] 广播至 [B,L,h]，α 为 [B,1,1]。
    完整构造结果 detach；因此一致性不会沿构造路径改变 clean mask/donor。
    末尾再次乘 a，修正草稿广播可能把 donor 信息写入 padding 的问题。
    """
    hidden = (
        aux["hc"]
        + (1 - alpha) * aux["hs"]
        + alpha * (1 - aux["mask"]) * aux["u"][index, None, :]
    )
    return (hidden * a.unsqueeze(-1)).detach()


def objective(model, h, a, y, d, cfg, donor_rng, alpha_rng, scale=1.0):
    """式 (23) 的完整目标；scale 是公共训练器给出的辅助项预热系数。

    route 权重对应 λ_cf；prediction 权重对应 λ_cf·β；两项分别配置。
    领域损失都正号相加，对抗方向仅由 GRL 的 backward=-gradient 实现。
    """
    output = model.forward_from_hidden(h, a, return_aux=True, domain=d)
    bce = F.binary_cross_entropy_with_logits(
        output.logits.float(), y.float(), reduction="none"
    )
    loss = bce.mean()  # 式 (13)：主分类项不乘辅助调度 scale。
    stats = {"cls": loss}
    aux, weights = output.aux, cfg["loss"]

    # 式 (6)–(7)：领域相关分支的监督 + 候选不变分支的 GRL 对抗。
    stats["domain_specific"] = F.cross_entropy(model.specific(aux["u"]).float(), d)
    stats["domain_adv"] = F.cross_entropy(model.invariant(grl(aux["c"])).float(), d)
    index, valid = donors(y, d, donor_rng)
    alpha = torch.rand((len(y), 1, 1), generator=alpha_rng).to(h.device) * cfg.get(
        "alpha_max", 0.2
    )
    counterfactual = perturb(aux, a, index, alpha)
    route, prediction = loss.new_zeros(()), loss.new_zeros(())
    if valid.any() and (weights["route"] or weights["prediction"]):
        # 式 (16)–(19)：重走共享 mask/router/专家/classifier；不重跑编码器。
        perturbed = model.forward_from_hidden(counterfactual, a, True)
        # 式 (20)–(21)：clean 作为停止梯度参照，只在有效 donor anchors 上平均。
        route = js(aux["g"].detach(), perturbed.aux["g"])[valid].mean()
        prediction = js(
            distribution(output.logits).detach(), distribution(perturbed.logits)
        )[valid].mean()
        stats["prediction_delta"] = (
            (output.logits.sigmoid() - perturbed.logits.sigmoid()).abs().mean()
        )

    # 式 (22)：样本熵均值 - batch 平均门控的熵；允许为负，不取绝对值。
    specialization = entropy(aux["g"]).mean() - entropy(aux["g"].mean(0))
    stats.update(
        route=route,
        prediction=prediction,
        specialization=specialization,
        donor_ratio=valid.float().mean(),
        perturb_relative=(counterfactual - h).norm() / h.norm().clamp_min(1e-8),
        mask_mean=aux["mask"][a.bool()].mean(),
        mask_quantiles=torch.quantile(
            aux["mask"][a.bool()].detach(),
            torch.tensor([0.1, 0.5, 0.9], device=h.device),
        ).tolist(),
        expert_mean=aux["g"].mean(0).tolist(),
        sample_entropy=entropy(aux["g"]).mean(),
        batch_entropy=entropy(aux["g"].mean(0)),
    )
    # 式 (23)：保留固定加法顺序，便于重构前后逐位数值核对。
    for key in [
        "domain_specific",
        "domain_adv",
        "route",
        "prediction",
        "specialization",
    ]:
        contribution = scale * weights[key] * stats[key]
        stats["weighted_" + key] = contribution
        loss = loss + contribution
    stats["total"] = loss
    return loss, scalar_statistics(stats)
