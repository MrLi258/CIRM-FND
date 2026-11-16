"""DEAR 专属阶段、采样、冻结参数与训练目标。

公共 common.multistage 仅负责阶段运行、资源校准、验证、保存和恢复。
具体公式与阶段清单见 docs/FORMULAS.md。
"""

import torch
import torch.nn.functional as F


class DEARTrainer:
    def __init__(self, cfg, train, device):
        self.cfg = cfg
        self.train = train
        self.device = device

    def stages(self):
        return [("representation_cp", None), ("refinement", None)]

    def setup(self, model, stage, assets):
        # 阶段切换清除所有旧梯度，避免冻结参数的残留梯度影响新阶段裁剪。
        model.zero_grad(set_to_none=True)
        model.requires_grad_(True)
        if stage == "refinement":
            # Paper explicitly refines generators with trained discriminators fixed.
            model.requires_grad_(False)
            model.content_generator.requires_grad_(True)
            model.event_generator.requires_grad_(True)

    def step(self, model, stage, ids, generator):
        h, a, y, d = self.train.batch(ids, self.device)
        out = model.forward_from_hidden(h, a, True)
        c = out.aux["c"]
        e = out.aux["e"]
        if stage == "representation_cp":
            cp, ep, index = model.cross_perturb(c, e, generator)
            # 式 (5)/(7)：两条扰动路径的真假 CE；交叉路径使用配对样本标签。
            cls = F.cross_entropy(model.content_discriminator(cp), y) + F.cross_entropy(
                model.content_discriminator(ep), y[index]
            )
            dom = F.cross_entropy(model.event_discriminator(ep), d) + F.cross_entropy(
                model.event_discriminator(cp), d[index]
            )
            # 式 (8)：L_rep=L_auth + .4 L_event。
            loss = cls + 0.4 * dom
            stats = {
                "authenticity": cls.item(),
                "event": dom.item(),
                "lambda1": 0.4,
                "cp_delta": (cp - c).norm().item(),
            }
        else:
            model.content_discriminator.eval()
            model.event_discriminator.eval()
            # 式 (9)：正确分支保持正确标签，discriminators 与编码投影冻结。
            keep = F.cross_entropy(model.content_discriminator(c), y) + F.cross_entropy(
                model.event_discriminator(e), d
            )
            # 式 (10)：另一分支用均匀随机真假/领域标签混淆；随机状态须保存。
            yr = torch.randint(2, (len(y),), generator=generator).to(y.device)
            dr = torch.randint(
                self.cfg["num_domains"], (len(y),), generator=generator
            ).to(y.device)
            confuse = F.cross_entropy(
                model.content_discriminator(e), yr
            ) + F.cross_entropy(model.event_discriminator(c), dr)
            # 式 (11)：L_refine=.6 L_keep + .4 L_confuse，仅两 generator 更新。
            loss = 0.6 * keep + 0.4 * confuse
            stats = {
                "retention": keep.item(),
                "cross_random_label": confuse.item(),
                "lambda2": 0.6,
            }
        return loss, stats
