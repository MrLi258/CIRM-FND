"""MERMAID 专属阶段、采样、冻结参数与训练目标。

公共 common.multistage 仅负责阶段运行、资源校准、验证、保存和恢复。
具体公式与阶段清单见 docs/FORMULAS.md。
"""

import torch
import torch.nn.functional as F
import random
import importlib.util
from common.modules import mean_pool
from common.io import ROOT


class MERMAIDTrainer:
    def __init__(self, cfg, train, device):
        self.cfg = cfg
        self.train = train
        self.device = device
        self.domains = sorted(train.mapping, key=train.mapping.get)
        self.partition = {}
        # 仅在 source_train 内按域/类别分成互斥 base/adapt 子集，固定划分 seed=2021。
        rng = random.Random(2021)
        for domain in self.domains:
            groups = {
                y: [
                    i
                    for i, r in enumerate(train.records)
                    if r["domain"] == domain and r["class_id"] == y
                ]
                for y in [0, 1]
            }
            base = []
            adapt = []
            for items in groups.values():
                rng.shuffle(items)
                n = max(1, len(items) // 2)
                adapt += items[:n]
                base += items[n:]
            assert base and adapt
            self.partition[domain] = {"base": base, "adapt": adapt}

    def stages(self):
        return (
            [("base", (i, i)) for i in range(len(self.domains))]
            + [
                ("adapt", (i, j))
                for i in range(len(self.domains))
                for j in range(len(self.domains))
                if i != j
            ]
            + [("merge", None), ("gate_domain", None), ("gate_joint", None)]
        )

    def setup(self, model, stage, assets, pair=None):
        # 阶段切换清空残留梯度；每一阶段由公共生命周期创建独立 optimizer。
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
        if stage in ["base", "adapt"]:
            i, j = pair
            if stage == "adapt":
                model.experts[i].load_state_dict(assets[f"base_{i}"]["state"])
            model.experts[i].requires_grad_(True)
        elif stage in ["gate_domain", "gate_joint"]:
            model.pre_gate.requires_grad_(True)
            model.domain_detector.requires_grad_(True)
            if stage == "gate_joint":
                model.gate.requires_grad_(True)

    def select(self, stage, pair, rng):
        if stage in ["base", "adapt"]:
            i, j = pair
            pool = self.partition[self.domains[j]][
                "base" if stage == "base" else "adapt"
            ]
            return rng.choices(pool, k=16)
        out = []
        remainder = self.cfg["batch_size"] % len(self.domains)
        extra = set(rng.sample(self.domains, remainder)) if self.cfg.get("seen_balanced") and remainder else set()
        for d in self.domains:
            out += rng.choices(
                self.partition[d]["adapt"],
                k=self.cfg["batch_size"] // len(self.domains) + (d in extra),
            )
        return out

    def step(self, model, stage, ids, generator, pair=None):
        h, a, y, d = self.train.batch(ids, self.device)
        if stage in ["base", "adapt"]:
            expert = model.experts[pair[0]]
            logits = expert(mean_pool(h, a))
            pool = self.partition[self.domains[pair[1]]][
                "base" if stage == "base" else "adapt"
            ]
            labels = torch.tensor(
                [self.train.records[i]["class_id"] for i in pool], device=y.device
            )
            counts = torch.bincount(labels, minlength=2).clamp_min(1)
            # 式 (1)：当前训练子集的类权重 N/(2N_y)，不读取 source_val/target 统计。
            weights = len(pool) / (2 * counts.float())
            bce = (
                F.binary_cross_entropy_with_logits(logits, y.float(), reduction="none")
                * weights[y]
            ).mean()
            # 式 (1)：专家 L1 系数固定 1e-5（适配选择），与 AdamW weight_decay 不同。
            l1 = sum(p.abs().sum() for p in expert.parameters()) * 1e-5
            # 式 (1) 专家目标：类别加权 BCE + L1；此处尚未训练 gate。
            return bce + l1, {"bce": bce.item(), "l1": l1.item()}
        out = model.forward_from_hidden(h, a, True)
        dom = F.cross_entropy(out.aux["domain_logits"], d)
        if stage == "gate_domain":
            probs = out.aux["domain_logits"].softmax(-1)
            # 式 (2)：confidence 正则；总域预训练目标为 CE - .1*penalty。
            penalty = (0.5 - (0.5 - probs).abs()).sum(-1).mean()
            return dom - 0.1 * penalty, {
                "domain_ce": dom.item(),
                "confidence_regularizer": penalty.item(),
            }
        bce = F.binary_cross_entropy_with_logits(out.logits, y.float())
        # 式 (3)–(7)：按专家误差和 gate 权重构造专家选择项。
        error = (y[:, None] - out.aux["expert_prob"]).abs()
        g = out.aux["g"]
        expert_loss = (error * g + (1 - error) * (1 - g)).mean()
        l1 = (
            sum(p.abs().sum() for n, p in model.named_parameters() if p.requires_grad)
            * 1e-5
        )
        # 门控联合目标：BCE + L1 + .5 L_expert + .1 L_domain。
        return bce + l1 + 0.5 * expert_loss + 0.1 * dom, {
            "bce": bce.item(),
            "expert": expert_loss.item(),
            "gate_l1": l1.item(),
            "domain_ce": dom.item(),
        }

    def merge(self, model, assets, rd):
        spec = importlib.util.spec_from_file_location(
            "mermaid_ties", ROOT / "third_party/MERMAID/utils/merging.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        lineage = []
        for j in range(len(self.domains)):
            base = assets[f"base_{j}"]
            parents = [
                assets[f"adapt_{i}_{j}"] for i in range(len(self.domains)) if i != j
            ]
            # 作者 TIES：K=35%，dis-mean，λ=1；destination base_j 为任务向量基准。
            merged = mod.get_models(
                base["state"],
                [a["state"] for a in parents],
                K=35,
                merge_func="dis-mean",
                _lambda=1,
            )
            model.experts[j].load_state_dict(merged)
            meta = {
                "stage": "merge",
                "domain": self.domains[j],
                "parents": [base["metadata"]] + [v["metadata"] for v in parents],
                "merge": "TIES task-vectors against destination base",
                "K": 35,
                "lambda": 1,
                "source_domains": self.domains,
                "target_domain_excluded": self.cfg["target_domain"],
            }
            torch.save({"state": merged, "metadata": meta}, rd / f"merged_{j}.pt")
            lineage.append(meta)
        return lineage
