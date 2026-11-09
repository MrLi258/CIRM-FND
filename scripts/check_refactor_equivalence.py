"""Capture/compare deterministic model outputs, loss gradients and phase updates.

This uses synthetic mechanism fixtures only. Real source checkpoint verification
is separately performed by recheck_saved_runs.py; no target records are read.
"""

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from common.io import ROOT, write_json
from common.registry import DIRECTORIES, build
from common.training import config, optimizer, seed_all, code_hash
from common.objectives import objective
from common.multistage import DEARTrainer


def capture():
    results = {}
    configs = [
        config(Path(folder) / "configs/smoke.yaml") for folder in DIRECTORIES.values()
    ]
    configs += [
        config(path)
        for path in sorted((ROOT / "CIRM-FND/configs/ablations").glob("*.yaml"))
    ]
    for cfg in configs:
        seed_all(347)
        torch.set_num_threads(2)
        cfg = dict(cfg, h=16, num_domains=3)
        model = build(cfg)
        h = torch.randn(6, 12, 16)
        mask = (
            torch.arange(12)[None, :] < torch.tensor([12, 10, 8, 7, 5, 3])[:, None]
        ).long()
        labels = torch.tensor([0, 1, 0, 1, 0, 1])
        domains = torch.tensor([0, 0, 1, 1, 2, 2])
        kwargs = {"domain": domains}
        if cfg["model_id"] == "m3fend":
            kwargs["auxiliary"] = torch.randn(6, 222)
            model.memory.normal_()
        model.eval()
        with torch.no_grad():
            logits = model.forward_from_hidden(h, mask, **kwargs).logits.clone()
        model.train()
        donor = torch.Generator().manual_seed(901)
        alpha = torch.Generator().manual_seed(902)
        if cfg["model_id"] in ["dear", "mermaid", "m3fend"]:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model.forward_from_hidden(h, mask, **kwargs).logits, labels.float()
            )
        else:
            loss, _ = objective(
                model, h, mask, labels, domains, cfg, donor, alpha, scale=0.65
            )
        loss.backward()
        key = cfg["model_id"] + ":" + cfg.get("ablation", "default")
        results[key] = {
            "logits": logits,
            "loss": loss.detach().clone(),
            "state": copy.deepcopy(model.state_dict()),
            "gradients": {
                n: p.grad.clone()
                for n, p in model.named_parameters()
                if p.grad is not None
            },
        }
        if cfg["model_id"] == "dear":

            class Fixture:
                def batch(self, ids, device):
                    return h[ids], mask[ids], labels[ids], domains[ids]

            trainer = DEARTrainer(cfg, Fixture(), "cpu")
            for phase, _ in trainer.stages():
                trainer.setup(model, phase, {})
                opt = optimizer(model, cfg)
                for _ in range(2):
                    model.train()
                    opt.zero_grad()
                    value, _ = trainer.step(model, phase, list(range(6)), donor)
                    value.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            results[key]["two_phase_state"] = copy.deepcopy(model.state_dict())
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "reports/refactor"
    folder.mkdir(exist_ok=True)
    path = folder / "before_numerics.pt"
    current = capture()
    if args.capture:
        assert not path.exists(), "Preserve the existing pre-refactor baseline"
        torch.save({"code_hash": code_hash(), "results": current}, path)
        print("Captured", len(current), "model/ablation fixtures")
        return
    before = torch.load(path, weights_only=False)
    deltas = []

    def compare(left, right, name):
        if isinstance(left, dict):
            assert left.keys() == right.keys(), name
            for key in left:
                compare(left[key], right[key], name + "/" + key)
        else:
            assert left.shape == right.shape, name
            delta = (left.float() - right.float()).abs().max().item()
            assert torch.equal(left, right), (name, delta)
            deltas.append(delta)

    compare(before["results"], current, "fixture")
    write_json(
        folder / "NUMERICAL_EQUIVALENCE.json",
        {
            "passed": True,
            "fixtures": len(current),
            "tensors_compared": len(deltas),
            "max_absolute_difference": max(deltas),
            "before_code_hash": before["code_hash"],
            "after_code_hash": code_hash(),
            "comparison": "exact tensor equality on CPU",
        },
    )
    print("Exact equality:", len(current), "fixtures,", len(deltas), "tensors")


if __name__ == "__main__":
    main()
