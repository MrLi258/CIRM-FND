"""Compare browser teaching arithmetic with PyTorch CE; no training/data access."""

import json
import os
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import torch.nn.functional as F

root = Path(__file__).resolve().parents[1]
script = """
import {domainLossExample} from './tools/model-atlas/domain-loss-math.mjs';
const cases=[];
for(const count of [2,3,8]) for(const p of [.01,.1,.5,.9,.99])
for(const weight of [0,.1]) for(const scale of [0,.5,1])
cases.push({count,p,weight,scale,...domainLossExample(count,p,weight,scale)});
console.log(JSON.stringify(cases));
"""
cases = json.loads(
    subprocess.check_output(
        ["node", "--input-type=module", "-e", script], cwd=root, text=True
    )
)
worst = 0.0
for case in cases:
    for dtype in [torch.float64, torch.float32]:
        p = torch.tensor(case["batchProbabilities"], dtype=dtype)
        z = torch.zeros(4, case["count"], dtype=dtype)
        z[:, 0] = torch.log(p * (case["count"] - 1) / (1 - p))
        z.requires_grad_()
        penalties = F.cross_entropy(
            z, torch.zeros(4, dtype=torch.long), reduction="none"
        )
        mean = penalties.mean()
        weighted = mean * case["weight"] * case["scale"]
        (grad,) = torch.autograd.grad(weighted, z)
        errors = [
            abs(mean.item() - case["mean"]),
            abs(weighted.item() - case["contribution"]),
            abs(grad[0, 0].item() - case["trueScoreGradient"]),
            max(abs(a - b) for a, b in zip(penalties.tolist(), case["penalties"])),
        ]
        error = max(errors)
        worst = max(worst, error)
        assert error < (1e-12 if dtype == torch.float64 else 1e-6), (
            case,
            dtype,
            errors,
        )
result = {
    "cases": len(cases),
    "dtypes": ["float64", "float32"],
    "max_absolute_error": worst,
    "passed": True,
    "training_steps": 0,
}
path = root / "reports/model_atlas/domain_lesson_math.json"
path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result))
