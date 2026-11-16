"""Apply a measured memory policy to CIRM-FND training only."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finetune_fulltext.runtime import CAMPAIGN, RUNS, load_archive, single_worker
from fulltext_memory_policy import retain_activations


def main(job_id):
    load_archive()
    from finetune_fulltext.plan import load_plan
    from finetune_fulltext import train

    plan = load_plan()
    job = next(j for j in plan["jobs"] if j["id"] == job_id)
    cfg = job["cfg"]
    path = CAMPAIGN / "memory_policy.json"
    policy = json.loads(path.read_text(encoding="utf-8"))
    for filename, expected in policy["code_sha256"].items():
        if hashlib.sha256((ROOT / "scripts" / filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Memory policy implementation changed")
    params = policy["datasets"][cfg["dataset"]]
    assert cfg["model_id"] in policy["models"] and cfg["encoder_token_budget"] == 2048
    rd = RUNS / job_id
    with single_worker(rd / "worker.lock"):
        if (rd / "result.json").exists():
            return
        audit = rd / "activation_retention.json"
        audit_data = dict(version=policy["version"], **params, batches_this_launch=0)
        train.write_status(audit, audit_data)
        original = train.update
        counts = Counter()
        batches = 0

        def update(*args, **kwargs):
            nonlocal batches
            with retain_activations(params["retain_limit"], params["reserve_gib"], counts):
                result = original(*args, **kwargs)
            batches += 1
            if batches == 1 or batches % 50 == 0:
                train.write_status(audit, dict(audit_data, **counts) | {"batches_this_launch": batches})
            return result

        train.update = update
        try:
            train.train_job(plan, job, rd)
        except torch.cuda.OutOfMemoryError as e:
            print(f"Activation retention ran out of memory; retry from the last epoch with recomputation: {e}",
                  flush=True)
            audit_data["fallback"] = "cuda_out_of_memory"
            return 86
        finally:
            train.write_status(audit, dict(audit_data, **counts) | {"batches_this_launch": batches})


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
