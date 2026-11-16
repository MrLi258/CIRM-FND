"""Run the sealed B32 worker with Windows-compatible telemetry writes."""

from pathlib import Path
from collections import Counter
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulltext_status_io import install_writer


def main():
    from finetune_fulltext import __main__ as runner
    from finetune_fulltext.runtime import CAMPAIGN, RUNS, load_archive

    def setup():
        load_archive()
        from finetune_fulltext import train
        install_writer(train)
        if len(sys.argv) != 3 or sys.argv[1] not in ("train-job", "evaluate-job"):
            return
        job = sys.argv[2]
        from fulltext_baseline_autotune import install as install_baseline_tuning, install_variant

        if sys.argv[1] == "evaluate-job":
            install_variant(train, job)
            return
        install_baseline_tuning(train, job)
        path = CAMPAIGN / "mermaid_gate_memory_20261114/summary.json"
        if not path.is_file():
            return
        policy = json.loads(path.read_text(encoding="utf-8"))
        # The benchmark approves only its own split, model and tested phase.
        if policy["job"] != job or not policy["chosen"]:
            return
        from fulltext_memory_policy import retain_activations
        import torch

        limit = policy["chosen"]
        measured = policy["cases"][str(limit)]
        original = train.update
        counts = Counter()
        used = 0
        audit = RUNS / job / "mermaid_gate_retention.json"
        if audit.exists() and json.loads(audit.read_text(encoding="utf-8")).get("fallback"):
            return

        def update(model, stages, data, ids, device, stage, pair, scale, opt, trainable):
            nonlocal used
            call = (model, stages, data, ids, device, stage, pair, scale, opt, trainable)
            if stage != measured["stage"] or not trainable:
                return original(*call)
            retry = False
            # An OOM cannot be safely retried after optimizer.step. Leave recovery
            # to the last atomic epoch checkpoint in that rare case.
            try:
                with retain_activations(limit, 4.5, counts):
                    result = original(*call)
            except torch.cuda.OutOfMemoryError:
                retry = True
            if retry:
                train.write_status(audit, dict(fallback="oom_restart_checkpoint", limit=limit))
                raise SystemExit(86)
            used += 1
            if used == 1 or used % 50 == 0:
                train.write_status(audit, dict(stage=stage, limit=limit, applied_steps=used, **counts))
            return result

        train.update = update

    runner.load_archive = setup
    return runner.main()


if __name__ == "__main__":
    sys.exit(main())
