"""Reference B=32 source-subset probe; no target evaluation or formal training."""

import copy
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from common.io import ROOT, read_json, write_json
from common.data import get_features, select_records, split_path
from common.reference import attach_auxiliary
from common.registry import build
from common.training import config, device_for, seed_all, calibrate, evaluate


def main():
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    results = []
    for directory in ["MDFEND", "M3FEND"]:
        cfg = config(directory + "/configs/smoke.yaml")
        cfg.update(batch_size=32, run_stage="formal")
        seed_all(cfg["seed"])
        device = device_for("auto")
        train = get_features(cfg, select_records(cfg, "source_train"), device)
        val = get_features(cfg, select_records(cfg, "source_val"), device)
        if cfg["model_id"] == "m3fend":
            attach_auxiliary(train, cfg)
            attach_auxiliary(val, cfg)
        calibrated = calibrate(cfg, train, device)
        # Existing best weights allow validation timing without selecting a new model.
        run = next(
            r
            for r in read_json(ROOT / "reports/RUN_INDEX.json")
            if r["model_id"] == cfg["model_id"]
        )
        checkpoint = torch.load(
            ROOT / run["checkpoint"], map_location="cpu", weights_only=False
        )
        model = build(cfg).to(device)
        model.load_state_dict(checkpoint["model"], strict=True)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        evaluate(model, val, device, cfg)
        torch.cuda.synchronize(device)
        validation_seconds = time.perf_counter() - start
        sp = split_path(cfg)
        ntrain = len((sp / "source_train.ids").read_text().splitlines())
        nval = len((sp / "source_val.ids").read_text().splitlines())
        results.append(
            {
                "model_id": cfg["model_id"],
                "calibration": calibrated,
                "probe_source_train_n": len(train.records),
                "probe_source_val_n": len(val.records),
                "full_source_train_n": ntrain,
                "full_source_val_n": nval,
                "source_validation_subset_seconds": validation_seconds,
                "estimated_20epoch_training_seconds": 20
                * math.ceil(ntrain / 32)
                * calibrated["seconds_per_step"],
                "estimated_20epoch_validation_seconds": 20
                * nval
                / len(val.records)
                * validation_seconds,
                "caveat": "B32 steps on existing real source subset; full validation scaled linearly. M3FEND full KMeans initialization not measured. Not a full formal run.",
            }
        )
        del model, checkpoint, train, val
        torch.cuda.empty_cache()
        print(directory, "B32 probe passed", flush=True)
    write_json(
        ROOT / "reports/refactor/REFERENCE_RESOURCE_PROBES.json",
        {"passed": True, "target_accessed": False, "runs": results},
    )


if __name__ == "__main__":
    main()
