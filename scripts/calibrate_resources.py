import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.training import *
from scripts.run_suite import queue


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="smoke_core_weibo21")
    p.add_argument("--hardware-profile")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    for c in queue(a.suite):
        hardware_config(c, a.hardware_profile)
        c["device"] = a.device
        d = device_for(a.device)
        data = get_features(c, select_records(c, "source_train"), d)
        if c["model_id"] == "m3fend":
            from common.reference import attach_auxiliary

            attach_auxiliary(data, c)
        if c["model_id"] in ["dear", "mermaid"]:
            raise ValueError(
                "multistage calibration runs within phase trainer before each actual stage"
            )
        print(c["model_id"], calibrate(c, data, d)["key"], flush=True)


if __name__ == "__main__":
    main()
