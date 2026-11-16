"""Run resumable paired experiments one GPU worker at a time."""

import argparse
import csv
import datetime
import os
import shutil
import subprocess
import sys

from .runtime import CAMPAIGN, ROOT, RUNS, load_archive, single_worker


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def report(plan, state, active=None):
    from common.io import read_json
    from .train import write_status

    done = []
    for job in plan["jobs"]:
        path = RUNS / job["id"] / "result.json"
        if path.exists():
            done.append(read_json(path))
    progress = dict(state=state, active_job=active, updated_utc=utc(), pid=os.getpid(),
                    completed=len(done), total=len(plan["jobs"]),
                    free_disk_gib=round(shutil.disk_usage(ROOT).free / 2**30, 2))
    write_status(CAMPAIGN / "progress.json", progress)
    if done:
        csv_path = CAMPAIGN / "PAIRED_RESULTS.csv"
        with csv_path.with_suffix(".tmp").open("w", newline="", encoding="utf-8-sig") as stream:
            out = csv.writer(stream)
            out.writerow(["job", "model", "dataset", "protocol", "domain", "seed", "variant", "frozen_campaign",
                          "frozen_job", "frozen_profile", "frozen_max_length", "finetune_profile",
                          "frozen_accuracy", "finetune_accuracy", "accuracy_delta_pp",
                          "frozen_macro_f1", "finetune_macro_f1", "macro_f1_delta_pp"])
            for row in done:
                for old in row["paired_frozen_runs"]:
                    mt = row["target_metrics"]
                    out.writerow([row["job"], row["model"], row["dataset"], row["protocol"], row["target"], row["seed"],
                                  old["variant"], old["campaign"], old["job"], old["profile"], old["max_length"],
                                  row["profile"], old["accuracy"], mt["accuracy"], 100*(mt["accuracy"]-old["accuracy"]),
                                  old["macro_f1"], mt["macro_f1"], 100*(mt["macro_f1"]-old["macro_f1"])])
        os.replace(csv_path.with_suffix(".tmp"), csv_path)
    return progress


def execute(plan):
    from .train import write_status

    def retire_checkpoints(job, rd):
        (rd / "last.pt").unlink(missing_ok=True)
        if not job["retain_best"]:
            (rd / "best.pt").unlink(missing_ok=True)

    with single_worker(RUNS / "campaign.lock"):
        for job in plan["jobs"]:
            jid = job["id"]
            rd = RUNS / jid
            if (rd / "result.json").exists():
                retire_checkpoints(job, rd)
                continue
            if shutil.disk_usage(ROOT).free < 29 * 2**30:
                report(plan, "disk_floor", jid)
                return 2
            report(plan, "running", jid)
            rd.mkdir(parents=True, exist_ok=True)
            for command in ("train-job", "evaluate-job"):
                if command == "train-job" and (rd / "training_complete.json").exists():
                    continue
                with (rd / (command + ".log")).open("a", encoding="utf-8") as log:
                    args = [sys.executable, "-u", "-m", "finetune_fulltext", command, jid]
                    log.write(f"\n{utc()} {command} {jid}\n")
                    log.flush()
                    p = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    write_status(rd / "worker.json", dict(pid=p.pid, command=command, started_utc=utc()))
                    rc = p.wait()
                if rc != 0:
                    report(plan, "worker_failed", jid)
                    return rc
            retire_checkpoints(job, rd)
        report(plan, "completed")
        return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "execute", "status", "train-job", "evaluate-job", "probe"])
    p.add_argument("job", nargs="?")
    a = p.parse_args()
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[k] = "1"
    load_archive()
    from .plan import load_plan, prepare

    if a.command == "prepare":
        plan = prepare()
        print(f"{len(plan['jobs'])} unique fine-tuning jobs, {plan['original_pairs']} paired frozen records, "
              f"{plan['retained_best']} retained best checkpoints.")
        return 0
    if a.command == "status":
        from common.io import read_json
        print(read_json(CAMPAIGN / "progress.json"))
        return 0
    if a.command == "probe":
        from .probe import probe
        probe()
        return 0
    plan = load_plan()
    if a.command == "execute":
        return execute(plan)
    from .train import evaluate_job, train_job

    job = next(j for j in plan["jobs"] if j["id"] == a.job)
    rd = RUNS / job["id"]
    with single_worker(rd / "worker.lock"):
        if not (rd / "result.json").exists():
            (train_job if a.command == "train-job" else evaluate_job)(plan, job, rd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
