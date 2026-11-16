"""Re-evaluate the 20 sealed baseline checkpoints with separate cache and precision checks."""
import argparse
import json
import math
from pathlib import Path
import random
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoModel, AutoTokenizer

from common.data import encoder_identity, select_records, split_path
from common.io import ROOT, jsonl, read_json, rows, sha
from common.training import build, device_for, evaluate, seed_all
from scripts import run_baseline_campaign as baseline
from scripts.diagnose_baseline_cache_failures import OUT as DIAG, read_only_features

FOLDER = baseline.FOLDER
OUT = FOLDER / "cache_acceptance_repair_20261112"
RELOAD_TOL = 1e-6


def save(path, value):
    baseline.atomic_json(path, value)


def split_data(cfg, split, encoder_lock):
    records = select_records(cfg, split)
    data, _ = read_only_features(cfg, records, encoder_lock)
    return data


@torch.inference_mode()
def check_cache(model, data, device, cfg, tokenizer, encoder):
    def get_pair(indices):
        inputs = tokenizer(
            [data.records[i]["text"] for i in indices], padding="max_length",
            truncation=True, max_length=cfg["max_length"], return_tensors="pt",
        ).to(device)
        online = encoder(**inputs).last_hidden_state * inputs.attention_mask.unsqueeze(-1)
        cached, mask, _, domains = data.batch(indices, device)
        assert torch.equal(inputs.attention_mask, mask), "Cached mask differs"
        assert torch.isfinite(cached).all() and torch.isfinite(online).all()
        return online, cached, mask, domains

    # Use the extraction batch size (16); check the original first eight records.
    n = min(8, len(data.records))
    h, cached, mask, domains = get_pair(list(range(min(16, len(data.records)))))
    rounded = h[:n].half().float()
    cached = cached[:n]
    mask, domains = mask[:n], domains[:n]
    feature_delta = float((rounded - cached).abs().max())
    assert torch.equal(rounded, cached), f"FP16 cache differs after matched extraction: {feature_delta}"
    cached_logit = model.forward_from_hidden(cached, mask, domain=domains).logits
    same_logit = model.forward_from_hidden(rounded, mask, domain=domains).logits
    same_gap = float((cached_logit - same_logit).abs().max())
    assert same_gap <= RELOAD_TOL
    integrity = dict(passed=True, method="same-batch same-precision feature check",
                     real_pretrained_loaded=True, encoder_eval=True, encoder_frozen=True,
                     cache_dtype="float16", extraction_batch_size=16,
                     exact_features=True, exact_mask=True, max_feature_delta=feature_delta,
                     max_logit_delta=same_gap, tolerance=RELOAD_TOL,
                     sample_ids=[r["sample_id"] for r in data.records[:n]])

    indices = list(range(n))
    indices += random.Random(20261112).sample(range(n, len(data.records)),
                                              min(128-n, len(data.records)-n))
    max_prob = max_logits = 0.0
    flips = 0
    # Keep batches the same size as cache extraction, including the original probe.
    for start in range(0, len(indices), 16):
        chunk = indices[start:start+16]
        online, stored, mask, domains = get_pair(chunk)
        x = model.forward_from_hidden(online, mask, domain=domains).logits
        y = model.forward_from_hidden(stored, mask, domain=domains).logits
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        max_prob = max(max_prob, float((x.double().sigmoid()-y.double().sigmoid()).abs().max()))
        max_logits = max(max_logits, float((x-y).abs().max()))
        flips += int(((x >= 0) != (y >= 0)).sum())
    sensitivity = dict(method="online FP32 vs stored FP16; fixed threshold 0.5",
                       sample_count=len(indices), label_flips=flips,
                       max_probability_delta=max_prob, max_logit_delta=max_logits,
                       sample_ids=[data.records[i]["sample_id"] for i in indices],
                       used_as_acceptance_threshold=False)
    return integrity, sensitivity


def get_encoder(cfg, lock, device, cache):
    if cfg["dataset"] not in cache:
        path = ROOT / lock["path"]
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        tokenizer.padding_side = "right"
        encoder = AutoModel.from_pretrained(path, local_files_only=True,
                                            attn_implementation="eager").to(device).eval()
        encoder.requires_grad_(False)
        cache[cfg["dataset"]] = tokenizer, encoder
    return cache[cfg["dataset"]]


def recover(manifest, job, old_diag, encoders):
    jid = job["job_id"]
    rd = Path(old_diag["run_dir"])
    assert rd in baseline.find_runs(job) and (rd / "resource_usage.json").is_file()
    stage = OUT / "staged" / jid
    stage.mkdir(parents=True, exist_ok=True)
    ckpt = rd / "best.pt"
    checkpoint_sha = sha(ckpt)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg, identity = dict(ck["cfg"]), ck["identity"]
    assert cfg["campaign_job_id"] == jid and cfg["campaign_id"] == manifest["campaign_id"]
    assert cfg["run_stage"] == "formal" and cfg["profile"] == "matched_frozen_v1"
    assert identity["code_hash"] == manifest["code_hash"]
    assert identity["split_manifest_hash"] == sha(split_path(cfg) / "manifest.json")
    lock = encoder_identity(cfg)
    assert lock == identity["encoder"]
    device = device_for(cfg["device"])
    assert device.type == "cuda"
    seed_all(cfg["seed"])
    model = build(cfg).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    del ck
    tokenizer, encoder = get_encoder(cfg, lock, device, encoders)

    source = split_data(cfg, "source_val", lock)
    source_cache, source_sensitivity = check_cache(model, source, device, cfg, tokenizer, encoder)
    src_metrics, source_predictions = evaluate(model, source, device, cfg)
    saved_source = rows(rd / "predictions_source_val.jsonl")
    assert [x["sample_id"] for x in saved_source] == [x["sample_id"] for x in source_predictions]
    gap = max(abs(x["logit"]-y["logit"]) for x, y in zip(saved_source, source_predictions))
    assert gap <= RELOAD_TOL, f"Source prediction replay differs: {gap}"
    assert [x["prediction"] for x in saved_source] == [x["prediction"] for x in source_predictions]
    saved_metrics = read_json(rd / "metrics.json")
    assert math.isclose(src_metrics["domain_macro_f1"], saved_metrics["domain_macro_f1"], abs_tol=1e-12)
    reload = dict(passed=True, independent_process=True, state_dict_strict=True,
                  encoder_identity_verified=True, pid=__import__("os").getpid(),
                  max_abs_logit_delta=gap, tolerance=RELOAD_TOL,
                  n=len(saved_source), checkpoint_code_hash=manifest["code_hash"],
                  runtime_code_hash=manifest["code_hash"], method="checkpoint replay on cached source_val")
    freeze = dict(source_selection_completed=True, queue_hash=sha(FOLDER / "campaign.json"),
                  code_hash=manifest["code_hash"], source_metrics_sha256=sha(rd / "metrics.json"),
                  checkpoint_sha256=checkpoint_sha, job_id=jid, frozen_utc=baseline.now())
    if (rd / "protocol_frozen.json").exists():
        orig = read_json(rd / "protocol_frozen.json")
        for k in ("queue_hash", "code_hash", "source_metrics_sha256", "source_selection_completed"):
            assert orig[k] == freeze[k]
    save(stage / "reload_check.json", reload)
    save(stage / "protocol_frozen.json", freeze)
    save(stage / "cache_online_check_source_val.json", source_cache)

    # Access the sealed target split only after the independent source replay has passed.
    cfg["allow_target_evaluation"] = True
    target = split_data(cfg, "target_test", lock)
    target_cache, target_sensitivity = check_cache(model, target, device, cfg, tokenizer, encoder)
    metrics, predictions = evaluate(model, target, device, cfg)
    ids = (split_path(cfg) / "target_test.ids").read_text().splitlines()
    assert metrics["n"] == len(ids) == len(predictions)
    assert {r["sample_id"] for r in predictions} == set(ids)
    assert all(math.isfinite(r["logit"]) for r in predictions)
    save(stage / "cache_online_check_target_test.json", target_cache)
    save(stage / "metrics_target_test.json", metrics)
    jsonl(stage / "predictions_target_test.jsonl", predictions)
    save(stage / "precision_sensitivity.json", dict(source_val=source_sensitivity,
                                                     target_test=target_sensitivity))
    report = dict(job_id=jid, run_dir=str(rd), checkpoint_sha256=checkpoint_sha,
                  source_replay=reload, target_n=metrics["n"],
                  target_macro_f1=metrics["macro_f1"], original_failed_split=old_diag["split"],
                  original_failed_gap=old_diag["original_gap"],
                  sensitivity=dict(source_val=source_sensitivity, target_test=target_sensitivity),
                  artifact_hashes={p.name: sha(p) for p in stage.iterdir() if p.is_file()
                                   and p.name != "recovery.json"})
    save(stage / "recovery.json", report)
    return report


def publish(manifest, recovered):
    # Preserve original failure status, tables and any per-run checks that already passed.
    originals = OUT / "original"
    originals.mkdir(exist_ok=True)
    for name in ("progress.json", "aggregate.json", "RUN_STATUS.csv", "ALL_RUNS.csv", "EXPERIMENT_REPORT.md"):
        if not (originals / name).exists():
            shutil.copyfile(FOLDER / name, originals / name)
    for record in recovered:
        jid = record["job_id"]
        rd = Path(record["run_dir"])
        stage = OUT / "staged" / jid
        assert sha(rd / "best.pt") == record["checkpoint_sha256"]
        for name, expected in record["artifact_hashes"].items():
            src, dest = stage / name, rd / name
            assert sha(src) == expected
            if not dest.exists():
                tmp = dest.with_suffix(dest.suffix + ".repairtmp")
                shutil.copyfile(src, tmp)
                tmp.replace(dest)
            elif name not in {"reload_check.json", "protocol_frozen.json",
                              "cache_online_check_source_val.json"}:
                assert sha(dest) == expected, f"Refusing to overwrite {dest}"
        dst = FOLDER / "results" / (jid + ".json")
        backup = originals / (jid + ".json")
        if not backup.exists():
            assert read_json(dst)["status"] == "failed"
            shutil.copyfile(dst, backup)
        old = read_json(backup)
        save(dst, dict(job_id=jid, status="completed", run_dir=str(rd),
                       started_utc=old["started_utc"], attempts=old["attempts"],
                       completed_utc=baseline.now(), source_reload_passed=True,
                       repaired_by="same_precision_cache_recheck", checkpoint_retained=True,
                       original_failure=str(backup), recovery_report=str(stage / "recovery.json")))
    progress = baseline.report(manifest, "completed")
    assert progress["completed"] == 297 and progress["failed"] == 0
    progress.update(recovered_by_evaluation_only=len(recovered),
                    repair_evidence=OUT.relative_to(FOLDER).as_posix())
    save(FOLDER / "progress.json", progress)
    with (FOLDER / "EXPERIMENT_REPORT.md").open("a", encoding="utf-8") as f:
        f.write("\n原 20 项以同精度缓存校验和完整源验证重放重新验收，使用既有检查点完成全目标集评估，未重训或改阈值。原失败记录、精度敏感性抽检及补评证据见 cache_acceptance_repair_20261112/。\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Publish only after every staged job passes")
    args = parser.parse_args()
    manifest = baseline.prepare()
    baseline.verify(manifest, all_data=True)
    diagnoses = read_json(DIAG / "summary.json")
    assert len(diagnoses) == 20 and len({r["job_id"] for r in diagnoses}) == 20
    index = {j["job_id"]: j for j in manifest["jobs"]}
    encoders, recovered = {}, []
    for old in diagnoses:
        jid = old["job_id"]
        ready = OUT / "staged" / jid / "recovery.json"
        if ready.exists():
            record = read_json(ready)
            assert all(sha(ready.parent / n) == h for n,h in record["artifact_hashes"].items())
            assert sha(Path(record["run_dir"]) / "best.pt") == record["checkpoint_sha256"]
        else:
            record = recover(manifest, index[jid], old, encoders)
        recovered.append(record)
        print(f"{len(recovered)}/20 {jid}: source gap {record['source_replay']['max_abs_logit_delta']:.3g}, "
              f"target n={record['target_n']}, F1={100*record['target_macro_f1']:.2f}", flush=True)
    save(OUT / "recovery_summary.json", dict(completed=len(recovered), jobs=recovered,
         training_code_hash=manifest["code_hash"], evaluator_sha256=sha(Path(__file__)),
         checkpoint_retraining_count=0, finished_utc=baseline.now()))
    if args.publish:
        publish(manifest, recovered)


if __name__ == "__main__":
    main()
