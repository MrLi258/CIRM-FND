"""Read-only reconstruction of the failed cache checks, with separate diagnostics."""
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from common.data import FeatureSet, LazyArrays, encoder_identity, select_records, split_path
from common.io import ROOT, read_json, rows, sha, write_json
from common.registry import build
from common.training import code_hash, device_for, evaluate, seed_all
from scripts.run_baseline_campaign import FOLDER, find_runs

OUT = FOLDER / "cache_failure_diagnostics_20261112"
TOL = 0.01


def read_only_features(cfg, records, lock):
    # Recompute the same sample keys as common.data.get_features. Never create a cache.
    import hashlib

    paths = []
    for r in records:
        identity = dict(encoder=lock, text=r["text"], length=cfg["max_length"],
                        dtype="float16", layer="last", special_tokens=True, right_padding=True)
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = ROOT / "cache/tokens" / digest[:2] / (digest + ".npz")
        assert path.is_file(), path
        paths.append(path)
    mapping = read_json(split_path(cfg) / "source_domain_mapping.json")
    return FeatureSet(records, LazyArrays(paths, "h"), LazyArrays(paths, "a"), mapping, None), paths


def failed_jobs(manifest):
    commands = rows(FOLDER / "commands.jsonl")
    for job in manifest["jobs"]:
        jid = job["job_id"]
        result = read_json(FOLDER / "results" / (jid + ".json"))
        if result["status"] != "failed":
            continue
        cmd = next(c for c in reversed(commands) if c["job_id"] == jid and c["returncode"])
        log = Path(cmd["log"])
        text = log.read_text(encoding="utf-8")
        assert "assert cache_delta < 0.01, cache_delta" in text
        original = float(re.findall(r"AssertionError: ([0-9.eE+-]+)\s*$", text, re.M)[-1])
        argv = cmd["argv"]
        split = "target_test" if "--split" in argv and argv[argv.index("--split") + 1] == "target_test" else "source_val"
        matches = find_runs(job)
        rd = Path(result["run_dir"]) if result.get("run_dir") else matches[-1]
        yield job, rd, split, original


@torch.no_grad()
def diagnose(job, rd, split, original, manifest, encoders):
    ck = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    identity = ck["identity"]
    assert identity["code_hash"] == manifest["code_hash"] == code_hash()
    assert identity["split_manifest_hash"] == sha(split_path(cfg) / "manifest.json")
    lock = encoder_identity(cfg)
    assert lock == identity["encoder"] and cfg["campaign_job_id"] == job["job_id"]
    if split == "target_test":
        frozen = read_json(rd / "protocol_frozen.json")
        assert frozen["source_selection_completed"] and frozen["queue_hash"] == sha(FOLDER / "campaign.json")
        assert frozen["source_metrics_sha256"] == sha(rd / "metrics.json")
        assert read_json(rd / "reload_check.json")["passed"]
        cfg["allow_target_evaluation"] = True
    records = select_records(cfg, split)
    data, paths = read_only_features(cfg, records, lock)
    device = device_for(cfg["device"])
    seed_all(cfg["seed"])
    model = build(cfg).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    if cfg["dataset"] not in encoders:
        tok = AutoTokenizer.from_pretrained(ROOT / lock["path"], local_files_only=True)
        tok.padding_side = "right"
        encoder = AutoModel.from_pretrained(ROOT / lock["path"], local_files_only=True,
                                            attn_implementation="eager").to(device).eval()
        encoder.requires_grad_(False)
        encoders[cfg["dataset"]] = tok, encoder
    tok, encoder = encoders[cfg["dataset"]]

    def encode(indices):
        inp = tok([records[i]["text"] for i in indices], padding="max_length", truncation=True,
                  max_length=cfg["max_length"], return_tensors="pt").to(device)
        return encoder(**inp).last_hidden_state * inp.attention_mask.unsqueeze(-1), inp.attention_mask

    def compare(indices, original_batch=False):
        online, online_mask = encode(indices)
        cached, mask, _, domains = data.batch(indices, device)
        assert torch.equal(online_mask, mask)
        half = online.half().float()
        inputs = {"online": online, "rounded": half, "cached": cached}
        if original_batch:
            online16, mask16 = encode(list(range(min(16, len(records)))))
            assert torch.equal(mask16[:len(indices)], mask)
            inputs["online16"] = online16[:len(indices)]
            inputs["rounded16"] = inputs["online16"].half().float()
        outputs = {name: model.forward_from_hidden(h, mask, domain=domains)
                   for name, h in inputs.items()}
        result = []
        for k, i in enumerate(indices):
            item = dict(index=i, sample_id=records[i]["sample_id"], tokens=int(mask[k].sum()),
                        logits={name: float(out.logits[k]) for name, out in outputs.items()},
                        feature_quant_max=float((online[k] - half[k]).abs().max()),
                        feature_cache_max=float((half[k] - cached[k]).abs().max()),
                        feature_quant_rmse=float((online[k] - half[k]).square().mean().sqrt()),
                        feature_cache_rmse=float((half[k] - cached[k]).square().mean().sqrt()),
                        representation_quant_linf=float((outputs["online"].aux["z"][k] -
                                                         outputs["rounded"].aux["z"][k]).abs().max()))
            if original_batch:
                item["feature_batch_context_max"] = float((online[k] - inputs["online16"][k]).abs().max())
                with np.load(paths[i]) as f:
                    assert f["h"].dtype == np.float16
            if cfg["model_id"] == "mermaid":
                item["mixture_prob"] = {name: float((out.aux["g"][k] * out.aux["expert_prob"][k]).sum())
                                        for name, out in outputs.items()}
                item["gate_max_delta"] = float((outputs["online"].aux["g"][k] - outputs["cached"].aux["g"][k]).abs().max())
            result.append(item)
        return result

    first = compare(list(range(min(8, len(records)))), original_batch=True)
    extra_ids = random.Random(20261112).sample(range(8, len(records)), min(120, len(records) - 8))
    extra = [r for i in range(0, len(extra_ids), 16) for r in compare(extra_ids[i:i+16])]
    def max_delta(batch, a, b):
        return max(abs(r["logits"][a] - r["logits"][b]) for r in batch)
    def flips(batch, a, b):
        return sum((r["logits"][a] >= 0) != (r["logits"][b] >= 0) for r in batch)
    result = dict(job_id=job["job_id"], split=split, run_dir=str(rd), original_gap=original,
                  measured_gap=max_delta(first, "online", "cached"),
                  quant_gap=max_delta(first, "online", "rounded"),
                  cache_residual=max_delta(first, "rounded", "cached"),
                  cache_residual_b16=max_delta(first, "rounded16", "cached"),
                  online_batch_gap=max_delta(first, "online", "online16"),
                  first8_flips=flips(first, "online", "cached"),
                  probe_n=len(first)+len(extra), probe_flips=flips(first+extra, "online", "cached"),
                  probe_max_gap=max_delta(first+extra, "online", "cached"),
                  rows=first+extra)
    if split == "source_val":
        # The original acceptance check aborted before doing this independent replay.
        _, replay = evaluate(model, data, device, cfg)
        saved = rows(rd / "predictions_source_val.jsonl")
        assert [r["sample_id"] for r in replay] == [r["sample_id"] for r in saved]
        result["source_replay"] = dict(n=len(saved),
                                      max_logit_gap=max(abs(x["logit"]-y["logit"]) for x,y in zip(saved,replay)),
                                      label_flips=sum(x["prediction"]!=y["prediction"] for x,y in zip(saved,replay)))
    return result


def main():
    manifest = read_json(FOLDER / "campaign.json")
    assert sha(FOLDER / "campaign.json") == (FOLDER / "campaign.sha256").read_text().strip()
    jobs = list(failed_jobs(manifest))
    assert len(jobs) == 20
    encoders, summary = {}, []
    for job, rd, split, original in jobs:
        result = diagnose(job, rd, split, original, manifest, encoders)
        write_json(OUT / (job["job_id"] + ".json"), result)
        small = {k: v for k, v in result.items() if k != "rows"}
        summary.append(small)
        print(json.dumps(small), flush=True)
    write_json(OUT / "summary.json", summary)


if __name__ == "__main__":
    main()
