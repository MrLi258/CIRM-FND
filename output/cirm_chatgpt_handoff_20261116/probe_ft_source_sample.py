"""Low-priority CPU read-only checkpoint inference on balanced source-val samples."""

import hashlib
import itertools
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("ft_source_sample_probe.json")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
sys.path.insert(0, str(ROOT))

import psutil
import torch
import torch.nn.functional as F

from finetune_fulltext.runtime import load_archive

SEED = 20261116
BATCH = 8
JOBS = (
    ("000_weibo21_cirm_fnd_disasters_2021", 8),
    ("027_en3_cirm_fnd_covid_2021", 32),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stat(xs):
    xs = sorted(xs)
    return {
        "mean": statistics.mean(xs),
        "median": statistics.median(xs),
        "min": xs[0],
        "max": xs[-1],
    }


def entropy(ps):
    return sum(-p * math.log(p) for p in ps if p > 0)


def gate_summary(rows):
    gates = [r["gate"] for r in rows]
    means = [statistics.mean(w) for w in zip(*gates)]
    n = len(rows)
    top1 = [
        sum(max(range(len(g)), key=g.__getitem__) == e for g in gates) / n
        for e in range(len(gates[0]))
    ]
    h = entropy(means)
    return {
        "gate_mean": means,
        "top1_share": top1,
        "largest_top1_share": max(top1),
        "sample_entropy_nats": statistics.mean(map(entropy, gates)),
        "aggregate_entropy_nats": h,
        "effective_experts": math.exp(h),
    }


def summarize(rows, domains):
    by_domain = {}
    for d in domains:
        rr = [r for r in rows if r["source_domain"] == d]
        by_domain[d] = {
            "n": len(rr),
            "domain_head_recall": {
                head: statistics.mean(r[head + "_prediction"] == d for r in rr)
                for head in ("specific", "invariant")
            },
            "mask_mean": sum(r["mask_sum"] for r in rr) / sum(r["token_count"] for r in rr),
            "mask_over_095_fraction": sum(r["mask_over_095_count"] for r in rr)
            / sum(r["token_count"] for r in rr),
            "c_u_cosine": stat([r["c_u_cosine"] for r in rr]),
            "router": gate_summary(rr),
        }
    pairs = {}
    for a, b in itertools.combinations(range(len(rows[0]["expert_standalone_logits"])), 2):
        x, y = zip(
            *((r["expert_standalone_logits"][a], r["expert_standalone_logits"][b]) for r in rows)
        )
        pairs[f"{a}-{b}"] = {
            "logit_pearson": statistics.correlation(x, y) if min(max(x)-min(x), max(y)-min(y)) > 0 else None,
            "decision_agreement": statistics.mean((u >= 0) == (v >= 0) for u, v in zip(x, y)),
        }
    return {
        "per_domain": by_domain,
        "domain_head_macro_accuracy": {
            head: statistics.mean(x["domain_head_recall"][head] for x in by_domain.values())
            for head in ("specific", "invariant")
        },
        "domain_head_uniform_reference": 1 / len(domains),
        "mask_mean": sum(r["mask_sum"] for r in rows) / sum(r["token_count"] for r in rows),
        "mask_over_095_fraction": sum(r["mask_over_095_count"] for r in rows)
        / sum(r["token_count"] for r in rows),
        "c_u_cosine": stat([r["c_u_cosine"] for r in rows]),
        "router": gate_summary(rows),
        "shared_classifier_on_individual_expert_outputs": pairs,
        "max_absolute_mixture_logit_reconstruction_error": max(
            abs(r["cpu_logit"] - sum(a*b for a, b in zip(r["gate"], r["expert_standalone_logits"])))
            for r in rows
        ),
        "saved_gpu_vs_cpu": {
            "absolute_logit_difference": stat([abs(r["cpu_logit"] - r["saved_gpu_logit"]) for r in rows]),
            "decision_agreement": statistics.mean((r["cpu_logit"] >= 0) == r["saved_gpu_decision"] for r in rows),
            "decision_flips": [r["sample_id"] for r in rows if (r["cpu_logit"] >= 0) != r["saved_gpu_decision"]],
        },
    }


@torch.inference_mode()
def run(job_id, per_domain):
    from common.data import encoder_identity, select_records, split_path
    from finetune_fulltext.encoding import Documents
    from finetune_fulltext.heads import cirm_loss, grouped
    from finetune_fulltext.train import Model

    rd = ROOT / "outputs" / "finetune_fulltext_v1" / job_id
    ckpath = rd / "best.pt"
    ck = torch.load(ckpath, map_location="cpu", mmap=True, weights_only=False)
    cfg = ck["cfg"]
    assert cfg["model_id"] == "cirm_fnd" and cfg["seed"] == 2021
    result = read(rd / "result.json")
    digest = sha(ckpath)
    assert result["best_sha256"] == digest
    assert result["training"]["selected_step"] == ck["step"]
    assert result["training"]["identity"] == ck["identity"]
    split = split_path(cfg)
    assert ck["identity"]["split"]["source_val.jsonl"] == sha(split / "source_val.jsonl")
    saved = {r["sample_id"]: r for r in read_jsonl(rd / "predictions_source_val.jsonl")}
    all_records = select_records(cfg, "source_val")
    assert set(saved) == {r["sample_id"] for r in all_records}
    mapping = read(split / "source_domain_mapping.json")
    domains = sorted(mapping, key=mapping.get)
    rng = random.Random(SEED)
    selected = []
    for domain in domains:
        pool = sorted((r for r in all_records if r["domain"] == domain), key=lambda r: r["sample_id"])
        selected.extend(rng.sample(pool, per_domain))
    lock = encoder_identity(cfg)
    assert lock == ck["identity"]["encoder"]
    model = Model(cfg, lock).to("cpu").eval()
    model.load_state_dict(ck["model"], strict=True)
    assert next(model.parameters()).device.type == "cpu"
    assert next(model.parameters()).dtype == torch.float32
    assert not torch.is_grad_enabled()
    body = model.encoder.tokenize([r["text"] for r in selected])
    assert [len(ids) for ids in body] == [saved[r["sample_id"]]["body_tokens"] for r in selected]
    print(f"START {job_id}: n={len(selected)}, body_tokens={sum(map(len, body))}, longest={max(map(len, body))}", flush=True)
    rows = []
    doc_embeddings = []
    for start in range(0, len(selected), BATCH):
        enc = model.encoder(body[start:start+BATCH])
        doc_embeddings.extend(enc.tokens)

        def forward(h, a):
            return model.head.forward_from_hidden(h, a, True)

        for ix, (out, offset, valid) in enumerate(grouped(enc, forward), start):
            sample = selected[ix]
            old = saved[sample["sample_id"]]
            assert (old["domain"], old["label"]) == (sample["domain"], sample["class_id"])
            assert valid == len(body[ix]) + model.encoder.special
            mask, c, u, g, experts = (out.aux[k][offset] for k in ("mask", "c", "u", "g", "e"))
            mask = mask[:valid].flatten()
            rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "source_domain": sample["domain"],
                    "label": sample["class_id"],
                    "body_tokens": len(body[ix]),
                    "token_count": valid,
                    "mask_sum": mask.sum().item(),
                    "mask_over_095_count": int((mask > .95).sum()),
                    "c_u_cosine": F.cosine_similarity(c, u, dim=0).item(),
                    "specific_prediction": domains[int(model.head.specific(u).argmax())],
                    "invariant_prediction": domains[int(model.head.invariant(c).argmax())],
                    "gate": g.tolist(),
                    "expert_standalone_logits": model.head.classifier(experts).flatten().tolist(),
                    "cpu_logit": out.logits[offset].item(),
                    "saved_gpu_logit": old["logit"],
                    "saved_gpu_decision": old["prediction"],
                }
            )
        print(f"PROGRESS {job_id}: {len(rows)}/{len(selected)}", flush=True)
    donor_rng = torch.Generator().manual_seed(SEED)
    alpha_rng = torch.Generator().manual_seed(SEED+1)
    cf_result = []
    for b in range(2):
        # Half of each source domain enters each of the two 32-document batches.
        half = per_domain//2
        inds = [k*per_domain + b*half + i for i in range(half) for k in range(len(domains))]
        docs = Documents([doc_embeddings[i] for i in inds])
        y = torch.tensor([selected[i]["class_id"] for i in inds])
        d = torch.tensor([mapping[selected[i]["domain"]] for i in inds])
        _, measures = cirm_loss(model.head, docs, y, d, cfg, donor_rng, alpha_rng, 1.0)
        cf_result.append({"ids": [selected[i]["sample_id"] for i in inds], "stat": measures})
    return {
        "job": job_id,
        "profile": result["profile"],
        "dataset": result["dataset"],
        "target": result["target"],
        "training_seed": cfg["seed"],
        "logical_training_batch": cfg["batch_size"],
        "checkpoint": ckpath.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": digest,
        "selected_step": ck["step"],
        "source_val_predictions_sha256": sha(rd / "predictions_source_val.jsonl"),
        "split_manifest": (split / "manifest.json").relative_to(ROOT).as_posix(),
        "split_manifest_sha256": sha(split / "manifest.json"),
        "sample_n": len(rows),
        "examples_per_source_domain": per_domain,
        "selected_ids_and_stats_in_order": rows,
        "stats": summarize(rows, domains),
        "counterfactual_replay": {
            "alpha_max": cfg.get("alpha_max", .2),
            "donor_seed": SEED,
            "alpha_seed": SEED+1,
            "reduction": "arithmetic mean over two source-domain-balanced batches of 32 documents",
            "means": {key: statistics.mean(b["stat"][key] for b in cf_result)
                      for key in ("perturb_relative", "route", "prediction", "prediction_delta", "donor_ratio", "cls")
                      if all(key in b["stat"] for b in cf_result)},
            "batches": cf_result,
        },
    }


def main():
    p = psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    load_archive()
    result = {
        "scope": "Read-only sample inference of two retained full-text CIRM-FND best checkpoints, source validation only, no optimizer or fitting.",
        "limits": (
            "CPU FP32 differs from formal GPU encoder BF16 autocast. Results describe the small domain-balanced sample, "
            "not a full-fold estimate. Domain heads are the original jointly trained heads, not independent probes. "
            "Expert correlations use counterfactual standalone scores from the shared final linear classifier, not a deployed decision."
        ),
        "rng_seed": SEED,
        "sampling": "Per run fresh Python Random; within source domains in mapping order, sort by sample_id and take random sample without replacement.",
        "encoder_documents_per_call": BATCH,
        "token_measure": "All body tokens plus two document boundary tokens. Temporary internal chunk boundaries discarded.",
        "process_priority": str(p.nice()),
        "torch": str(torch.__version__),
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "runs": [],
    }
    for job_id, per_domain in JOBS:
        result["runs"].append(run(job_id, per_domain))
        temp = OUT.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        temp.replace(OUT)


if __name__ == "__main__":
    main()
