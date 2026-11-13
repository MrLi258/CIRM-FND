import argparse, torch
import os
from pathlib import Path
from common.io import ROOT, sha, rows, write_json, jsonl
from common.data import encoder_identity, split_path, select_records, get_features
from common.registry import build
from common.training import seed_all, device_for, code_hash, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument(
        "--split", choices=["source_val", "target_test"], default="source_val"
    )
    p.add_argument("--reload-check", action="store_true")
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument(
        "--allow-code-change",
        action="store_true",
        help="Explicit compatibility check only; does not permit incompatible training resume",
    )
    a = p.parse_args()
    rd = Path(a.run_dir)
    ck = torch.load(rd / a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    seed_all(cfg["seed"])
    device = device_for(cfg["device"])
    runtime_hash = code_hash()
    code_changed = runtime_hash != ck["identity"]["code_hash"]
    assert encoder_identity(cfg) == ck["identity"]["encoder"]
    assert (
        sha(split_path(cfg) / "manifest.json") == ck["identity"]["split_manifest_hash"]
    )
    assert not code_changed or (
        a.allow_code_change and a.reload_check and a.split == "source_val"
    ), "evaluation source code changed; use explicit --reload-check --allow-code-change for source-only compatibility verification"
    if a.split == "target_test":
        assert (
            cfg["run_stage"] == "formal" and (rd / "protocol_frozen.json").exists()
        ), "target evaluation requires frozen formal run"
        cfg["allow_target_evaluation"] = True
    rr = select_records(cfg, a.split)
    data = get_features(cfg, rr, device)
    model = build(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    if cfg["model_id"] == "m3fend":
        from common.reference import attach_auxiliary

        attach_auxiliary(data, cfg)
    # Always reload actual shared pretrained parameters in this independent process.
    from transformers import AutoModel, AutoTokenizer

    lock = encoder_identity(cfg)
    encoder = (
        AutoModel.from_pretrained(
            ROOT / lock["path"], local_files_only=True, attn_implementation="eager"
        )
        .to(device)
        .eval()
    )
    encoder.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(ROOT / lock["path"], local_files_only=True)
    tok.padding_side = "right"
    idx = list(range(min(16, len(rr))))
    inputs = tok(
        [rr[i]["text"] for i in idx],
        padding="max_length",
        truncation=True,
        max_length=cfg["max_length"],
        return_tensors="pt",
    ).to(device)
    model.eval()
    with torch.no_grad():
        online = encoder(**inputs).last_hidden_state * inputs.attention_mask.unsqueeze(
            -1
        )
        cached, mask, _, domains = data.batch(idx, device)
        kw = {"domain": domains}
        if cfg["model_id"] == "m3fend":
            kw["auxiliary"] = data.auxiliary_batch(idx, device)
        assert torch.equal(inputs.attention_mask, mask), "Cache mask mismatch"
        n = min(8, len(idx))
        # Cache materialization uses encoder batches of 16. If a sample was
        # first cached in a short final batch, reproduce that original shape.
        ref = online[:n].half().float()
        ok = (ref == cached[:n]).flatten(1).all(1)
        if not ok.all():
            # Packed context changes the kernel shape only; keep sample tokens
            # and masks unchanged, and require an exact FP16 vector match.
            for i in (~ok).nonzero().flatten().tolist():
                for size in range(1, 17):
                    if size == len(idx):
                        continue
                    probe = {k: v[i:i+1].repeat(size, 1) for k, v in inputs.items()}
                    h = encoder(**probe).last_hidden_state[:1] * probe["attention_mask"][:1].unsqueeze(-1)
                    if torch.equal(h.half().float()[0], cached[i]):
                        ref[i].copy_(h.half().float()[0])
                        ok[i] = True
                        break
        assert ok.all(), f"Same-precision cache mismatch in probe samples: {(~ok).nonzero().flatten().tolist()}"
        kw8 = {k: v[:n] for k, v in kw.items()}
        raw = model.forward_from_hidden(online[:n], mask[:n], **kw8).logits
        quantized = model.forward_from_hidden(cached[:n], mask[:n], **kw8).logits
        same = model.forward_from_hidden(ref, mask[:n], **kw8).logits
        assert torch.isfinite(raw).all() and torch.isfinite(same).all() and torch.isfinite(quantized).all()
        cache_delta = (same - quantized).abs().max().item()
        assert cache_delta <= 1e-6, cache_delta
        precision_delta = (raw.double().sigmoid() - quantized.double().sigmoid()).abs().max().item()
        precision_flips = int(((raw >= 0) != (quantized >= 0)).sum())
    write_json(
        rd / "cache_online_check.json",
        {
            "passed": True,
            "real_pretrained_loaded": True,
            "encoder_eval": not encoder.training,
            "encoder_frozen": not any(p.requires_grad for p in encoder.parameters()),
            "max_logit_delta": cache_delta,
            "method": "same-precision exact FP16 features",
            "tolerance": 1e-6,
            "exact_features": True,
            "sample_ids": [rr[i]["sample_id"] for i in idx[:n]],
            "precision_sensitivity": {"max_probability_delta": precision_delta,
                                      "label_flips": precision_flips, "sample_count": n},
        },
    )
    del encoder
    torch.cuda.empty_cache()
    mt, pr = evaluate(model, data, device, cfg)
    if a.reload_check:
        before = rows(rd / "predictions_source_val.jsonl")
        assert [r["sample_id"] for r in before] == [r["sample_id"] for r in pr]
        diff = max(abs(r["logit"] - s["logit"]) for r, s in zip(before, pr))
        assert diff <= 1e-6, diff
        write_json(
            rd / "reload_check.json",
            {
                "passed": True,
                "independent_process": True,
                "pid": os.getpid(),
                "max_abs_logit_delta": diff,
                "tolerance": 1e-6,
                "encoder_identity_verified": True,
                "state_dict_strict": True,
                "exit_status": 0,
                "checkpoint_code_hash": ck["identity"]["code_hash"],
                "runtime_code_hash": runtime_hash,
                "explicit_code_compatibility_check": code_changed,
            },
        )
    else:
        write_json(rd / ("metrics_" + a.split + ".json"), mt)
        jsonl(rd / ("predictions_" + a.split + ".jsonl"), pr)
    print(mt)
