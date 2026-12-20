"""Post-handoff evaluation boundary. No training entry point imports this module."""

from statistics import fmean
import math
from .stage2b_runner import FOLDS, VARIANTS
from .status_io import now, read_json, sha, write_json


import gc
import random
from itertools import combinations

import torch
from .data import build_tokenized_split, verify_encoder_lock
from .eval_stage0 import _diagnostic_bias_gap
from .model import load_base_encoder
from .resources import GPULedger, WorkerGuard, queue_ownership
from .runner import seed_all
from .stage1_model import js_divergence
from .stage15_cf import mask_precision_domain_spans
from .stage2b_runner import build_stage2b_model, evaluate_stage2b_split, stage2b_roots
from .stage2b_schedule import audit_convergence
from .status_io import read_jsonl, write_jsonl


def lock_winner(report, plan, plan_sha):
    """Read only the 18 source metrics. Refuse a partial matrix or a changed lock."""
    path = report / "source_only_winner_lock.json"
    records = {c: {} for c in VARIANTS}
    inputs = {}
    for job in plan["jobs"]:
        cell = job["cfg"]["cell"]
        fold = job["cfg"]["target_domain"]
        if fold not in FOLDS or fold in records[cell]:
            raise ValueError("Unknown or duplicate fold")
        p = report / job["id"] / "metrics_source_val.json"
        metric = read_json(p)
        if metric["run_id"] != job["id"] or metric["plan_sha256"] != plan_sha:
            raise ValueError("Source identity mismatch")
        if not all(math.isfinite(metric[k]) for k in ("domain_macro_f1", "bce")):
            raise ValueError("Nonfinite source metric")
        inputs[job["id"]] = dict(source_sha256=sha(p), best_sha256=metric["best_sha256"])
        records[cell][fold] = metric
    if any(set(r) != set(FOLDS) for r in records.values()) or len(inputs) != 18:
        raise ValueError("Incomplete source matrix")
    scores = {
        c: {k: fmean(row[k] for row in r.values()) for k in ("domain_macro_f1", "bce")}
        for c, r in records.items()
    }
    winner = max(scores, key=lambda c: (scores[c]["domain_macro_f1"], -scores[c]["bce"]))
    body = dict(
        G_star=winner,
        scores=scores,
        plan_sha256=plan_sha,
        inputs=inputs,
        exact_tie="G1",
        selection="source_val only",
    )
    if path.exists():
        previous = read_json(path)
        if any(previous[k] != v for k, v in body.items()):
            raise RuntimeError("Existing winner lock disagrees")
    else:
        write_json(path, dict(body, locked_at=now()))
    return sha(path)


def claim_target(roots, job, lock_sha):
    """One exclusive claim per checkpoint. Requires prior post-run verification."""
    path = roots.report / "source_only_winner_lock.json"
    lock = read_json(path)
    if sha(path) != lock_sha or lock["plan_sha256"] != sha(roots.report / "run_plan.json"):
        raise ValueError("Invalid lock")
    run = job["id"]
    if sha(roots.out / run / "best.pt") != lock["inputs"][run]["best_sha256"]:
        raise ValueError("Wrong checkpoint")
    with (roots.report / run / "target_once.lock").open("x", encoding="utf-8") as f:
        f.write(f"{now()} {lock_sha}")


def verify_training(roots, plan, digest):
    completed = read_json(roots.out / "TRAINING_COMPLETE")
    ledger = read_json(roots.out / "gpu_ledger.json")
    if (completed["completed"] != [j["id"] for j in plan["jobs"]]
            or completed["plan_sha256"] != digest or ledger["active"]
            or plan["task_revision"] != 5 or plan["status"] != "locked"):
        raise ValueError("Unverified queue state")
    for job in plan["jobs"]:
        run = job["id"]
        rd = roots.report / run
        m = read_json(rd / "run_manifest.json")
        cfg = m["cfg"]
        audit = audit_convergence(read_json(rd / "learning_curve.json"), dict(cfg, stop_reason=m["stop_reason"]))
        if (m["status"] != "completed" or m["run_id"] != run or cfg != job["cfg"]
                or m["identity"]["execution_code_ref"] != plan["execution_code_ref"]
                or m["identity"]["plan_sha256"] != digest or audit != m["convergence"]
                or sha(roots.out / run / "best.pt") != m["best_sha256"]
                or m["best_sha256"] != read_json(rd / "metrics_source_val.json")["best_sha256"]
                or any(m[k] != 0 for k in ("reload_max_abs_logit_diff", "lower9_max_delta", "emb_delta"))
                or (cfg["cell"] == "G1" and m["base_encoder_max_delta"] != 0)):
            raise ValueError(f"Training audit failed for {run}")


def class_metrics(predictions):
    values = {}
    for i, key in enumerate(("real", "fake")):
        actual = [p for p in predictions if p["label"] == i]
        positives = sum(p["prediction"] == i for p in predictions)
        hits = sum(p["prediction"] == i for p in actual)
        values["f1_" + key] = 2 * hits / (len(actual) + positives)
        values["l_" + key] = fmean(p["logit"] for p in actual)
    return values


@torch.no_grad()
def source_diagnostics(model, va, tok, lexicon, device):
    def forward(chunks):
        outputs = [model.forward_chunks(chunks[i:i+32], device) for i in range(0, len(chunks), 32)]
        return tuple(torch.cat([getattr(out, k).float().cpu() for out in outputs])
                     for k in ("logits", "doc_gates", "h_norm"))

    logits, gates, hidden = forward(va.doc_chunks)
    weight = model.classifier.linear.weight.detach().float().cpu().flatten()
    labels, domains = torch.tensor(va.y), torch.tensor(va.d)
    cos2 = []
    for label in (0, 1):
        centers = [hidden[(labels == label) & (domains == d)].mean(0)
                   for d in domains[labels == label].unique()]
        for left, right in combinations(centers, 2):
            cos2.append(torch.cosine_similarity(weight, left - right, dim=0).square().item())

    masked, hits, stats = mask_precision_domain_spans(
        va.doc_chunks, lexicon, mask_token_id=tok.mask_token_id, special_ids=set(tok.all_special_ids),
        p_mask=0.50, max_frac=0.25, rng=random.Random(2021))
    cf, cf_gates, _ = forward(masked)
    hit = torch.tensor(hits)
    knockout = []
    for expert in range(model.num_experts):
        weights = [m.lora_b[expert] for m in model.moe_adapters]
        saved = [w.clone() for w in weights]
        try:
            for w in weights:
                w.zero_()
            ko, _, _ = forward(va.doc_chunks)
        finally:
            for w, original in zip(weights, saved, strict=True):
                w.copy_(original)
        knockout.append(dict(expert=expert, logit_mae=(ko - logits).abs().mean().item(),
                             flip_rate=((ko >= 0) != (logits >= 0)).float().mean().item()))
    return dict(n_eval=len(va.records), lexicon_mode=lexicon["mode"], cf_hits=sum(hits),
                cf_pred_flip_rate=((cf[hit] >= 0) != (logits[hit] >= 0)).float().mean().item() if any(hits) else None,
                cf_route_js=js_divergence(gates[hit], cf_gates[hit]).item() if any(hits) else None,
                source_val_ortho_w_cos2=fmean(cos2), centroid_pairs=len(cos2),
                per_expert_knockout=knockout, **stats)


def evaluate_one(roots, job, lock_sha):
    run, cfg = job["id"], job["cfg"]
    rd, device = roots.report / run, torch.device("cuda:0")
    seed_all(cfg["seed"])
    enc, tok, _, cap = load_base_encoder(roots.asset / job["encoder_lock"]["path"], local_files_only=True)
    model = build_stage2b_model(enc, tok, cfg, device, grad_checkpointing=False)
    best = torch.load(roots.out / run / "best.pt", map_location="cpu", weights_only=False)
    manifest = read_json(rd / "run_manifest.json")
    if (best["identity"] != manifest["identity"] or best["selected_on"] != "source_val"
            or best["checkpoint_role"] != "best" or best["cfg"] != cfg):
        raise ValueError("Checkpoint identity mismatch")
    model.load_trainable_state_dict(best["trainable_state"])
    args = (roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"])
    va = build_tokenized_split(*args, "source_val", tok, capacity=cap, allow_target=False)
    if va.split_info != job["source_splits"][1]:
        raise ValueError("Source split drift")
    _, src, routing = evaluate_stage2b_split(model, va, device)
    if src != read_jsonl(rd / "predictions_source_val.jsonl"):
        raise ValueError("Source reload mismatch")
    print(now(), run, "source reload identical", flush=True)
    te = build_tokenized_split(*args, "target_test", tok, capacity=cap, allow_target=True)
    metrics, preds, target_routing = evaluate_stage2b_split(model, te, device)
    write_jsonl(rd / "predictions_target_test.jsonl", preds)
    metrics.update(class_metrics(preds), **_diagnostic_bias_gap(preds), threshold=0.5,
                   run_id=run, target_split=te.split_info, best_sha256=manifest["best_sha256"],
                   lock_sha256=lock_sha, reload_max_abs_logit_diff=0.0, epochs=best["epochs"],
                   predictions_sha256=sha(rd / "predictions_target_test.jsonl"),
                   evaluator_sha256=sha(__file__), evaluated_at=now())
    write_json(rd / "metrics_target_test.json", metrics)
    try:
        model.set_drop_adapters(True)
        anchor, _, _ = evaluate_stage2b_split(model, te, device)
    finally:
        model.set_drop_adapters(False)
    diag = source_diagnostics(model, va, tok, read_json(rd / "source_domain_lexicon.json"), device)
    diag.update(run_id=run, routing_source_val=routing, routing_target_test=target_routing,
                drop_adapters_target_test=anchor,
                anchor_gain_pp={k: 100 * (metrics[k] - anchor[k]) for k in ("macro_f1", "auroc")})
    write_json(rd / "mechanisms.json", diag)


def evaluate():
    roots = stage2b_roots()
    with queue_ownership(roots):
        path = roots.report / "run_plan.json"
        plan, digest = read_json(path), sha(path)
        verify_training(roots, plan, digest)
        lock_sha = lock_winner(roots.report, plan, digest)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA required")
        encoder = verify_encoder_lock(roots.asset, "weibo21")
        if any(j["encoder_lock"] != encoder for j in plan["jobs"]):
            raise ValueError("Encoder drift")
        ledger = GPULedger(roots, budget_seconds=14*3600)
        for job in plan["jobs"]:
            run = job["id"]
            rd = roots.report / run
            if (rd / "target_once.lock").exists():
                if (read_json(rd / "metrics_target_test.json")["lock_sha256"] != lock_sha
                        or read_json(rd / "mechanisms.json")["run_id"] != run):
                    raise RuntimeError("Incomplete previous claim")
                continue
            # The archive contains the results but deliberately excludes local process locks.
            if any((rd / name).exists() for name in ("metrics_target_test.json",
                                                      "predictions_target_test.jsonl", "mechanisms.json")):
                raise RuntimeError("Existing target evidence without a local claim, refusing replay")
            phase = ledger.claim("evaluation", run, lock_sha)
            guard = WorkerGuard(phase["deadline"], roots)
            status = "failed"
            try:
                guard.check(120)
                claim_target(roots, job, lock_sha)
                evaluate_one(roots, job, lock_sha)
                gc.collect()
                torch.cuda.empty_cache()
                status = "completed"
            finally:
                guard.watchdog.cancel()
                ledger.finish(status)
            print(now(), run, status, ledger.spent(), flush=True)
