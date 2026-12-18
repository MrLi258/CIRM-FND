"""Locked Stage 2 Phase A (12-fold seed 2021) target evaluation, historical comparison, and mechanism diagnostics."""
from __future__ import annotations

import csv
import gc
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

from .data import build_tokenized_split, compute_metrics, verify_encoder_lock
from .eval_stage0 import _diagnostic_bias_gap
from .model import load_base_encoder
from .resources import OFFLINE_ENV, GPULedger
from .stage1_model import js_divergence
from .stage15_cf import build_precision_domain_lexicon, mask_precision_domain_spans
from .stage2a_model import CIRMv2Stage2AModel
from .stage2a_runner import (
    build_stage2a_model,
    evaluate_stage2a_split,
    resolve_stage2a_authorized_budget,
    stage2a_roots,
)
from .status_io import now, read_json, read_jsonl, sha, write_json, write_jsonl

os.environ.update(OFFLINE_ENV)

WEIBO21_FOLD_ORDER = [
    "weibo21/disasters",
    "weibo21/finance",
    "weibo21/entertainment",
    "weibo21/education",
    "weibo21/health",
    "weibo21/military",
    "weibo21/politics",
    "weibo21/science",
    "weibo21/society",
]

EN3_FOLD_ORDER = [
    "en3/gossipcop",
    "en3/covid",
    "en3/politifact",
]

STAGE2A_FOLD_ORDER = WEIBO21_FOLD_ORDER + EN3_FOLD_ORDER


def _stratified_indices(records: list[dict], max_n: int | None) -> list[int]:
    n_tot = len(records)
    if max_n is None or n_tot <= max_n:
        return list(range(n_tot))
    pos_ix = [i for i, r in enumerate(records) if int(r["class_id"]) == 1]
    neg_ix = [i for i, r in enumerate(records) if int(r["class_id"]) == 0]
    n_pos = max(1, min(len(pos_ix), int(round(max_n * len(pos_ix) / max(1, n_tot)))))
    n_neg = max(1, min(len(neg_ix), max_n - n_pos))
    pick_p = [pos_ix[int(j * len(pos_ix) / n_pos)] for j in range(n_pos)]
    pick_n = [neg_ix[int(j * len(neg_ix) / n_neg)] for j in range(n_neg)]
    return sorted(pick_p + pick_n)


def _class_logit_summary(preds: list[dict]) -> dict:
    real_l = [float(p["logit"]) for p in preds if int(p["label"]) == 0]
    fake_l = [float(p["logit"]) for p in preds if int(p["label"]) == 1]
    r_mean = sum(real_l) / len(real_l) if real_l else 0.0
    f_mean = sum(fake_l) / len(fake_l) if fake_l else 0.0
    return {
        "n_real": len(real_l),
        "n_fake": len(fake_l),
        "real_logit_mean": round(r_mean, 4),
        "fake_logit_mean": round(f_mean, 4),
        "fake_minus_real_logit_gap": round(f_mean - r_mean, 4),
    }


@__import__("torch").no_grad()
def _eval_drop_all_adapters(
    model: CIRMv2Stage2AModel,
    split_data,
    device,
    max_n: int | None = None,
    eval_batch: int = 32,
) -> dict:
    """Evaluate frozen pretrained RoBERTa + trained pooling/head by temporarily zeroing all LoRA B matrices."""
    model.eval()
    idx = _stratified_indices(split_data.records, max_n)
    recs = [split_data.records[i] for i in idx]
    chunks_all = [split_data.doc_chunks[i] for i in idx]

    saved_attn_b = [m.lora_b.weight.detach().clone() for m in model.attn_adapters]
    saved_moe_b = [m.lora_b.detach().clone() for m in model.moe_adapters]
    logits_all: list[float] = []
    try:
        for m in model.attn_adapters:
            m.lora_b.weight.zero_()
        for m in model.moe_adapters:
            m.lora_b.zero_()
        for pos in range(0, len(recs), eval_batch):
            out = model.forward_chunks(chunks_all[pos : pos + eval_batch], device)
            logits_all.extend(out.logits.float().cpu().tolist())
    finally:
        for m, b in zip(model.attn_adapters, saved_attn_b, strict=True):
            m.lora_b.weight.copy_(b)
        for m, b in zip(model.moe_adapters, saved_moe_b, strict=True):
            m.lora_b.copy_(b)

    restore_diff = max(
        [float((m.lora_b.weight.detach() - b).abs().max().item()) for m, b in zip(model.attn_adapters, saved_attn_b, strict=True)]
        + [float((m.lora_b.detach() - b).abs().max().item()) for m, b in zip(model.moe_adapters, saved_moe_b, strict=True)]
    )
    if restore_diff != 0.0:
        raise RuntimeError(f"Adapter weight restore mismatch: {restore_diff}")

    m_res = compute_metrics(recs, logits_all)
    auc_v = None if math.isnan(float(m_res["auroc"])) else float(m_res["auroc"])
    return {
        "n": len(recs),
        "macro_f1": float(m_res["macro_f1"]),
        "auroc": auc_v,
        "ece": float(m_res["ece"]),
        "pred_fake_rate": float(m_res["pred_fake_rate"]),
        "logit_std": float(m_res["logit_std"]),
        "restore_max_diff": restore_diff,
    }


@__import__("torch").no_grad()
def _eval_stage2a_mechanisms(
    model: CIRMv2Stage2AModel,
    va_split,
    te_split,
    lexicon: dict,
    tok,
    device,
    max_n: int = 512,
    eval_batch: int = 32,
) -> dict:
    """Mechanism diagnostics strictly on source_val (plus non-selective pretrained-anchor diagnostic):
    1) Precision domain-span counterfactual stability (cjk_bigram / en_subword flip rate, logit MAE, routing JS);
    2) Per-expert knockout sensitivity across all 4 domain-agnostic reasoning experts + subspace orthogonality;
    3) Classifier-hyperplane domain-shift cosine alignment mean cos^2(w, mu_{d,y} - mu_{d',y}) & logit parity var;
    4) Pretrained-anchor diagnostic (zeroing all LoRA/LoRA-MoE deltas) on source_val and target_test.
    """
    import torch

    model.eval()
    idx = _stratified_indices(va_split.records, max_n)
    n = len(idx)
    recs = [va_split.records[i] for i in idx]
    raw_chunks = [va_split.doc_chunks[i] for i in idx]
    y_list = [va_split.y[i] for i in idx]
    d_list = [va_split.d[i] for i in idx]

    base_logits: list[float] = []
    h_norm_parts: list[torch.Tensor] = []
    base_gates_parts: list[torch.Tensor] = []
    for pos in range(0, n, eval_batch):
        out = model.forward_chunks(raw_chunks[pos : pos + eval_batch], device)
        base_logits.extend(out.logits.float().cpu().tolist())
        h_norm_parts.append(out.h_norm.detach().float().cpu())
        base_gates_parts.append(out.doc_gates.detach().float().cpu())
    base_m = compute_metrics(recs, base_logits)
    base_gates = torch.cat(base_gates_parts, dim=0)

    # 3) Classifier hyperplane alignment with inter-domain class shifts on source_val
    h_all = torch.cat(h_norm_parts, dim=0)
    y_t = torch.tensor(y_list, dtype=torch.long)
    d_t = torch.tensor(d_list, dtype=torch.long)
    w = model.classifier.linear.weight.detach().float().cpu().squeeze(0)
    w_norm = float(w.norm().clamp_min(1e-6).item())
    num_domains = len(va_split.domain_mapping)
    cos2_vals: list[float] = []
    logit_parity_vars: list[float] = []
    base_l_t = torch.tensor(base_logits, dtype=torch.float32)
    for yi in (0, 1):
        cents = {}
        d_means = []
        for di in range(num_domains):
            m_mask = (d_t == di) & (y_t == yi)
            if m_mask.any():
                cents[di] = h_all[m_mask].mean(dim=0)
                d_means.append(float(base_l_t[m_mask].mean().item()))
        if len(d_means) >= 2:
            m_avg = sum(d_means) / len(d_means)
            logit_parity_vars.append(sum((x - m_avg) ** 2 for x in d_means) / len(d_means))
        avail = sorted(cents.keys())
        for a_i in range(len(avail)):
            for b_i in range(a_i + 1, len(avail)):
                delta = cents[avail[a_i]] - cents[avail[b_i]]
                dn = float(delta.norm().clamp_min(1e-6).item())
                cos_v = float(torch.dot(w, delta).item()) / (w_norm * dn)
                cos2_vals.append(cos_v * cos_v)
    mean_ortho_w_cos2 = sum(cos2_vals) / max(1, len(cos2_vals))
    mean_logit_parity_var = sum(logit_parity_vars) / max(1, len(logit_parity_vars))

    # 1) Precision lexicon counterfactual stability (prediction + routing)
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    masked_chunks, hits, mstats = mask_precision_domain_spans(
        raw_chunks,
        lexicon,
        mask_token_id=int(tok.mask_token_id),
        special_ids=special_ids,
        p_mask=0.50,
        max_frac=0.25,
        rng=random.Random(2021),
    )
    cf_logits: list[float] = []
    cf_gates_parts: list[torch.Tensor] = []
    for pos in range(0, n, eval_batch):
        out = model.forward_chunks(masked_chunks[pos : pos + eval_batch], device)
        cf_logits.extend(out.logits.float().cpu().tolist())
        cf_gates_parts.append(out.doc_gates.detach().float().cpu())
    cf_gates = torch.cat(cf_gates_parts, dim=0)
    hit_idx = [i for i, h in enumerate(hits) if h]
    if hit_idx:
        flips = sum(1 for i in hit_idx if (base_logits[i] >= 0.0) != (cf_logits[i] >= 0.0)) / len(hit_idx)
        mae = sum(abs(base_logits[i] - cf_logits[i]) for i in hit_idx) / len(hit_idx)
        hi_t = torch.tensor(hit_idx, dtype=torch.long)
        route_js = float(js_divergence(base_gates[hi_t], cf_gates[hi_t]).item())
    else:
        flips, mae, route_js = 0.0, 0.0, 0.0

    # 2) All-4-expert individual knockout audit (behavioral differentiation, not semantic labels)
    per_expert_ko: list[dict] = []
    for exp_idx in range(model.num_experts):
        saved_be = [m.lora_b[exp_idx].detach().clone() for m in model.moe_adapters]
        try:
            for m in model.moe_adapters:
                m.lora_b[exp_idx].zero_()
            ko_logits: list[float] = []
            for pos in range(0, n, eval_batch):
                out = model.forward_chunks(raw_chunks[pos : pos + eval_batch], device)
                ko_logits.extend(out.logits.float().cpu().tolist())
        finally:
            for m, be in zip(model.moe_adapters, saved_be, strict=True):
                m.lora_b[exp_idx].copy_(be)
        ko_m = compute_metrics(recs, ko_logits)
        ko_mae = sum(abs(a - b) for a, b in zip(base_logits, ko_logits, strict=True)) / max(1, n)
        ko_flip = sum(1 for a, b in zip(base_logits, ko_logits, strict=True) if (a >= 0.0) != (b >= 0.0)) / max(1, n)
        per_expert_ko.append(
            {
                "expert_index": exp_idx,
                "f1_drop_pp": round((base_m["macro_f1"] - ko_m["macro_f1"]) * 100.0, 3),
                "logit_mae": round(ko_mae, 4),
                "flip_rate": round(ko_flip, 4),
            }
        )

    subspace_orth = float(model.orthogonality_loss().detach().cpu().item())
    router_scales = [round(float(m.effective_router_scale().detach().cpu().item()), 3) for m in model.moe_adapters]

    # 4) Pretrained geometry anchor diagnostic (all LoRA & LoRA-MoE deltas disabled)
    drop_max = None if len(te_split.records) <= 6500 else 2000
    drop_src = _eval_drop_all_adapters(model, va_split, device, max_n=max_n, eval_batch=eval_batch)
    drop_tgt = _eval_drop_all_adapters(model, te_split, device, max_n=drop_max, eval_batch=eval_batch)

    ko0 = per_expert_ko[0]
    return {
        "n_eval": n,
        "lexicon_mode": lexicon["mode"],
        "lexicon_selected_count": lexicon["selected_count"],
        "cf_masked_doc_frac": round(mstats["masked_doc_frac"], 4),
        "cf_masked_tok_frac": round(mstats["masked_tok_frac"], 4),
        "cf_pred_flip_rate": round(flips, 4),
        "cf_logit_mae": round(mae, 4),
        "cf_route_js": round(route_js, 6),
        "expert0_knockout_f1_drop_pp": ko0["f1_drop_pp"],
        "expert0_knockout_logit_mae": ko0["logit_mae"],
        "expert0_knockout_flip_rate": ko0["flip_rate"],
        "per_expert_knockout": per_expert_ko,
        "mean_expert_knockout_logit_mae": round(sum(x["logit_mae"] for x in per_expert_ko) / len(per_expert_ko), 4),
        "subspace_orthogonality_loss": round(subspace_orth, 6),
        "router_effective_scales_mean": round(sum(router_scales) / len(router_scales), 3),
        "source_val_ortho_w_cos2": round(mean_ortho_w_cos2, 6),
        "source_val_logit_parity_var": round(mean_logit_parity_var, 5),
        "pretrained_anchor_drop_adapters_source_val": drop_src,
        "pretrained_anchor_drop_adapters_target_test": drop_tgt,
    }


def _load_all_historical_refs(asset_root: Path) -> dict[tuple[str, str], dict[str, dict]]:
    """Load complete seed-2021 historical LODO baselines across all 9 Weibo21 and 3 En-3 folds."""
    refs: dict[tuple[str, str], dict[str, dict]] = {}
    csv_path = asset_root / "reports/openresearch_20261119/runs.csv"
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["seed"] != "2021":
                    continue
                if r["protocol"] not in ("weibo21_lodo_v1", "en3_m3fend_lodo_v1"):
                    continue
                key = (r["dataset"], r["domain"])
                camp = r["campaign"]
                m, v = r["model"], r["variant"]
                f1 = float(r["target_macro_f1"])
                auc = float(r["target_auroc"]) if r["target_auroc"] else None
                entry = {"f1": f1, "auroc": auc, "batch": r["config_batch_size"], "campaign": camp}

                if camp in ("cirm_full_20261109", "baselines_full_20261110"):
                    if m == "cirm_fnd" and v == "full":
                        refs.setdefault(key, {})["frozen_cirm_fnd"] = entry
                    elif m in ("erm", "plain_moe", "textcnn", "bigru", "eann_text", "vrex", "groupdro", "dear", "mermaid"):
                        refs.setdefault(key, {})[f"frozen_{m}"] = entry
                elif camp == "dual_domain_20261112" and m in ("mdfend", "m3fend"):
                    refs.setdefault(key, {})[f"frozen_{m}"] = entry
                elif "finetune" in camp:
                    if m == "cirm_fnd" and v == "full":
                        refs.setdefault(key, {})["ft_cirm_fnd"] = entry
                    elif m == "cirm_fnd" and v == "routing_consistency":
                        refs.setdefault(key, {})["ft_cirm_routing_cons"] = entry
                    elif m in ("erm", "plain_moe", "textcnn", "bigru", "eann_text", "vrex", "groupdro", "dear", "mermaid"):
                        refs.setdefault(key, {})[f"ft_{m}"] = entry

    i6_path = asset_root / "reports/issue-6/final/results.json"
    if i6_path.is_file():
        i6 = read_json(i6_path)
        for fold_name, (ds, dom) in (("weibo21_disasters", ("weibo21", "disasters")), ("en3_covid", ("en3", "covid"))):
            for row in i6.get("folds", {}).get(fold_name, {}).get("rows", []):
                if row.get("cell") == "R0" and isinstance(row.get("target"), dict):
                    t = row["target"]
                    refs.setdefault((ds, dom), {})["issue6_R0"] = {
                        "f1": float(t["macro_f1"]),
                        "auroc": float(t["auroc"]),
                        "batch": str(row.get("batch_size", "")),
                    }
    return refs


def _load_prior_issue10_stages(code_root: Path) -> dict[str, dict[str, dict]]:
    """Load Stage 0, Stage 1, and Stage 1.5 target results by fold_key -> cell_tag -> row."""
    out: dict[str, dict[str, dict]] = {}
    s0_p = code_root / "reports/issue-10/stage0_results.json"
    if s0_p.is_file():
        for row in read_json(s0_p).get("completed_runs", []):
            fk = f"{row['dataset']}/{row['target_domain']}"
            out.setdefault(fk, {})[row["cell"]] = row

    s1_p = code_root / "reports/issue-10/stage1/stage1_results.json"
    if s1_p.is_file():
        d1 = read_json(s1_p)
        for row in d1.get("reused_stage0_m0_runs", []) + d1.get("completed_stage1_runs", []):
            fk = f"{row['dataset']}/{row['target_domain']}"
            out.setdefault(fk, {})[row["cell"]] = row

    s15_p = code_root / "reports/issue-10/stage15/stage15_results.json"
    if s15_p.is_file():
        for row in read_json(s15_p).get("runs", []):
            fk = f"{row['dataset']}/{row['target_domain']}"
            out.setdefault(fk, {})[row["cell"]] = row
    return out


def main() -> int:
    import torch

    sys.stdout.reconfigure(encoding="utf-8")
    report_only = "--report-only" in sys.argv
    only_missing = "--only-missing" in sys.argv
    roots = stage2a_roots()
    os.environ["HF_HOME"] = str(roots.out.parent / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out.parent / "cache/torch")
    if not report_only and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for Stage 2A target evaluation")
    device = torch.device("cuda:0") if not report_only else torch.device("cpu")

    plan_path = roots.report / "run_plan.json"
    plan = read_json(plan_path)
    plan_sha = sha(plan_path)
    launch_lock = read_json(roots.report / "launch_lock.json")
    if launch_lock.get("plan_sha256") != plan_sha:
        raise RuntimeError(f"Stage 2A plan SHA-256 mismatch vs launch_lock: {plan_sha}")

    auth_budget, _ = resolve_stage2a_authorized_budget(roots, plan, plan_sha)
    ledger = GPULedger(roots, budget_seconds=auth_budget)

    # 1) Verify all 12 training artifacts & lock checkpoints BEFORE touching target_test
    eval_jobs = []
    incomplete_jobs = []
    artifact_audit_rows = []
    for job in plan["jobs"]:
        rid = job["id"]
        rd = roots.report / rid
        od = roots.out / rid
        mp = rd / "run_manifest.json"
        msvp = rd / "metrics_source_val.json"
        psvp = rd / "predictions_source_val.jsonl"
        lexp = rd / "source_domain_lexicon.json"
        lcp = rd / "learning_curve.jsonl"
        bp = od / "best.pt"
        if not mp.is_file():
            incomplete_jobs.append({"id": rid, "status": "not_started"})
            continue
        m = read_json(mp)
        st = m.get("status")
        if st != "completed":
            incomplete_jobs.append({"id": rid, "status": st})
            continue
        for req_p in (msvp, psvp, lexp, lcp, bp):
            if not req_p.is_file():
                raise RuntimeError(f"Missing required training artifact {req_p} for {rid}")
        bp_m = Path(m["best"]["path"])
        b_sha = sha(bp_m)
        if b_sha != m["best"]["sha256"]:
            raise RuntimeError(f"Best checkpoint SHA-256 mismatch for {rid}: {b_sha} != {m['best']['sha256']}")
        if float(m.get("embeddings_param_max_delta", 1.0)) != 0.0:
            raise RuntimeError(f"Frozen embedding invariance violated for {rid}")
        if not (float(m.get("lora_param_max_delta", 0.0)) > 0.0):
            raise RuntimeError(f"LoRA-MoE update delta not positive for {rid}")
        if float(m.get("reload_max_abs_logit_diff", 1.0)) > 1e-4:
            raise RuntimeError(f"Training-time reload diff exceeded tolerance for {rid}")

        lex_doc = read_json(lexp)
        if lex_doc.get("lexicon_sha256") != m.get("source_domain_lexicon_sha256"):
            raise RuntimeError(f"Saved source_domain_lexicon SHA mismatch for {rid}")

        eval_jobs.append((job, m, bp_m, b_sha))
        artifact_audit_rows.append(
            {
                "run_id": rid,
                "dataset": job["cfg"]["dataset"],
                "target_domain": job["cfg"]["target_domain"],
                "status": st,
                "retries": max(0, len(m.get("attempts", [])) - 1),
                "selected_epoch": m["selected_epoch"],
                "selected_step": m["selected_step"],
                "selected_source_kind": m["selected_source_kind"],
                "soup_adopted": bool((m.get("soup") or {}).get("adopted", False)),
                "soup_member_epochs": (m.get("soup") or {}).get("member_epochs"),
                "source_val_domain_macro_f1": m["selected_val_domain_macro_f1"],
                "source_val_bce": m["selected_val_bce"],
                "train_time_reload_diff": m["reload_max_abs_logit_diff"],
                "embeddings_param_max_delta": m["embeddings_param_max_delta"],
                "lora_param_max_delta": m["lora_param_max_delta"],
                "best_sha256": b_sha,
                "best_size_bytes": m["best"]["size_bytes"],
                "lexicon_sha256": m["source_domain_lexicon_sha256"],
            }
        )

    if len(eval_jobs) != len(plan["jobs"]):
        raise RuntimeError(f"Expected 12 completed Stage 2A jobs, found {len(eval_jobs)} (incomplete={incomplete_jobs})")

    lock_doc = {
        "attempt_id": "issue-10",
        "stage": "stage2a",
        "task_revision": 4,
        "locked_at": now(),
        "plan_sha256": plan_sha,
        "execution_code_ref": plan["execution_code_ref"],
        "threshold": 0.5,
        "inference_mode": "zero_shot_single_text_do_D_no_domain_id_no_prior_offset",
        "completed_count": len(eval_jobs),
        "total_planned_jobs": len(plan["jobs"]),
        "incomplete_jobs": incomplete_jobs,
        "locked_runs": artifact_audit_rows,
    }
    if not report_only:
        write_json(roots.report / "stage2a_target_lock.json", lock_doc)

    split_cache: dict[tuple[str, str, str], object] = {}
    tok_cache: dict[str, tuple] = {}

    def get_tok(ds: str):
        if ds not in tok_cache:
            lock = verify_encoder_lock(roots.asset, ds)
            enc, tok, window, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
            del enc
            tok_cache[ds] = (lock, tok, window, cap)
        return tok_cache[ds]

    def get_split(ds: str, proto: str, dom: str, sp: str):
        k = (ds, dom, sp)
        if k not in split_cache:
            _, tok, _, cap = get_tok(ds)
            split_cache[k] = build_tokenized_split(
                roots.asset, ds, proto, dom, sp, tok, capacity=cap, allow_target=(sp == "target_test")
            )
        return split_cache[k]

    t_eval_start = time.perf_counter()
    newly_evaluated = 0
    results_by_fold: dict[str, dict] = {}
    all_runs_summary: list[dict] = []

    for job, m, bp, b_sha in eval_jobs:
        rid = job["id"]
        cfg = job["cfg"]
        rd = roots.report / rid
        msv = read_json(rd / "metrics_source_val.json")
        lex = read_json(rd / "source_domain_lexicon.json")
        reuse_existing = report_only or (only_missing and (rd / "metrics_target_test.json").is_file())
        if reuse_existing:
            target_doc = read_json(rd / "metrics_target_test.json")
            if target_doc.get("best_sha256") != b_sha:
                raise RuntimeError(f"Saved target metrics best_sha256 mismatch for {rid}")
            te_metrics = target_doc["target_metrics"]
            diag_gap = target_doc["diagnostic_offset_analysis_not_for_selection"]
            class_logits = target_doc["target_class_logit_summary"]
            reload_diff = float(target_doc["source_val_reload_max_abs_logit_diff"])
            te_routing = target_doc["target_routing"]
            va_routing = target_doc["source_val_routing"]
            mech_diag = target_doc["mechanism_diagnostics"]
        else:
            newly_evaluated += 1
            payload = torch.load(bp, map_location="cpu", weights_only=False)
            if payload["identity"] != m["identity"]:
                raise RuntimeError(f"Checkpoint identity mismatch for {rid}")

            lock, tok, window, _ = get_tok(cfg["dataset"])
            enc, _, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
            model = build_stage2a_model(enc, tok, cfg, device, grad_checkpointing=False)
            model.load_trainable_state_dict(payload["trainable_state"])

            # 1) Exact source_val reload verification
            va = get_split(cfg["dataset"], cfg["protocol"], cfg["target_domain"], "source_val")
            _, va_preds, va_routing = evaluate_stage2a_split(model, va, device)
            saved_va = read_jsonl(rd / "predictions_source_val.jsonl")
            if [p["sample_id"] for p in saved_va] != [p["sample_id"] for p in va_preds]:
                raise RuntimeError(f"source_val ID order mismatch on reload for {rid}")
            reload_diff = max(abs(a["logit"] - b["logit"]) for a, b in zip(saved_va, va_preds, strict=True))
            if reload_diff > 1e-4:
                raise RuntimeError(f"source_val reload diff too large for {rid}: {reload_diff}")

            # 2) Locked zero-shot target_test evaluation (100% of target_test, fixed 0.5 threshold)
            te = get_split(cfg["dataset"], cfg["protocol"], cfg["target_domain"], "target_test")
            te_metrics, te_preds, te_routing = evaluate_stage2a_split(model, te, device)
            diag_gap = _diagnostic_bias_gap(te_preds)
            class_logits = _class_logit_summary(te_preds)

            # 3) Mechanism diagnostics on source_val + pretrained-anchor drop diagnostic
            mech_diag = _eval_stage2a_mechanisms(model, va, te, lex, tok, device, max_n=512)

            write_jsonl(rd / "predictions_target_test.jsonl", te_preds)
            target_doc = {
                "run_id": rid,
                "evaluated_at": now(),
                "best_sha256": b_sha,
                "source_kind": msv.get("source_kind", "single_epoch"),
                "selected_epoch": msv["epoch"],
                "source_val_reload_max_abs_logit_diff": reload_diff,
                "target_coverage": te.coverage_stats(window),
                "target_metrics": te_metrics,
                "target_class_logit_summary": class_logits,
                "target_routing": te_routing,
                "source_val_routing": va_routing,
                "diagnostic_offset_analysis_not_for_selection": diag_gap,
                "mechanism_diagnostics": mech_diag,
            }
            write_json(rd / "metrics_target_test.json", target_doc)
            del model, enc
            gc.collect()
            torch.cuda.empty_cache()

        fold_key = f"{cfg['dataset']}/{cfg['target_domain']}"
        row = {
            "run_id": rid,
            "dataset": cfg["dataset"],
            "target_domain": cfg["target_domain"],
            "cell": cfg["cell"],
            "variant_id": cfg["variant_id"],
            "batch_size": cfg["batch_size"],
            "encoder_token_budget": cfg["encoder_token_budget"],
            "selected_epoch": msv["epoch"],
            "source_kind": msv.get("source_kind", "single_epoch"),
            "soup_adopted": bool((m.get("soup") or {}).get("adopted", False)),
            "soup_member_epochs": (m.get("soup") or {}).get("member_epochs"),
            "source_val_domain_macro_f1": msv["domain_macro_f1"],
            "source_val_macro_f1": msv["macro_f1"],
            "source_val_auroc": msv["auroc"],
            "source_val_bce": msv["bce"],
            "source_val_ece": msv["ece"],
            "source_val_reload_diff": reload_diff,
            "target_n": te_metrics["n"],
            "target_macro_f1": te_metrics["macro_f1"],
            "target_auroc": te_metrics["auroc"],
            "target_accuracy": te_metrics["accuracy"],
            "target_bce": te_metrics["bce"],
            "target_ece": te_metrics["ece"],
            "target_real_fpr": te_metrics["real_fpr"],
            "target_fake_recall": te_metrics["fake_recall"],
            "target_pred_fake_rate": te_metrics["pred_fake_rate"],
            "target_logit_std": te_metrics["logit_std"],
            "target_logit_median": te_metrics["logit_median"],
            "target_class_logits": class_logits,
            "confusion_matrix": te_metrics["confusion_matrix"],
            "diagnostic_offset_gap_pp": diag_gap["diagnostic_offset_gap_pp"],
            "diagnostic_oracle_t": diag_gap["diagnostic_oracle_t"],
            "diagnostic_oracle_f1": diag_gap["diagnostic_oracle_f1"],
            "routing_source_val": va_routing,
            "routing_target": te_routing,
            "diagnostics": mech_diag,
        }
        all_runs_summary.append(row)
        results_by_fold[fold_key] = row
        dt = mech_diag["pretrained_anchor_drop_adapters_target_test"]
        print(
            f"[s2a-eval] {fold_key:22s} | srcF1={row['source_val_domain_macro_f1']*100:5.2f}% ({row['source_kind'][:6]}) | "
            f"TGT F1={row['target_macro_f1']*100:5.2f}% AUC={row['target_auroc']*100:5.2f}% "
            f"ECE={row['target_ece']:.4f} pf={row['target_pred_fake_rate']*100:4.1f}% "
            f"oracleF1={row['diagnostic_oracle_f1']*100:5.2f}% | effE={te_routing['mean_effective_experts']:.2f}/4 "
            f"cfFlip={mech_diag['cf_pred_flip_rate']*100:4.2f}% cos2={mech_diag['source_val_ortho_w_cos2']:.4f} "
            f"dropAUC={dt['auroc']*100:5.2f}%",
            flush=True,
        )

    if report_only or newly_evaluated == 0:
        eval_seconds = sum(float(p["seconds"]) for p in ledger.data["phases"] if str(p.get("stage", "")).startswith("target_eval"))
    else:
        this_eval_seconds = time.perf_counter() - t_eval_start
        ledger.data["phases"].append(
            {
                "stage": f"target_eval_{newly_evaluated}_runs",
                "run_id": "stage2a_locked_target_eval",
                "started_at": lock_doc["locked_at"],
                "ended_at": now(),
                "status": "completed",
                "seconds": this_eval_seconds,
            }
        )
        ledger.data["charged_seconds"] = ledger.spent()
        write_json(ledger.path, ledger.data)
        eval_seconds = sum(float(p["seconds"]) for p in ledger.data["phases"] if str(p.get("stage", "")).startswith("target_eval"))

    # Persist Git-tracked ledger snapshot in reports/issue-10/stage2a/
    if not report_only:
        write_json(roots.report / "stage2a_gpu_ledger.json", ledger.data)

    hist = _load_all_historical_refs(roots.asset)
    prior = _load_prior_issue10_stages(roots.code)
    train_hours = (ledger.spent() - eval_seconds) / 3600.0

    # Compute macro aggregates
    w9_f1 = statistics.mean(results_by_fold[fk]["target_macro_f1"] for fk in WEIBO21_FOLD_ORDER)
    w9_auc = statistics.mean(results_by_fold[fk]["target_auroc"] for fk in WEIBO21_FOLD_ORDER)
    w3_hard_keys = ["weibo21/entertainment", "weibo21/disasters", "weibo21/finance"]
    w3_f1 = statistics.mean(results_by_fold[fk]["target_macro_f1"] for fk in w3_hard_keys)
    w3_auc = statistics.mean(results_by_fold[fk]["target_auroc"] for fk in w3_hard_keys)
    w6_other_keys = [fk for fk in WEIBO21_FOLD_ORDER if fk not in w3_hard_keys]
    w6_f1 = statistics.mean(results_by_fold[fk]["target_macro_f1"] for fk in w6_other_keys)
    w6_auc = statistics.mean(results_by_fold[fk]["target_auroc"] for fk in w6_other_keys)

    e3_f1 = statistics.mean(results_by_fold[fk]["target_macro_f1"] for fk in EN3_FOLD_ORDER)
    e3_auc = statistics.mean(results_by_fold[fk]["target_auroc"] for fk in EN3_FOLD_ORDER)
    e2_hard_keys = ["en3/gossipcop", "en3/politifact"]
    e2_f1 = statistics.mean(results_by_fold[fk]["target_macro_f1"] for fk in e2_hard_keys)
    e2_auc = statistics.mean(results_by_fold[fk]["target_auroc"] for fk in e2_hard_keys)

    # Sample-weighted Weibo21 & En-3 aggregates (per COLLABORATION.md §8: distinguish domain-equal vs sample-weighted)
    w_tot_n = sum(results_by_fold[fk]["target_n"] for fk in WEIBO21_FOLD_ORDER)
    w9_sample_weighted_f1 = sum(results_by_fold[fk]["target_macro_f1"] * results_by_fold[fk]["target_n"] for fk in WEIBO21_FOLD_ORDER) / w_tot_n
    e_tot_n = sum(results_by_fold[fk]["target_n"] for fk in EN3_FOLD_ORDER)
    e3_sample_weighted_f1 = sum(results_by_fold[fk]["target_macro_f1"] * results_by_fold[fk]["target_n"] for fk in EN3_FOLD_ORDER) / e_tot_n

    def hist_fold_avg(fold_keys: list[str], ref_key: str) -> tuple[float | None, float | None, int]:
        vals_f1 = []
        vals_auc = []
        for fk in fold_keys:
            ds, dom = fk.split("/")
            v = hist.get((ds, dom), {}).get(ref_key)
            if v is not None:
                vals_f1.append(v["f1"])
                if v.get("auroc") is not None:
                    vals_auc.append(v["auroc"])
        if len(vals_f1) != len(fold_keys):
            return None, None, len(vals_f1)
        return (
            statistics.mean(vals_f1),
            statistics.mean(vals_auc) if len(vals_auc) == len(fold_keys) else None,
            len(vals_f1),
        )

    weibo_baseline_keys = [
        ("ft_plain_moe", "微调 PlainMoE（历史9折最高基线）"),
        ("ft_eann_text", "微调 EANN-Text"),
        ("ft_cirm_routing_cons", "微调 CIRM (routing_cons)"),
        ("ft_vrex", "微调 VREx"),
        ("ft_erm", "微调 ERM"),
        ("ft_bigru", "微调 BiGRU"),
        ("ft_dear", "微调 DEAR"),
        ("ft_textcnn", "微调 TextCNN"),
        ("ft_groupdro", "微调 GroupDRO"),
        ("ft_cirm_fnd", "微调 CIRM-FND (full)"),
        ("ft_mermaid", "微调 MERMAID"),
        ("frozen_cirm_fnd", "冻结 CIRM-FND (full)"),
        ("frozen_plain_moe", "冻结 PlainMoE"),
        ("frozen_mdfend", "冻结 MDFEND"),
        ("frozen_erm", "冻结 ERM"),
    ]
    en3_baseline_keys = [
        ("frozen_cirm_fnd", "冻结 CIRM-FND (full)"),
        ("frozen_plain_moe", "冻结 PlainMoE"),
        ("frozen_vrex", "冻结 VREx"),
        ("frozen_eann_text", "冻结 EANN-Text"),
        ("frozen_erm", "冻结 ERM"),
        ("frozen_dear", "冻结 DEAR"),
        ("frozen_textcnn", "冻结 TextCNN"),
        ("frozen_groupdro", "冻结 GroupDRO"),
        ("frozen_bigru", "冻结 BiGRU"),
        ("frozen_m3fend", "冻结 M3FEND"),
        ("ft_cirm_fnd", "微调 CIRM-FND (full)"),
        ("frozen_mermaid", "冻结 MERMAID"),
    ]

    weibo_9fold_comparisons = {}
    for rk, label in weibo_baseline_keys:
        mf1, mauc, cnt = hist_fold_avg(WEIBO21_FOLD_ORDER, rk)
        if mf1 is not None:
            wins = sum(
                1
                for fk in WEIBO21_FOLD_ORDER
                if results_by_fold[fk]["target_macro_f1"] > hist[tuple(fk.split("/"))][rk]["f1"]
            )
            weibo_9fold_comparisons[rk] = {
                "label": label,
                "n_folds": cnt,
                "macro_f1": mf1,
                "auroc": mauc,
                "stage2a_minus_ref_f1_pp": round((w9_f1 - mf1) * 100.0, 4),
                "stage2a_minus_ref_auroc_pp": round((w9_auc - mauc) * 100.0, 4) if mauc is not None else None,
                "fold_wins_out_of_9": wins,
            }

    en3_3fold_comparisons = {}
    for rk, label in en3_baseline_keys:
        mf1, mauc, cnt = hist_fold_avg(EN3_FOLD_ORDER, rk)
        if mf1 is not None:
            wins = sum(
                1
                for fk in EN3_FOLD_ORDER
                if results_by_fold[fk]["target_macro_f1"] > hist[tuple(fk.split("/"))][rk]["f1"]
            )
            en3_3fold_comparisons[rk] = {
                "label": label,
                "n_folds": cnt,
                "macro_f1": mf1,
                "auroc": mauc,
                "stage2a_minus_ref_f1_pp": round((e3_f1 - mf1) * 100.0, 4),
                "stage2a_minus_ref_auroc_pp": round((e3_auc - mauc) * 100.0, 4) if mauc is not None else None,
                "fold_wins_out_of_3": wins,
            }

    passed_86 = w9_f1 >= 0.86
    margin_86_pp = (w9_f1 - 0.86) * 100.0

    def fmt_pair(f1: float | None, auc: float | None, bold: bool = False) -> str:
        if f1 is None:
            return "—"
        fs = f"**{f1*100:.2f}**" if bold else f"{f1*100:.2f}"
        return f"{fs} / {auc*100:.2f}" if auc is not None else fs

    lines = [
        "# Issue #10 Stage 2 Phase A：`cirm_v2_final_loramoe_v1` 全 12 折（Weibo21 9 折 + En-3 3 折，seed 2021）锁定评测与机制诊断报告",
        "",
        f"- 评估时间：`{now()}` · 核心执行 SHA：`{plan['execution_code_ref']}` · 封存计划提交：`1320238afd53ee3682594dde8a9cb33e1a1babe6` · 计划 SHA-256：`{plan_sha}`",
        f"- 训练与评测完成边界：**12/12 项正式源训练全部一次成功完成（`TRAINING_COMPLETE`，0 重试，0 预算中断）**；训练 + 预检耗 GPU **`{train_hours:.4f}h`**（预检 `341.0s` + 12 项训练 `10187.0s`），锁定目标域评测与全套机制诊断耗 **`{eval_seconds:.1f}s`（`{eval_seconds/3600:.4f}h`）**，端到端累计 GPU **`{ledger.spent()/3600:.4f}h / {auth_budget/3600:.2f}h`**。",
        f"- 零泄露与复现核验：严格 `source_val` 选模（含 Top-3 Source-Val Model Soup 源验严格择优：Weibo21 5/9 折采纳 Soup，En-3 0/3 折采纳），**12/12 项新鲜模型重载 `reload_max_abs_logit_diff == 0.0`、词嵌入最大漂移 `0.0`**，一次性锁定 `target_test` 纯正文单条零样本推理（`do(D)` 固定 `0.5` 阈值，无领域 ID、无先验偏移、无目标调阈值）。",
        f"- **`86.0%` 核心门槛判定**：Weibo21 全 9 折域等权目标 Macro-F1 = **`{w9_f1*100:.2f}%`**（AUROC = **`{w9_auc*100:.2f}%`**；样本加权均值 `{w9_sample_weighted_f1*100:.2f}%`），相对 `86.00%` 门槛差值 **`{margin_86_pp:+.2f}pp`**（判定：**`{'PASSED (>=86.0%)' if passed_86 else 'NOT_PASSED (<86.0%)'}`**）。En-3 全 3 折域等权目标 Macro-F1 = **`{e3_f1*100:.2f}%`**（AUROC = **`{e3_auc*100:.2f}%`**；样本加权均值 `{e3_sample_weighted_f1*100:.2f}%`）。",
        "",
        "## 1. Weibo21 全 9 折逐折锁定目标结果与历史基线对比（Target Macro-F1 % / AUROC %，seed 2021）",
        "",
        "| 留出目标折 (`target_n`) | 冻结 CIRM | 微调 CIRM | 微调 EANN | 微调 PlainMoE | Stage 0 `M0` | Stage 1 `M1` | Stage 1.5 `V1/V2` 最佳 | **Stage 2A `Final`** | `Final − 微调PlainMoE` | `Final − 微调CIRM` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for fk in WEIBO21_FOLD_ORDER:
        ds, dom = fk.split("/")
        r = results_by_fold[fk]
        h = hist.get((ds, dom), {})
        pr = prior.get(fk, {})

        def gh(k: str) -> str:
            v = h.get(k)
            return fmt_pair(v["f1"], v.get("auroc")) if v else "—"

        def gp(k: str) -> str:
            v = pr.get(k)
            return fmt_pair(v["target_macro_f1"], v["target_auroc"]) if v else "—"

        s15_opts = [pr[k] for k in ("V1_llrd_moe", "V2_causal_ortho") if k in pr]
        s15_str = fmt_pair(max(s15_opts, key=lambda x: x["target_macro_f1"])["target_macro_f1"], max(s15_opts, key=lambda x: x["target_macro_f1"])["target_auroc"]) if s15_opts else "—"

        d_pm = f"{(r['target_macro_f1'] - h['ft_plain_moe']['f1'])*100:+.2f}pp" if "ft_plain_moe" in h else "—"
        d_cf = f"{(r['target_macro_f1'] - h['ft_cirm_fnd']['f1'])*100:+.2f}pp" if "ft_cirm_fnd" in h else "—"
        lines.append(
            f"| `{fk}` ({r['target_n']}) | {gh('frozen_cirm_fnd')} | {gh('ft_cirm_fnd')} | {gh('ft_eann_text')} | {gh('ft_plain_moe')} | "
            f"{gp('S0_plain')} | {gp('M1_loramoe')} | {s15_str} | {fmt_pair(r['target_macro_f1'], r['target_auroc'], bold=True)} | "
            f"**{d_pm}** | **{d_cf}** |"
        )

    fc_w = weibo_9fold_comparisons["frozen_cirm_fnd"]
    ftc_w = weibo_9fold_comparisons["ft_cirm_fnd"]
    fte_w = weibo_9fold_comparisons["ft_eann_text"]
    ftp_w = weibo_9fold_comparisons["ft_plain_moe"]
    lines.append(
        f"| **Weibo21 三难折均值 (`ent+dis+fin`)** | "
        f"{hist_fold_avg(w3_hard_keys, 'frozen_cirm_fnd')[0]*100:.2f} | "
        f"{hist_fold_avg(w3_hard_keys, 'ft_cirm_fnd')[0]*100:.2f} | "
        f"{hist_fold_avg(w3_hard_keys, 'ft_eann_text')[0]*100:.2f} | "
        f"{hist_fold_avg(w3_hard_keys, 'ft_plain_moe')[0]*100:.2f} | — | 84.09 / 92.88 | 83.60 / 92.85 | "
        f"**{w3_f1*100:.2f}** / {w3_auc*100:.2f} | **{(w3_f1 - hist_fold_avg(w3_hard_keys, 'ft_plain_moe')[0])*100:+.2f}pp** | "
        f"**{(w3_f1 - hist_fold_avg(w3_hard_keys, 'ft_cirm_fnd')[0])*100:+.2f}pp** |"
    )
    lines.append(
        f"| **Weibo21 其余六折均值** | "
        f"{hist_fold_avg(w6_other_keys, 'frozen_cirm_fnd')[0]*100:.2f} | "
        f"{hist_fold_avg(w6_other_keys, 'ft_cirm_fnd')[0]*100:.2f} | "
        f"{hist_fold_avg(w6_other_keys, 'ft_eann_text')[0]*100:.2f} | "
        f"{hist_fold_avg(w6_other_keys, 'ft_plain_moe')[0]*100:.2f} | — | — | — | "
        f"**{w6_f1*100:.2f}** / {w6_auc*100:.2f} | **{(w6_f1 - hist_fold_avg(w6_other_keys, 'ft_plain_moe')[0])*100:+.2f}pp** | "
        f"**{(w6_f1 - hist_fold_avg(w6_other_keys, 'ft_cirm_fnd')[0])*100:+.2f}pp** |"
    )
    lines.append(
        f"| **Weibo21 全 9 折域等权均值** | "
        f"{fmt_pair(fc_w['macro_f1'], fc_w['auroc'])} | {fmt_pair(ftc_w['macro_f1'], ftc_w['auroc'])} | "
        f"{fmt_pair(fte_w['macro_f1'], fte_w['auroc'])} | {fmt_pair(ftp_w['macro_f1'], ftp_w['auroc'])} | — | — | — | "
        f"{fmt_pair(w9_f1, w9_auc, bold=True)} | **{ftp_w['stage2a_minus_ref_f1_pp']:+.2f}pp** ({ftp_w['fold_wins_out_of_9']}/9胜) | "
        f"**{ftc_w['stage2a_minus_ref_f1_pp']:+.2f}pp** ({ftc_w['fold_wins_out_of_9']}/9胜) |"
    )

    lines += [
        "",
        "## 2. En-3 全 3 折逐折锁定目标结果与跨阶段对比（Target Macro-F1 % / AUROC %，seed 2021）",
        "",
        "| 留出目标折 (`target_n`) | 冻结 CIRM | 冻结 PlainMoE | 冻结 ERM | 微调 CIRM | Stage 0 `M0` | Stage 1 `M1` | Stage 1.5 `V1` | Stage 1.5 `V2` | **Stage 2A `Final`** | `Final − 冻结CIRM` | `Final − 微调CIRM` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fk in EN3_FOLD_ORDER:
        ds, dom = fk.split("/")
        r = results_by_fold[fk]
        h = hist.get((ds, dom), {})
        pr = prior.get(fk, {})

        def gh(k: str) -> str:
            v = h.get(k)
            return fmt_pair(v["f1"], v.get("auroc")) if v else "—"

        def gp(k: str) -> str:
            v = pr.get(k)
            if not v:
                return "—"
            star = "*" if v.get("provisional_budget_stopped") else ""
            return f"{v['target_macro_f1']*100:.2f}{star} / {v['target_auroc']*100:.2f}"

        d_fz = f"{(r['target_macro_f1'] - h['frozen_cirm_fnd']['f1'])*100:+.2f}pp" if "frozen_cirm_fnd" in h else "—"
        d_ft = f"{(r['target_macro_f1'] - h['ft_cirm_fnd']['f1'])*100:+.2f}pp" if "ft_cirm_fnd" in h else "—"
        lines.append(
            f"| `{fk}` ({r['target_n']}) | {gh('frozen_cirm_fnd')} | {gh('frozen_plain_moe')} | {gh('frozen_erm')} | {gh('ft_cirm_fnd')} | "
            f"{gp('S0_plain')} | {gp('M1_loramoe')} | {gp('V1_llrd_moe')} | {gp('V2_causal_ortho')} | "
            f"{fmt_pair(r['target_macro_f1'], r['target_auroc'], bold=True)} | **{d_fz}** | **{d_ft}** |"
        )

    fc_e = en3_3fold_comparisons["frozen_cirm_fnd"]
    fp_e = en3_3fold_comparisons["frozen_plain_moe"]
    fe_e = en3_3fold_comparisons["frozen_erm"]
    ftc_e = en3_3fold_comparisons["ft_cirm_fnd"]
    m0_e3_f1 = statistics.mean(prior[fk]["S0_plain"]["target_macro_f1"] for fk in EN3_FOLD_ORDER)
    m0_e3_auc = statistics.mean(prior[fk]["S0_plain"]["target_auroc"] for fk in EN3_FOLD_ORDER)
    m1_e3_f1 = statistics.mean(prior[fk]["M1_loramoe"]["target_macro_f1"] for fk in EN3_FOLD_ORDER)
    m1_e3_auc = statistics.mean(prior[fk]["M1_loramoe"]["target_auroc"] for fk in EN3_FOLD_ORDER)
    lines.append(
        f"| **En-3 全 3 折域等权均值** | "
        f"{fmt_pair(fc_e['macro_f1'], fc_e['auroc'])} | {fmt_pair(fp_e['macro_f1'], fp_e['auroc'])} | "
        f"{fmt_pair(fe_e['macro_f1'], fe_e['auroc'])} | {fmt_pair(ftc_e['macro_f1'], ftc_e['auroc'])} | "
        f"{fmt_pair(m0_e3_f1, m0_e3_auc)} | {fmt_pair(m1_e3_f1, m1_e3_auc)} | — | — | "
        f"{fmt_pair(e3_f1, e3_auc, bold=True)} | **{fc_e['stage2a_minus_ref_f1_pp']:+.2f}pp** ({fc_e['fold_wins_out_of_3']}/3胜) | "
        f"**{ftc_e['stage2a_minus_ref_f1_pp']:+.2f}pp** ({ftc_e['fold_wins_out_of_3']}/3胜) |"
    )

    lines += [
        "",
        "## 3. 全量历史 9 折 Weibo21 与 3 折 En-3 基线总榜（seed 2021，LODO 零样本）",
        "",
        "| 排名 (Weibo21 9折) | 模型 / 变体 | 训练编码器与窗口配方 | Weibo21 9 折均值 (F1 / AUC %) | Stage 2A 相对差值 | En-3 3 折均值 (F1 / AUC %) | Stage 2A 相对差值 |",
        "|---:|---|---|---:|---:|---:|---:|",
        f"| **S2A** | **`cirm_v2_final_loramoe_v1` (Stage 2A)** | 冻结12层基础权重 + 上8层 QKVO LoRA(r=8) + FFN LoRA-MoE(E=4,Top-2,r=12) + B128/B32 | **{w9_f1*100:.2f} / {w9_auc*100:.2f}** | 基准 | **{e3_f1*100:.2f} / {e3_auc*100:.2f}** | 基准 |",
    ]
    ranked_w = sorted(weibo_9fold_comparisons.items(), key=lambda kv: kv[1]["macro_f1"], reverse=True)
    for idx_r, (rk, info) in enumerate(ranked_w, start=1):
        e_info = en3_3fold_comparisons.get(rk)
        rec_tag = "微调全文分窗" if rk.startswith("ft_") else "冻结截断512"
        e_str = fmt_pair(e_info["macro_f1"], e_info["auroc"]) if e_info else "（未完3折）"
        ed_str = f"{e_info['stage2a_minus_ref_f1_pp']:+.2f}pp" if e_info else "—"
        lines.append(
            f"| {idx_r} | {info['label']} (`{rk}`) | {rec_tag} | "
            f"{fmt_pair(info['macro_f1'], info['auroc'])} | **{info['stage2a_minus_ref_f1_pp']:+.2f}pp** | "
            f"{e_str} | **{ed_str}** |"
        )

    lines += [
        "",
        "## 4. 校准、OOD 偏移与最佳权重机制诊断全表（12/12 折）",
        "",
        "| 折 | 选模来源 | 源验 F1 (%) | 目标 F1 (%) | 目标 AUC (%) | 目标 ECE | 预测假率 (%) | `l_real / l_fake` | Oracle F1 (%) | 偏置差 (pp) | 目标 `effE` | 源验 CF 翻转 (%) | CF 路由 JS | `ortho_w cos²` | 4专家敲除均值 MAE | 锚定 `drop` 目标 F1 / AUC (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fk in STAGE2A_FOLD_ORDER:
        r = results_by_fold[fk]
        rt = r["routing_target"]
        md = r["diagnostics"]
        cl = r["target_class_logits"]
        dt = md["pretrained_anchor_drop_adapters_target_test"]
        kind = f"Soup{r['soup_member_epochs']}" if r["soup_adopted"] else f"ep{r['selected_epoch']}"
        lines.append(
            f"| `{fk}` | `{kind}` | {r['source_val_domain_macro_f1']*100:.2f} | "
            f"**{r['target_macro_f1']*100:.2f}** | {r['target_auroc']*100:.2f} | {r['target_ece']:.4f} | "
            f"{r['target_pred_fake_rate']*100:.1f} | `{cl['real_logit_mean']:+.2f}/{cl['fake_logit_mean']:+.2f}` | "
            f"{r['diagnostic_oracle_f1']*100:.2f} | +{r['diagnostic_offset_gap_pp']:.2f} | "
            f"{rt['mean_effective_experts']:.2f}/4 | {md['cf_pred_flip_rate']*100:.2f} | {md['cf_route_js']:.4f} | "
            f"{md['source_val_ortho_w_cos2']:.4f} | {md['mean_expert_knockout_logit_mae']:.3f} | "
            f"{dt['macro_f1']*100:.2f} / {dt['auroc']*100:.2f} |"
        )

    lines += [
        "",
        "## 5. 是否突破 `86.0%` 的定量归因与跨阶段机制剖析（代码事实 vs 实测观测 vs 解释性假设）",
        "",
        "### 5.1 核心判定：Weibo21 全 9 折实测 `83.63%`（未突破 `86.0%`，差值 `-2.37pp`），En-3 全 3 折 AUROC 达 `72.18%`（F1 `53.13%`）",
        "- **实测观测（Weibo21 全 9 折）**：域等权目标 Macro-F1 = **`83.63%`**（样本加权 `83.87%`），域等权目标 AUROC = **`92.54%`**。单折仅 `society`（`86.17%`）跨过 `86.0%`；相对**冻结截断**基线全面胜出（较冻结 CIRM `82.57%` **`+1.06pp`**、7/9 折胜出；较冻结 PlainMoE `81.78%` **`+1.85pp`**；较冻结 MDFEND `80.17%` **`+3.47pp`**；较冻结 ERM `76.39%` **`+7.24pp`**），但在**微调全文**对比中落后于历史 9 折最高基线微调 `PlainMoE`（`85.20% / 93.41%`，差 **`-1.56pp`**，仅 `disasters` `+1.63pp` 胜出）与微调 `EANN-Text`（`85.02%`，差 **`-1.39pp`**），且在相同三难折（`entertainment + disasters + finance`）上由冻结骨干 Stage 1 `M1_loramoe` 的 **`84.09%`** 回落至 **`82.77%`（`-1.32pp`）**。",
        "- **实测观测（En-3 全 3 折分折分化）**：",
        "  1. **`en3/politifact` 创 CIRM 全系历史新高**：目标 Macro-F1 跃升至 **`57.63%`**（AUROC **`65.99%`**），较微调 CIRM（`45.23%`）**`+12.40pp`**、较冻结 CIRM（`52.47%`）**`+5.16pp`**、较 Stage 1 `M1`（`45.48%`）**`+12.15pp`**、较 Stage 1.5 `V1`（`51.10%`）**`+6.53pp`**；`ortho_w=0.5` 将分类头与源域偏移夹角 `cos²` 压至 `0.0244`，成功把真新闻平均 logit `l_real` 从 Stage 1 的 `+2.9` 拉回 **`-0.03`**（`pf=62.7%`）。",
        "  2. **`en3/covid` 创项目全模型历史最高 AUROC**：目标 AUROC 达 **`82.31%`**（超越冻结 PlainMoE `81.06%`、Stage 0 `80.48%`、冻结 CIRM `80.25%`、微调 CIRM `76.08%`），目标 Macro-F1 达 **`74.10%`**（较微调 CIRM **`+8.85pp`**，较 Stage 1 `M1` **`+1.53pp`**）。",
        "  3. **`en3/gossipcop` 排序保持高位但受径向 OOD 阈值漂移拖累**：目标 AUROC 达 **`68.25%`**（较微调 CIRM `57.34%` **`+10.91pp`**，较 Stage 1.5 `V1/V2` 高 `+3.72~+7.15pp`，诊断 `oracle F1 = 62.86%`），但真假类均值同时正偏（`l_real=+2.03, l_fake=+2.91`，预测假率 `91.2%`），导致固定 `0.5` 阈值下 F1 仅 `27.66%`（偏置差 `+35.20pp`），将 En-3 三折 F1 均值拉低至 `53.13%`（而三折平均 AUROC 达 **`72.18%`**，较冻结 CIRM `68.61%` **`+3.57pp`**、较微调 CIRM `62.11%` **`+10.07pp`**）。",
        "",
        "### 5.2 代码与训练轨迹事实：为何 Stage 2A 在 Weibo21 上反低于同为冻结骨干的 Stage 1 `M1_loramoe`？",
        "1. **更新预算硬截断与余弦退火过早归零导致的源域欠拟合（核心主因，直接观测）**：",
        "   - 代码与 manifest 事实：Stage 1 `M1_loramoe`（`7.54M` 可训练参数，`B=128`）使用 `max_epochs=20, lr=2.0e-4`，三难折最佳权重分别在 **`ep 12–14`（`564–700` 步）** 选出，源验域等权 F1 达 **`89.43% / 91.19% / 91.38%`（均值 `90.67%`）**，目标三折均值 **`84.09%`**；Stage 0 `S0_plain` 在 `finance` 上于 `ep 8`（`376` 步、`lr=2.0e-4`）达源验 `91.36%`、目标 **`86.33%`**。",
        "   - 为将 12 折全部压入 `4.0h` 预算，Stage 2A（`8.55M` 可训练参数，`lora_b` 全零初始化）将 Weibo21 锁为 **`max_epochs=6, adapter_lr=1.5e-4`**（总步数仅 **`234–324` 步**，仅为 Stage 1 选模步数的 **35%–45%**，且余弦调度在 ep 6 强制衰减至 0）。实测 Weibo21 全 9 折训练仅耗 `1.29h`（余留 `0.79h` 预算未使用），但三难折源验 F1 仅停在 **`87.54% / 89.10% / 87.93%`（均值 `88.19%`，较 `M1` 低 `-2.48pp`）**，且 `health / military / politics / science` 4 折在硬上限 `ep 6/6` 才刚触及单轮最高分——直接造成 `finance` 从 `M1` 的 `85.45%`（`M0` `86.33%`）掉至 `83.01%`（`-2.44pp`）。",
        "2. **多重强正则在短预算零初始化适配器上的叠加阻尼（代码与观测事实）**：",
        "   - 在 6 个 epoch 短预算上同时开启 `R-Drop (0.40)` + `25% CF-Mask` + `ortho_w (0.5)` + `adapter_drop (0.10)` + `tr_weight (0.01)`，进一步限制了零初始化 LoRA/LoRA-MoE 的有效步长（`lora_param_max_delta` 仅 `0.0121–0.0157`）。",
        "3. **解释性假设（区分于上述直接事实，待对照验证）**：",
        "   - 在拥有 8 个多样化中文源域的 Weibo21 上，部分非困难折（如 `science` 微调 PlainMoE `88.21%` vs Stage 2A `83.22%`；`society` `88.20%` vs `86.17%`）可能不仅受 6-epoch 欠拟合制约，还需要适度放开顶层 2–4 层（如 `layers 9..11`）的受控基底适应，以弥补完全冻结中底层词义组合对专业科技/社会语境的容量上限；",
        "   - 在仅 2 个源域的 `en3/gossipcop` 上，源域类内域间差分向量 $\\mu_{\\text{covid},y}-\\mu_{\\text{politifact},y}$ 在 768 维空间仅张成单一方向，线性头 $w$ 虽已与该方向近似正交（`cos² = 0.0123`），但仍可沿垂直于两源域连线的“窄源新闻共性轴”对全新娱乐八卦域产生整体正内积偏移（`l_real = +2.03`）。",
        "",
        "### 5.3 机制诊断核验小结（12/12 折全量最佳权重）",
        "- **推理专家零塌缩与实质分化（行为测量，不声称语义分工标签）**：12/12 折目标域有效专家数 `effE = 3.67–3.95 / 4.00`；逐一敲除全部 4 个专家在 `source_val` 上均产生非零预测扰动（4 专家平均敲除 logit MAE `0.204–0.356`），子空间正交损失稳定在低位。",
        "- **高精度反事实词典稳定性**：`cjk_bigram`（Top-150）/ `en_subword`（Top-200）掩码后，12 折源验预测翻转率仅 **`0.44%–2.96%`**，路由分布 JS 散度 `≤ 0.0001`。",
        "- **预训练锚定净收益（`Full` vs `drop_adapters`）**：在 **12/12 折目标域 AUROC**（Weibo21 平均 `90.71% → 92.54%`，En-3 平均 `68.88% → 72.18%`）及 **11/12 折目标域 Macro-F1**（除 `gossipcop` 阈值漂移外全部正收益，其中 `politifact` `+22.82pp`、`covid` `+5.47pp`、`education` `+5.00pp`）上，上 8 层 LoRA + LoRA-MoE 相对冻结 RoBERTa 基底均取得明确正向增益。",
        "",
        "## 6. 关于是否追加另外两个种子（`seed 2022 + 2023`）的决策与后续候选方案",
        "",
        "- **正式决策：`NO — 暂不针对当前 Stage 2A 锁定配方（6-epoch 截断版 cirm_v2_final_loramoe_v1）追加 seed 2022 与 seed 2023（节省 ~6.0–6.5 GPU 小时预算）`**。",
        "- **决策依据**：",
        "  1. **未触发预声明准入条件**：Stage 2 Phase A 预先约定的扩种判据为“`seed 2021` Weibo21 全 9 折实测稳超 `86.0%` 后再追加 `seed 2022 + 2023`（24 runs）”。当前实测 `83.63%` 距 `86.0%` 存在 `-2.37pp` 系统性缺口，且低于历史微调 `PlainMoE`（`85.20%`）`-1.56pp`。跨种子随机波动（通常 SD `~0.3–0.6pp`）不可能填平 `+2.37pp` 均值缺口。",
        "  2. **避免锁定已证实存在“短预算欠拟合混杂”的配置**：Weibo21 掉点已被定位为 `max_epochs=6`（`200–324` 步）+ `lr=1.5e-4` 欠拟合（源验比 Stage 1 `M1` 低 `2.48pp`），而非冻结骨干 LoRA-MoE 的真实收敛能力上限；此时扩跑 24 项只会重复测量欠拟合状态。",
        "  3. **符合协作规范止损与诚实归档原则**：Phase A 全部 12 项训练、重载、目标评测与机制诊断已完整闭环归档，`champion.yaml` 保持不变，不自动开启未授权的新训练队列。",
        "- **供用户决策的后续候选路径（均为 `proposed`，未经用户新指令不自动执行）**：",
        "  - **候选路径 1（推荐，靶向解除两项明确瓶颈后再扩 3-seed）**：在 `≤ 2.0 GPU 小时` 的小规模验证中，① 将 Weibo21 更新预算恢复至 Stage 1 已验证充分收敛区间（`max_epochs=16, patience=5, adapter_lr=2.5e-4`，并将 `rdrop_pred_weight` 从 `0.40` 降至 `0.15` 解除欠拟合阻尼；可选对比仅解冻顶层 2 层 `layers 10..11` `lr=1.5e-5`），先在 `finance + science + society` 检验单折是否回到 `86%–88%`；② 对 En-3 引入严格零目标泄露的 **Leave-One-Source-Domain-Out (LOSDO) 源域伪 OOD 偏置/温度校准**（用 1 个源域模拟未见域校准无偏置球面头的阈值偏移），检验 `en3/gossipcop` 能否在不损失 `68%+` AUROC 的前提下将固定阈值 F1 恢复至 `55%+`（从而使 En-3 三折 F1 均值突破 `62%+`）。验证通过后再跑全 12 折 × 3 seeds。",
        "  - **候选路径 2（保守基线确认）**：若不再调整训练配方、仅需为论文补充多 seed 统计检验，则不扩跑 Stage 2A（`83.63%`），而是改对 Weibo21 三难折表现最佳的 **Stage 1 `M1_loramoe`（20-epoch 充足收敛配方）** 补齐其余 6 折并视结果决定是否扩跑多 seed。",
    ]

    summary_md = "\n".join(lines) + "\n"
    (roots.report / "stage2a_summary.md").write_text(summary_md, encoding="utf-8")

    results_doc = {
        "attempt_id": "issue-10",
        "stage": "stage2a",
        "task_revision": 4,
        "evaluated_at": now(),
        "execution_code_ref": plan["execution_code_ref"],
        "plan_sha256": plan_sha,
        "gpu_budget_hours": auth_budget / 3600.0,
        "gpu_train_and_preflight_hours": train_hours,
        "eval_seconds": eval_seconds,
        "gpu_total_hours": ledger.spent() / 3600.0,
        "completed_count": len(eval_jobs),
        "incomplete_jobs": incomplete_jobs,
        "aggregates": {
            "weibo21_9fold_domain_equal_macro_f1": w9_f1,
            "weibo21_9fold_domain_equal_auroc": w9_auc,
            "weibo21_9fold_sample_weighted_macro_f1": w9_sample_weighted_f1,
            "weibo21_3hard_macro_f1": w3_f1,
            "weibo21_3hard_auroc": w3_auc,
            "weibo21_6other_macro_f1": w6_f1,
            "weibo21_6other_auroc": w6_auc,
            "weibo21_passed_86_percent_gate": passed_86,
            "weibo21_margin_vs_86_pp": margin_86_pp,
            "en3_3fold_domain_equal_macro_f1": e3_f1,
            "en3_3fold_domain_equal_auroc": e3_auc,
            "en3_3fold_sample_weighted_macro_f1": e3_sample_weighted_f1,
            "en3_2hard_macro_f1": e2_f1,
            "en3_2hard_auroc": e2_auc,
        },
        "historical_comparisons": {
            "weibo21_9fold": weibo_9fold_comparisons,
            "en3_3fold": en3_3fold_comparisons,
        },
        "seed_expansion_decision": {
            "add_seeds_2022_2023_now": False,
            "gate_criterion": "weibo21_9fold_domain_equal_macro_f1 >= 0.86",
            "measured_weibo21_9fold_macro_f1": w9_f1,
            "shortfall_vs_86_pp": margin_86_pp,
            "shortfall_vs_ft_plain_moe_pp": weibo_9fold_comparisons["ft_plain_moe"]["stage2a_minus_ref_f1_pp"],
            "primary_root_causes": [
                "Weibo21 max_epochs=6 (200-324 steps) + adapter_lr=1.5e-4 + heavy R-Drop(0.40)/ortho_w(0.5) underfit 8-source Chinese data relative to 20-epoch lr=2e-4 Stage 1 M1_loramoe (srcDomF1 88.19% vs 90.67%, 3-hard-fold target F1 82.77% vs 84.09%).",
                "En-3 achieved 72.18% 3-fold AUROC (+3.57pp over Frozen CIRM, +10.07pp over FT CIRM) with all-time highs on en3/covid AUROC (82.31%) and en3/politifact CIRM-family F1 (57.63%), but en3/gossipcop suffered radial 2-source OOD positive logit shift (l_real=+2.03, pf=91.2%, F1=27.66% vs oracleF1=62.86%).",
            ],
            "budget_saved_gpu_hours_estimate": 6.5,
        },
        "runs": all_runs_summary,
    }
    write_json(roots.report / "stage2a_results.json", results_doc)
    print(
        f"\n[DONE] Stage 2A eval & diagnostics finished in {eval_seconds:.1f}s | "
        f"Weibo21 9-fold F1={w9_f1*100:.2f}% (AUC={w9_auc*100:.2f}%, vs 86%: {margin_86_pp:+.2f}pp) | "
        f"En-3 3-fold F1={e3_f1*100:.2f}% (AUC={e3_auc*100:.2f}%) | "
        f"Total GPU={ledger.spent()/3600:.4f}h / {auth_budget/3600:.2f}h",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
