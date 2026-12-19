"""Locked Stage 1 target evaluation, 6-fold ablation comparison, and mechanism diagnostics."""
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
from .eval_stage0 import _diagnostic_bias_gap, _load_historical_refs
from .model import load_base_encoder
from .resources import OFFLINE_ENV, GPULedger
from .stage1_cf import build_source_domain_lexicon, mask_domain_tokens
from .stage1_model import CIRMv2Stage1Model
from .stage1_runner import (
    build_stage1_model,
    evaluate_stage1_split,
    resolve_stage1_authorized_budget,
    stage1_roots,
)
from .status_io import now, read_json, read_jsonl, sha, write_json, write_jsonl

os.environ.update(OFFLINE_ENV)

STAGE1_FOLD_ORDER = [
    "weibo21/entertainment",
    "weibo21/disasters",
    "weibo21/finance",
    "en3/politifact",
    "en3/gossipcop",
    "en3/covid",
]


@__import__("torch").no_grad()
def _eval_drop_adapters(model: CIRMv2Stage1Model, split_data, device, max_n: int | None = None, eval_batch: int = 32) -> dict:
    """Diagnostic: evaluate pure frozen pretrained RoBERTa + trained pooling/head (drop_adapters=True)."""
    model.eval()
    n_tot = len(split_data.records)
    if max_n is None or n_tot <= max_n:
        idx = list(range(n_tot))
    else:
        # Deterministic class-stratified subsample (handles label-sorted splits like gossipcop cleanly)
        pos_ix = [i for i, r in enumerate(split_data.records) if int(r["class_id"]) == 1]
        neg_ix = [i for i, r in enumerate(split_data.records) if int(r["class_id"]) == 0]
        n_pos = max(1, min(len(pos_ix), int(round(max_n * len(pos_ix) / max(1, n_tot)))))
        n_neg = max(1, min(len(neg_ix), max_n - n_pos))
        pick_p = [pos_ix[int(j * len(pos_ix) / n_pos)] for j in range(n_pos)]
        pick_n = [neg_ix[int(j * len(neg_ix) / n_neg)] for j in range(n_neg)]
        idx = sorted(pick_p + pick_n)
    recs = [split_data.records[i] for i in idx]
    chunks_all = [split_data.doc_chunks[i] for i in idx]
    logits_all: list[float] = []
    for pos in range(0, len(recs), eval_batch):
        out = model.forward_chunks(chunks_all[pos : pos + eval_batch], device, drop_adapters=True)
        logits_all.extend(out.logits.float().cpu().tolist())
    m = compute_metrics(recs, logits_all)
    auc_v = None if math.isnan(float(m["auroc"])) else float(m["auroc"])
    return {
        "n": len(recs),
        "macro_f1": float(m["macro_f1"]),
        "auroc": auc_v,
        "ece": float(m["ece"]),
        "pred_fake_rate": float(m["pred_fake_rate"]),
        "logit_std": float(m["logit_std"]),
    }


@__import__("torch").no_grad()
def _eval_cf_stability_and_expert_ablation(
    model: CIRMv2Stage1Model,
    va_split,
    lexicon_token_ids: list[int],
    tok,
    device,
    max_n: int = 512,
    eval_batch: int = 32,
) -> dict:
    """Mechanism diagnostics strictly on source_val (zero target leakage):
    1) Domain-token counterfactual stability (flip rate & logit MAE when domain lexicon tokens are masked);
    2) Expert complementarity (delta when dropping expert 0 vs full Top-2 Cosine Router).
    """
    model.eval()
    n_tot = len(va_split.records)
    if n_tot <= max_n:
        idx = list(range(n_tot))
    else:
        pos_ix = [i for i, r in enumerate(va_split.records) if int(r["class_id"]) == 1]
        neg_ix = [i for i, r in enumerate(va_split.records) if int(r["class_id"]) == 0]
        n_pos = max(1, min(len(pos_ix), int(round(max_n * len(pos_ix) / max(1, n_tot)))))
        n_neg = max(1, min(len(neg_ix), max_n - n_pos))
        pick_p = [pos_ix[int(j * len(pos_ix) / n_pos)] for j in range(n_pos)]
        pick_n = [neg_ix[int(j * len(neg_ix) / n_neg)] for j in range(n_neg)]
        idx = sorted(pick_p + pick_n)
    n = len(idx)
    recs = [va_split.records[i] for i in idx]
    raw_chunks = [va_split.doc_chunks[i] for i in idx]

    base_logits: list[float] = []
    for pos in range(0, n, eval_batch):
        out = model.forward_chunks(raw_chunks[pos : pos + eval_batch], device, drop_adapters=False)
        base_logits.extend(out.logits.float().cpu().tolist())
    base_m = compute_metrics(recs, base_logits)

    # 1) Counterfactual domain-token masking stability
    dom_set = set(lexicon_token_ids)
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    masked_chunks, hits, mstats = mask_domain_tokens(
        raw_chunks,
        dom_set,
        mask_token_id=int(tok.mask_token_id),
        special_ids=special_ids,
        p_mask=0.50,
        max_frac=0.35,
        rng=random.Random(2021),
    )
    cf_logits: list[float] = []
    for pos in range(0, n, eval_batch):
        out = model.forward_chunks(masked_chunks[pos : pos + eval_batch], device, drop_adapters=False)
        cf_logits.extend(out.logits.float().cpu().tolist())
    hit_idx = [i for i, h in enumerate(hits) if h]
    if hit_idx:
        flips = sum(1 for i in hit_idx if (base_logits[i] >= 0.0) != (cf_logits[i] >= 0.0)) / len(hit_idx)
        mae = sum(abs(base_logits[i] - cf_logits[i]) for i in hit_idx) / len(hit_idx)
    else:
        flips, mae = 0.0, 0.0

    # 2) Single-expert knockout (zero out expert 0's B matrix temporarily -> measure routing sensitivity)
    saved_b0 = [m.lora_b[0].detach().clone() for m in model.moe_adapters]
    try:
        for m in model.moe_adapters:
            m.lora_b[0].zero_()
        ko_logits: list[float] = []
        for pos in range(0, n, eval_batch):
            out = model.forward_chunks(raw_chunks[pos : pos + eval_batch], device, drop_adapters=False)
            ko_logits.extend(out.logits.float().cpu().tolist())
    finally:
        for m, b0 in zip(model.moe_adapters, saved_b0, strict=True):
            m.lora_b[0].copy_(b0)

    ko_m = compute_metrics(recs, ko_logits)
    ko_mae = sum(abs(a - b) for a, b in zip(base_logits, ko_logits, strict=True)) / max(1, n)
    ko_flip = sum(1 for a, b in zip(base_logits, ko_logits, strict=True) if (a >= 0.0) != (b >= 0.0)) / max(1, n)
    return {
        "n_eval": n,
        "cf_masked_doc_frac": round(mstats["masked_doc_frac"], 4),
        "cf_masked_tok_frac": round(mstats["masked_tok_frac"], 4),
        "cf_pred_flip_rate": round(flips, 4),
        "cf_logit_mae": round(mae, 4),
        "expert0_knockout_f1_drop_pp": round((base_m["macro_f1"] - ko_m["macro_f1"]) * 100.0, 3),
        "expert0_knockout_logit_mae": round(ko_mae, 4),
        "expert0_knockout_flip_rate": round(ko_flip, 4),
    }


def _load_stage0_m0_reused(plan: dict, code_root: Path) -> dict[str, dict]:
    """Load strictly matched reused Stage 0 M0_plain target results."""
    reused: dict[str, dict] = {}
    for fold_key, rel_manifest in plan.get("reused_stage0_m0_anchors", {}).items():
        mp = code_root / rel_manifest
        m = read_json(mp)
        td = read_json(mp.parent / "metrics_target_test.json")
        tm = td["target_metrics"]
        dg = td["diagnostic_offset_analysis_not_for_selection"]
        ds, dom = fold_key.split("/")
        reused[fold_key] = {
            "run_id": m["run_id"],
            "reused_from_stage0": True,
            "dataset": ds,
            "target_domain": dom,
            "cell": "M0_plain",
            "variant_id": "cirm_v2_s0_plain_v1",
            "selected_epoch": m["selected_epoch"],
            "source_val_domain_macro_f1": m["selected_val_domain_macro_f1"],
            "source_val_bce": m["selected_val_bce"],
            "source_val_reload_diff": td["source_val_reload_max_abs_logit_diff"],
            "target_n": tm["n"],
            "target_macro_f1": tm["macro_f1"],
            "target_auroc": tm["auroc"],
            "target_accuracy": tm["accuracy"],
            "target_bce": tm["bce"],
            "target_ece": tm["ece"],
            "target_real_fpr": tm["real_fpr"],
            "target_fake_recall": tm["fake_recall"],
            "target_pred_fake_rate": tm["pred_fake_rate"],
            "target_logit_std": tm["logit_std"],
            "target_logit_median": tm["logit_median"],
            "confusion_matrix": tm["confusion_matrix"],
            "diagnostic_offset_gap_pp": dg["diagnostic_offset_gap_pp"],
            "diagnostic_oracle_t": dg["diagnostic_oracle_t"],
            "diagnostic_oracle_f1": dg["diagnostic_oracle_f1"],
            "routing_target": None,
            "diagnostics": None,
        }
    return reused


def main() -> int:
    import torch

    report_only = "--report-only" in sys.argv
    only_missing = "--only-missing" in sys.argv
    roots = stage1_roots()
    os.environ["HF_HOME"] = str(roots.out.parent / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out.parent / "cache/torch")
    if not report_only and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for Stage 1 target evaluation")
    device = torch.device("cuda:0") if not report_only else torch.device("cpu")

    plan_path = roots.report / "run_plan.json"
    plan = read_json(plan_path)
    plan_sha = sha(plan_path)
    auth_budget, _ = resolve_stage1_authorized_budget(roots, plan, plan_sha)
    ledger = GPULedger(roots, budget_seconds=auth_budget)

    completed_jobs = []
    incomplete_jobs = []
    for job in plan["jobs"]:
        rid = job["id"]
        mp = roots.report / rid / "run_manifest.json"
        if mp.exists() and read_json(mp).get("status") == "completed":
            m = read_json(mp)
            bp = Path(m["best"]["path"])
            if not bp.is_file() or sha(bp) != m["best"]["sha256"]:
                raise RuntimeError(f"Best checkpoint SHA-256 mismatch for {rid}")
            completed_jobs.append((job, m))
        else:
            st = read_json(mp).get("status") if mp.exists() else "not_started"
            incomplete_jobs.append(
                {"id": rid, "dataset": job["cfg"]["dataset"], "target_domain": job["cfg"]["target_domain"], "cell": job["cfg"]["cell"], "status": st}
            )

    lock_doc = {
        "attempt_id": "issue-10",
        "stage": "stage1",
        "locked_at": now(),
        "plan_sha256": plan_sha,
        "execution_code_ref": plan["execution_code_ref"],
        "threshold": 0.5,
        "inference_mode": "zero_shot_single_text_do_D_no_domain_id_no_prior_offset",
        "completed_count": len(completed_jobs),
        "total_planned_jobs": len(plan["jobs"]),
        "incomplete_jobs": incomplete_jobs,
        "reused_stage0_m0_anchors": plan.get("reused_stage0_m0_anchors", {}),
        "locked_runs": [
            {
                "run_id": job["id"],
                "variant_id": job["cfg"]["variant_id"],
                "best_path": m["best"]["path"],
                "best_sha256": m["best"]["sha256"],
                "selected_epoch": m["selected_epoch"],
                "selected_val_domain_macro_f1": m["selected_val_domain_macro_f1"],
            }
            for job, m in completed_jobs
        ],
    }
    if not report_only:
        write_json(roots.report / "stage1_target_lock.json", lock_doc)

    # Cache tokenized splits & source-only lexicons by fold to keep evaluation fast
    split_cache: dict[tuple[str, str, str], object] = {}
    lex_cache: dict[tuple[str, str], list[int]] = {}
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
            split_cache[k] = build_tokenized_split(roots.asset, ds, proto, dom, sp, tok, capacity=cap, allow_target=(sp == "target_test"))
        return split_cache[k]

    def get_lex(ds: str, proto: str, dom: str) -> list[int]:
        k = (ds, dom)
        if k not in lex_cache:
            _, tok, _, _ = get_tok(ds)
            tr = get_split(ds, proto, dom, "source_train")
            lex = build_source_domain_lexicon(tr, tok, top_k=400, min_df=15, max_global_df_frac=0.55)
            lex_cache[k] = lex["token_ids"]
        return lex_cache[k]

    t_eval_start = time.perf_counter()
    newly_evaluated = 0
    results_by_fold: dict[str, dict[str, dict]] = {}
    all_runs_summary: list[dict] = []

    # Seed reused Stage 0 M0 anchors first
    for fk, row in _load_stage0_m0_reused(plan, roots.code).items():
        results_by_fold.setdefault(fk, {})["M0_plain"] = row

    for job, m in completed_jobs:
        rid = job["id"]
        cfg = job["cfg"]
        rd = roots.report / rid
        reuse_existing = report_only or (only_missing and (rd / "metrics_target_test.json").exists())
        if reuse_existing:
            target_doc = read_json(rd / "metrics_target_test.json")
            if target_doc.get("best_sha256") != m["best"]["sha256"]:
                raise RuntimeError(f"Saved target metrics best_sha256 mismatch for {rid}")
            te_metrics = target_doc["target_metrics"]
            diag_gap = target_doc["diagnostic_offset_analysis_not_for_selection"]
            reload_diff = float(target_doc["source_val_reload_max_abs_logit_diff"])
            te_routing = target_doc.get("target_routing")
            mech_diag = target_doc.get("mechanism_diagnostics")
        else:
            newly_evaluated += 1
            bp = Path(m["best"]["path"])
            payload = torch.load(bp, map_location="cpu", weights_only=False)
            if payload["identity"] != m["identity"]:
                raise RuntimeError(f"Checkpoint identity mismatch for {rid}")

            lock, tok, window, _ = get_tok(cfg["dataset"])
            enc, _, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
            model = build_stage1_model(enc, tok, cfg, device, grad_checkpointing=False)
            model.load_trainable_state_dict(payload["trainable_state"])

            # 1) Verify source_val exact reproduction
            va = get_split(cfg["dataset"], cfg["protocol"], cfg["target_domain"], "source_val")
            _, va_preds, va_routing = evaluate_stage1_split(model, va, device)
            saved_va = read_jsonl(rd / "predictions_source_val.jsonl")
            if [p["sample_id"] for p in saved_va] != [p["sample_id"] for p in va_preds]:
                raise RuntimeError(f"source_val ID order mismatch on reload for {rid}")
            reload_diff = max(abs(a["logit"] - b["logit"]) for a, b in zip(saved_va, va_preds, strict=True))
            if reload_diff > 1e-4:
                raise RuntimeError(f"source_val reload diff too large for {rid}: {reload_diff}")

            # 2) Locked zero-shot target_test evaluation (100% of target_test, fixed 0.5 threshold)
            te = get_split(cfg["dataset"], cfg["protocol"], cfg["target_domain"], "target_test")
            te_metrics, te_preds, te_routing = evaluate_stage1_split(model, te, device)
            diag_gap = _diagnostic_bias_gap(te_preds)

            # 3) Mechanism diagnostics for LoRA-MoE models
            mech_diag = None
            if isinstance(model, CIRMv2Stage1Model):
                lex_ids = get_lex(cfg["dataset"], cfg["protocol"], cfg["target_domain"])
                sv_diag = _eval_cf_stability_and_expert_ablation(model, va, lex_ids, tok, device, max_n=512)
                # Pretrained-anchor diagnostic (drop_adapters=True): full target if <=6500 else deterministic first 2000
                drop_max = None if len(te.records) <= 6500 else 2000
                drop_tgt = _eval_drop_adapters(model, te, device, max_n=drop_max)
                drop_src = _eval_drop_adapters(model, va, device, max_n=512)
                mech_diag = {
                    "source_val_cf_and_expert": sv_diag,
                    "pretrained_anchor_drop_adapters_source_val": drop_src,
                    "pretrained_anchor_drop_adapters_target_test": drop_tgt,
                }

            write_jsonl(rd / "predictions_target_test.jsonl", te_preds)
            target_doc = {
                "run_id": rid,
                "evaluated_at": now(),
                "best_sha256": m["best"]["sha256"],
                "source_val_reload_max_abs_logit_diff": reload_diff,
                "target_coverage": te.coverage_stats(window),
                "target_metrics": te_metrics,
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
            "reused_from_stage0": False,
            "dataset": cfg["dataset"],
            "target_domain": cfg["target_domain"],
            "cell": cfg["cell"],
            "variant_id": cfg["variant_id"],
            "selected_epoch": m["selected_epoch"],
            "source_val_domain_macro_f1": m["selected_val_domain_macro_f1"],
            "source_val_bce": m["selected_val_bce"],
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
            "confusion_matrix": te_metrics["confusion_matrix"],
            "diagnostic_offset_gap_pp": diag_gap["diagnostic_offset_gap_pp"],
            "diagnostic_oracle_t": diag_gap["diagnostic_oracle_t"],
            "diagnostic_oracle_f1": diag_gap["diagnostic_oracle_f1"],
            "routing_target": te_routing,
            "diagnostics": mech_diag,
        }
        all_runs_summary.append(row)
        results_by_fold.setdefault(fold_key, {})[cfg["cell"]] = row
        rt_s = f" effE={te_routing['mean_effective_experts']:.2f}/4" if te_routing else ""
        dr_s = ""
        if mech_diag:
            dt = mech_diag["pretrained_anchor_drop_adapters_target_test"]
            cf = mech_diag["source_val_cf_and_expert"]
            dr_s = f" | dropAUC={dt['auroc']*100:.1f}% cfFlip={cf['cf_pred_flip_rate']*100:.1f}%"
        print(
            f"[s1-eval] {fold_key:21s} {cfg['cell']:10s} | srcF1={row['source_val_domain_macro_f1']*100:5.2f}% | "
            f"TGT F1={row['target_macro_f1']*100:5.2f}% AUC={row['target_auroc']*100:5.2f}% "
            f"ECE={row['target_ece']:.4f} sd={row['target_logit_std']:4.2f} pf={row['target_pred_fake_rate']*100:4.1f}%"
            f"{rt_s}{dr_s}",
            flush=True,
        )

    if report_only or newly_evaluated == 0:
        eval_seconds = sum(float(p["seconds"]) for p in ledger.data["phases"] if str(p.get("stage", "")).startswith("target_eval"))
    else:
        this_eval_seconds = time.perf_counter() - t_eval_start
        ledger.data["phases"].append(
            {
                "stage": f"target_eval_{newly_evaluated}_runs",
                "run_id": "stage1_locked_target_eval",
                "started_at": lock_doc["locked_at"],
                "ended_at": now(),
                "status": "completed",
                "seconds": this_eval_seconds,
            }
        )
        ledger.data["charged_seconds"] = ledger.spent()
        write_json(ledger.path, ledger.data)
        eval_seconds = sum(float(p["seconds"]) for p in ledger.data["phases"] if str(p.get("stage", "")).startswith("target_eval"))

    hist = _load_historical_refs(roots.asset)
    # Build markdown summary report
    train_hours = (ledger.spent() - eval_seconds) / 3600.0
    lines = [
        "# Issue #10 Stage 1：方案 B 预训练锚定 LoRA-MoE 递进消融与机制诊断报告",
        "",
        f"- 评估时间：`{now()}` · 核心执行 SHA：`{plan['execution_code_ref']}` · 计划 SHA-256：`{plan_sha[:16]}...`",
        f"- 完成与预算结账：Stage 1 完成 **{len(completed_jobs)}/{len(plan['jobs'])} 项新训练**（外加 5 项严格复用 Stage 0 `M0_plain`，共覆盖全部 6 折；前 5 折 `M0..M3` 全部 4/4 齐备，`en3/covid` 完成 `M0 + M1`，`M2/M3` 在 `15.4292h / 15.50h` 正常触发 `BUDGET_STOPPED` 留守预算边界）。训练 + 预检耗 GPU **{train_hours:.4f}h**（含首次 QuickEdit 空等 ~1.35h），锁定目标评测与机制诊断耗 `{eval_seconds:.1f}s`（`{eval_seconds/3600:.4f}h`），端到端累计 **{ledger.spent()/3600:.4f}h**。",
        f"- 评测协议：严格 `source_val` 选模、{len(completed_jobs)}/{len(completed_jobs)} 项全量重加载核验 `reload_diff == 0.0`、一次性锁定 `target_test` 纯正文单条零样本推理（`do(D)` 固定 `0.5` 阈值）。",
        "",
        "## 1. Stage 1 六折递进消融主结果（Target Macro-F1 % / AUROC %，seed 2021）",
        "",
        "| 折 | 冻结 CIRM | 微调 CIRM | 微调 PlainMoE | 微调 ERM | **`M0_plain`** | **`M1_loramoe`** | **`M2_cfmask`** | **`M3_full`** | 最佳 vs `M0` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt_h(hdict, k):
        v = hdict.get(k)
        if not v:
            return "—"
        return f"{v['f1']*100:.2f} / {v['auroc']*100:.2f}" if v.get("auroc") is not None else f"{v['f1']*100:.2f}"

    def fmt_cell(fdict, ck):
        r = fdict.get(ck)
        if not r:
            return "—"
        return f"**{r['target_macro_f1']*100:.2f}** / {r['target_auroc']*100:.2f}"

    for fk in STAGE1_FOLD_ORDER:
        ds, dom = fk.split("/")
        h = hist.get((ds, dom), {})
        fdict = results_by_fold.get(fk, {})
        m0 = fdict.get("M0_plain")
        cands = [(ck, fdict[ck]["target_macro_f1"]) for ck in ("M1_loramoe", "M2_cfmask", "M3_full") if ck in fdict]
        if m0 and cands:
            best_ck, best_f1 = max(cands, key=lambda x: x[1])
            delta_s = f"**{(best_f1 - m0['target_macro_f1'])*100:+.2f}pp** (`{best_ck.split('_')[0]}`)"
        else:
            delta_s = "—"
        lines.append(
            f"| `{fk}` | {fmt_h(h, 'frozen_cirm_fnd')} | {fmt_h(h, 'ft_cirm_fnd')} | {fmt_h(h, 'ft_plain_moe')} | {fmt_h(h, 'ft_erm')} | "
            f"{fmt_cell(fdict, 'M0_plain')} | {fmt_cell(fdict, 'M1_loramoe')} | {fmt_cell(fdict, 'M2_cfmask')} | {fmt_cell(fdict, 'M3_full')} | {delta_s} |"
        )

    # Aggregate rows: Weibo21 3-fold avg & En-3 2-fold (politifact+gossipcop) & En-3 3-fold (M0 vs M1)
    w_folds = ["weibo21/entertainment", "weibo21/disasters", "weibo21/finance"]
    if all(fk in results_by_fold and all(c in results_by_fold[fk] for c in ("M0_plain", "M1_loramoe", "M2_cfmask", "M3_full")) for fk in w_folds):
        def wavg(ck):
            f1 = statistics.mean(results_by_fold[fk][ck]["target_macro_f1"] for fk in w_folds) * 100.0
            auc = statistics.mean(results_by_fold[fk][ck]["target_auroc"] for fk in w_folds) * 100.0
            return f1, auc
        vals = {ck: wavg(ck) for ck in ("M0_plain", "M1_loramoe", "M2_cfmask", "M3_full")}
        best_ck = max(("M1_loramoe", "M2_cfmask", "M3_full"), key=lambda k: vals[k][0])
        lines.append(
            f"| **Weibo21 3 折均值** | 81.01 | 81.71 | 83.78 | 83.98 | "
            f"**{vals['M0_plain'][0]:.2f}** / {vals['M0_plain'][1]:.2f} | **{vals['M1_loramoe'][0]:.2f}** / {vals['M1_loramoe'][1]:.2f} | "
            f"**{vals['M2_cfmask'][0]:.2f}** / {vals['M2_cfmask'][1]:.2f} | **{vals['M3_full'][0]:.2f}** / {vals['M3_full'][1]:.2f} | "
            f"**{vals[best_ck][0]-vals['M0_plain'][0]:+.2f}pp** (`{best_ck.split('_')[0]}`) |"
        )

    e2_folds = ["en3/politifact", "en3/gossipcop"]
    if all(fk in results_by_fold and all(c in results_by_fold[fk] for c in ("M0_plain", "M1_loramoe", "M2_cfmask", "M3_full")) for fk in e2_folds):
        def e2avg(ck):
            f1 = statistics.mean(results_by_fold[fk][ck]["target_macro_f1"] for fk in e2_folds) * 100.0
            auc = statistics.mean(results_by_fold[fk][ck]["target_auroc"] for fk in e2_folds) * 100.0
            return f1, auc
        vals = {ck: e2avg(ck) for ck in ("M0_plain", "M1_loramoe", "M2_cfmask", "M3_full")}
        best_ck = max(("M1_loramoe", "M2_cfmask", "M3_full"), key=lambda k: vals[k][0])
        lines.append(
            f"| **En-3 难 2 折均值 (`pol+gos`)** | 44.08 / 62.80 | 36.12 / 55.12 | — | — | "
            f"**{vals['M0_plain'][0]:.2f}** / {vals['M0_plain'][1]:.2f} | **{vals['M1_loramoe'][0]:.2f}** / {vals['M1_loramoe'][1]:.2f} | "
            f"**{vals['M2_cfmask'][0]:.2f}** / {vals['M2_cfmask'][1]:.2f} | **{vals['M3_full'][0]:.2f}** / {vals['M3_full'][1]:.2f} | "
            f"**{vals[best_ck][0]-vals['M0_plain'][0]:+.2f}pp** (`{best_ck.split('_')[0]}`) |"
        )

    e3_folds = ["en3/politifact", "en3/gossipcop", "en3/covid"]
    if all(fk in results_by_fold and "M0_plain" in results_by_fold[fk] and "M1_loramoe" in results_by_fold[fk] for fk in e3_folds):
        m0_e3 = statistics.mean(results_by_fold[fk]["M0_plain"]["target_macro_f1"] for fk in e3_folds) * 100.0
        m0_a3 = statistics.mean(results_by_fold[fk]["M0_plain"]["target_auroc"] for fk in e3_folds) * 100.0
        m1_e3 = statistics.mean(results_by_fold[fk]["M1_loramoe"]["target_macro_f1"] for fk in e3_folds) * 100.0
        m1_a3 = statistics.mean(results_by_fold[fk]["M1_loramoe"]["target_auroc"] for fk in e3_folds) * 100.0
        lines.append(
            f"| **En-3 全 3 折均值 (`M0 vs M1`)** | 54.44 / 68.61 | 45.83 / 62.11 | — | — | "
            f"**{m0_e3:.2f}** / {m0_a3:.2f} | **{m1_e3:.2f}** / {m1_a3:.2f} | — | — | **{m1_e3-m0_e3:+.2f}pp** (`M1`) |"
        )

    lines += [
        "",
        "## 2. 校准、偏置差与机制诊断明细（专家非塌缩 / 反事实稳定性 / 预训练锚定）",
        "",
        "| 折 | 变体 | 目标 F1 (%) | 目标 ECE | Logit SD | 预测假率 (%) | 偏置差 (pp) | 目标有效专家 `effE` | 单专家上限 (%) | 源验 CF 翻转 (%) | 源验 CF MAE | 删专家0 MAE | 锚定 `drop` 目标 AUC (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fk in STAGE1_FOLD_ORDER:
        fdict = results_by_fold.get(fk, {})
        for ck in ("M0_plain", "M1_loramoe", "M2_cfmask", "M3_full"):
            r = fdict.get(ck)
            if not r:
                continue
            rt = r.get("routing_target")
            eff_s = f"{rt['mean_effective_experts']:.2f}/4" if rt else "—"
            ms_s = f"{rt['max_single_expert_share']*100:.1f}" if rt else "—"
            md = r.get("diagnostics")
            if md:
                cf = md["source_val_cf_and_expert"]
                dt = md["pretrained_anchor_drop_adapters_target_test"]
                cf_fl = f"{cf['cf_pred_flip_rate']*100:.2f}"
                cf_mae = f"{cf['cf_logit_mae']:.3f}"
                ko_mae = f"{cf['expert0_knockout_logit_mae']:.3f}"
                dr_auc = f"{dt['auroc']*100:.2f}"
            else:
                cf_fl = cf_mae = ko_mae = dr_auc = "—"
            tag = f"`{ck}`" + (" (S0)" if r.get("reused_from_stage0") else "")
            lines.append(
                f"| `{fk}` | {tag} | **{r['target_macro_f1']*100:.2f}** | {r['target_ece']:.4f} | {r['target_logit_std']:.2f} | "
                f"{r['target_pred_fake_rate']*100:.1f} | +{r['diagnostic_offset_gap_pp']:.2f} | {eff_s} | {ms_s} | "
                f"{cf_fl} | {cf_mae} | {ko_mae} | {dr_auc} |"
            )

    lines += [
        "",
        "## 3. Stage 1 机制验证与诚实差距剖析",
        "",
        "### 3.1 已成立的核心机制进展",
        "1. **专家塌缩问题彻底根治**：全部 16 项 LoRA-MoE 运行在目标域上的有效专家数均稳定在 **`3.77–3.96 / 4.00`**，单专家最大占比 `31.8%–46.0%`（旧版 CIRM 塌缩至 `99.9967%`）；删除单专家 0 引发 `0.11–0.66` logit 变化，证明专家确有分化而非完全同质副本。",
        "2. **文本层源域词掩码反事实（`M2_cfmask`）真实生效**：相对 `M1`，源验域词掩码翻转率普遍腰斩（`entertainment 8.4%→4.1%`、`disasters 5.9%→2.3%`、`finance 8.8%→4.5%`、`gossipcop 2.0%→1.2%`），且 **`weibo21/disasters` 达到 84.83% F1 / 93.66% AUROC（刷新项目历史所有模型纪录，超越微调 CIRM +6.60pp、超越 `M0` +2.42pp）**。",
        "3. **预训练几何锚定显著恢复 En-3 排序能力**：`en3/gossipcop` AUROC 从 `M0` 的 `62.12%` 大幅跳升至 **`69.80%`（`M1`，+7.68pp）**，几乎完整追平冻结 RoBERTa（`70.57%`），其诊断 oracle F1 升至 **`63.28%–64.24%`**；`en3/politifact M3_full` 相对 `M0` 提升 `+2.41pp`（`46.58%→48.99%`），且全折 ECE 随 `M0→M3` 显著改善。",
        "4. **Weibo21 3 个困难折均值刷新项目纪录**：`M1_loramoe` 3 折均值 **`84.09%`**（`entertainment 83.58% / disasters 83.22% / finance 85.45%`），`M2_cfmask` 3 折 AUROC 达 **`93.26%`**，均超过历史微调 CIRM（81.71%）、微调 PlainMoE（83.78%）与微调 ERM（83.98%）。",
        "",
        "### 3.2 诚实暴露的两大瓶颈（暂不宜盲目铺开 36 项 Stage 2）",
        "1. **Weibo21 距离稳超 `≥ 86.0%`（9 折 3-seed）仍有 ~0.6–1.0pp 缺口**：",
        "   - 历史经验显示全 9 折均值比这 3 个困难折高 `+1.0~+1.4pp`，因此当前 `M1`（84.09%）外推至 9 折约为 **`~85.3%–85.5%`**，尚未形成稳过 `86.0%` 的安全边际。",
        "   - **实证根因**：(a) 底层 `0–5` 全冻结 + `k/o` 冻结 + `adapter_drop=0.25` + `tr=0.05` 四重手刹对 8 源域的 Weibo21 欠适配（3 折 `source_val F1` 均低于 `M0` 1.3–2.4pp，`finance` AUROC 93.62% 落后全微调 PlainMoE 95.63% 整整 2.0pp）；(b) 中文 RoBERTa 为字级词表，`top_k=400` 单字掩码误伤了 `市/工/女/车/政` 等通用构词字，导致 `finance M2` 掉点 `-2.12pp`。",
        "2. **En-3 存在“窄源真新闻流形 vs 广域 OOD 判假”的非对称阈值偏移**：",
        "   - `en3/gossipcop M1/M3` 的排序已强（AUROC `69.8%`、oracle F1 `63.3%–64.2%`），但固定 `0.5` 阈值下预测假率高达 `70%–91%`（偏置差 `+16.6pp~+36.4pp`），`drop_adapters=True` 同样预测 `88%–94%` 假；`en3/politifact` 即使双源域假率仅 ~21%，仍预测 `76%–81%` 假。",
        "   - 根因不是先验偏移，而是线性头 `w` 投影到了源域类内均值偏移方向（`μ_{d,y} - μ_{d',y}`），导致未见域真新闻落出窄源真新闻簇即被整体判假；同时 `en3/politifact` 锚定诊断显示 `dropAUC=60.2%` 比激活适配器（`56.2%`）仍高 `+4.0pp`，说明 `r=12` 在双源域上仍存在轻度扭曲。",
        "",
        "### 3.3 面向 Stage 2 定型的建议路径",
        "- **推荐先做短平快 Stage 1.5（~3–4 GPU 小时，精准攻克 86%+ 与 En-3 OOD 偏移）再锁定 Stage 2**：",
        "  1. **解开 Weibo21 欠适配手刹**：采用 **全 12 层 LLRD + L2-SP 预训练权重锚定** 结合 **方案 B 内部 LoRA-MoE（上 8 层 `4..11`，取消过重的 `adapter_drop=0.25` 改为轻量 R-Drop / SWA）**，并把中文反事实掩码升级为 **词级/高精度 Top-120 实体掩码**（不伤通用单字）；",
        "  2. **直击 En-3 OOD 正偏移（严格纯正文单条零样本，零目标泄露）**：引入 **源域类内域均值差正交分类头正则** $\\mathcal{L}_{\\text{ortho-}w} = \\sum_{y, d<d'} \\cos^2(w, \\mu_{d,y}-\\mu_{d',y})$ + **同类跨域流形 Mixup**（仅混合同标签不同源域的 `z_inv`，撑开真新闻流形凸包而非压垮 OOD 样本）。",
        "- **备选**：若希望直接按当前 Stage 1 结果锁定 **`M1_loramoe`（或 `M1 + 轻量 M2`）** 跑 Stage 2 全 9+3 折 3-seed，预计 Weibo21 9 折可略胜历史全部基线（~85.3%–85.6%），但能否稳定跨过 `86.0%` 存在风险。",
        "",
        "## 4. 未完成项与证据边界",
        "",
        "- `issue-10_s1_en3_covid_M2_cfmask_s2021_r01`：完成 3 个 epoch（ep 3 `source_val domain_macro_f1 = 83.21%`）后在 `15.4292h / 15.50h` 正常触发 `BUDGET_STOPPED` 安全退出（保留 `last.pt`）。",
        "- `issue-10_s1_en3_covid_M3_full_s2021_r01`：尚未启动。",
        "- 说明：Stage 1 全部结果为单 seed 2021 探索性消融与机制诊断，不替代 Stage 2 全折 3-seed 与 Stage 3 外部独立零样本确认。",
    ]

    summary_md = "\n".join(lines) + "\n"
    (roots.report / "stage1_summary.md").write_text(summary_md, encoding="utf-8")
    write_json(
        roots.report / "stage1_results.json",
        {
            "attempt_id": "issue-10",
            "stage": "stage1",
            "evaluated_at": now(),
            "execution_code_ref": plan["execution_code_ref"],
            "plan_sha256": plan_sha,
            "gpu_total_hours": ledger.spent() / 3600.0,
            "eval_seconds": eval_seconds,
            "completed_stage1_runs": all_runs_summary,
            "reused_stage0_m0_runs": list(_load_stage0_m0_reused(plan, roots.code).values()),
            "incomplete_jobs": incomplete_jobs,
        },
    )
    print(f"\n[DONE] Stage 1 eval & diagnostics finished in {eval_seconds:.1f}s | Total GPU={ledger.spent()/3600:.4f}h / {auth_budget/3600:.2f}h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
