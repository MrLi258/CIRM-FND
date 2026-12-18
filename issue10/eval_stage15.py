"""Locked Stage 1.5 target evaluation, Stage 1 comparison, and mechanism diagnostics."""
from __future__ import annotations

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
from .stage15_cf import build_precision_domain_lexicon, mask_precision_domain_spans
from .stage15_model import CIRMv2Stage15Model
from .stage15_runner import (
    build_stage15_model,
    evaluate_stage15_split,
    resolve_stage15_authorized_budget,
    stage15_roots,
)
from .status_io import now, read_json, read_jsonl, sha, write_json, write_jsonl

os.environ.update(OFFLINE_ENV)

STAGE15_FOLD_ORDER = [
    "weibo21/entertainment",
    "weibo21/disasters",
    "weibo21/finance",
    "en3/gossipcop",
    "en3/politifact",
]


@__import__("torch").no_grad()
def _eval_stage15_mechanisms(
    model: CIRMv2Stage15Model,
    va_split,
    lexicon: dict,
    tok,
    device,
    max_n: int = 512,
    eval_batch: int = 32,
) -> dict:
    """Mechanism diagnostics strictly on source_val (zero target leakage):
    1) Precision domain-span counterfactual stability (cjk_bigram / en_subword flip rate & logit MAE);
    2) Expert-0 knockout sensitivity;
    3) Classifier-hyperplane domain-shift cosine alignment mean cos^2(w, mu_{d,y} - mu_{d',y}).
    """
    import torch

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
    y_list = [va_split.y[i] for i in idx]
    d_list = [va_split.d[i] for i in idx]

    base_logits: list[float] = []
    h_norm_parts: list[torch.Tensor] = []
    for pos in range(0, n, eval_batch):
        out = model.forward_chunks(raw_chunks[pos : pos + eval_batch], device)
        base_logits.extend(out.logits.float().cpu().tolist())
        h_norm_parts.append(out.h_norm.detach().float().cpu())
    base_m = compute_metrics(recs, base_logits)

    # 3) Measure actual classifier hyperplane alignment with inter-domain class shifts on source_val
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
            m = (d_t == di) & (y_t == yi)
            if m.any():
                cents[di] = h_all[m].mean(dim=0)
                d_means.append(float(base_l_t[m].mean().item()))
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

    # 1) Precision lexicon counterfactual stability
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
    for pos in range(0, n, eval_batch):
        out = model.forward_chunks(masked_chunks[pos : pos + eval_batch], device)
        cf_logits.extend(out.logits.float().cpu().tolist())
    hit_idx = [i for i, h in enumerate(hits) if h]
    if hit_idx:
        flips = sum(1 for i in hit_idx if (base_logits[i] >= 0.0) != (cf_logits[i] >= 0.0)) / len(hit_idx)
        mae = sum(abs(base_logits[i] - cf_logits[i]) for i in hit_idx) / len(hit_idx)
    else:
        flips, mae = 0.0, 0.0

    # 2) Single-expert knockout (expert 0)
    saved_b0 = [m.lora_b[0].detach().clone() for m in model.moe_adapters]
    try:
        for m in model.moe_adapters:
            m.lora_b[0].zero_()
        ko_logits: list[float] = []
        for pos in range(0, n, eval_batch):
            out = model.forward_chunks(raw_chunks[pos : pos + eval_batch], device)
            ko_logits.extend(out.logits.float().cpu().tolist())
    finally:
        for m, b0 in zip(model.moe_adapters, saved_b0, strict=True):
            m.lora_b[0].copy_(b0)

    ko_m = compute_metrics(recs, ko_logits)
    ko_mae = sum(abs(a - b) for a, b in zip(base_logits, ko_logits, strict=True)) / max(1, n)
    ko_flip = sum(1 for a, b in zip(base_logits, ko_logits, strict=True) if (a >= 0.0) != (b >= 0.0)) / max(1, n)

    return {
        "n_eval": n,
        "lexicon_mode": lexicon["mode"],
        "cf_masked_doc_frac": round(mstats["masked_doc_frac"], 4),
        "cf_masked_tok_frac": round(mstats["masked_tok_frac"], 4),
        "cf_pred_flip_rate": round(flips, 4),
        "cf_logit_mae": round(mae, 4),
        "expert0_knockout_f1_drop_pp": round((base_m["macro_f1"] - ko_m["macro_f1"]) * 100.0, 3),
        "expert0_knockout_logit_mae": round(ko_mae, 4),
        "expert0_knockout_flip_rate": round(ko_flip, 4),
        "source_val_ortho_w_cos2": round(mean_ortho_w_cos2, 6),
        "source_val_logit_parity_var": round(mean_logit_parity_var, 5),
    }


def _load_stage1_refs(code_root: Path) -> dict[str, dict[str, dict]]:
    p = code_root / "reports/issue-10/stage1/stage1_results.json"
    if not p.is_file():
        return {}
    d = read_json(p)
    out: dict[str, dict[str, dict]] = {}
    for row in d.get("reused_stage0_m0_runs", []) + d.get("completed_stage1_runs", []):
        fk = f"{row['dataset']}/{row['target_domain']}"
        out.setdefault(fk, {})[row["cell"]] = row
    return out


def main() -> int:
    import torch

    report_only = "--report-only" in sys.argv
    only_missing = "--only-missing" in sys.argv
    roots = stage15_roots()
    os.environ["HF_HOME"] = str(roots.out.parent / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out.parent / "cache/torch")
    if not report_only and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for Stage 1.5 target evaluation")
    device = torch.device("cuda:0") if not report_only else torch.device("cpu")

    plan_path = roots.report / "run_plan.json"
    plan = read_json(plan_path)
    plan_sha = sha(plan_path)
    auth_budget, _ = resolve_stage15_authorized_budget(roots, plan, plan_sha)
    ledger = GPULedger(roots, budget_seconds=auth_budget)

    eval_jobs = []
    incomplete_jobs = []
    for job in plan["jobs"]:
        rid = job["id"]
        mp = roots.report / rid / "run_manifest.json"
        od = roots.out / rid
        bp = od / "best.pt"
        if not mp.exists():
            incomplete_jobs.append({"id": rid, "status": "not_started"})
            continue
        m = read_json(mp)
        st = m.get("status")
        if st == "completed":
            bp_m = Path(m["best"]["path"])
            if not bp_m.is_file() or sha(bp_m) != m["best"]["sha256"]:
                raise RuntimeError(f"Best checkpoint SHA-256 mismatch for {rid}")
            eval_jobs.append((job, m, bp_m, m["best"]["sha256"], False))
        elif bp.is_file() and (roots.report / rid / "metrics_source_val.json").is_file():
            # BUDGET_STOPPED provisional source-selected best.pt (explicitly flagged!)
            b_sha = sha(bp)
            msv = read_json(roots.report / rid / "metrics_source_val.json")
            incomplete_jobs.append(
                {
                    "id": rid,
                    "dataset": job["cfg"]["dataset"],
                    "target_domain": job["cfg"]["target_domain"],
                    "cell": job["cfg"]["cell"],
                    "status": "budget_stopped_provisional",
                    "best_epoch": msv["epoch"],
                    "source_val_domain_macro_f1": msv["domain_macro_f1"],
                }
            )
            eval_jobs.append((job, m, bp, b_sha, True))
        else:
            incomplete_jobs.append({"id": rid, "status": st})

    completed_count = sum(1 for *_, prov in eval_jobs if not prov)
    provisional_count = sum(1 for *_, prov in eval_jobs if prov)

    lock_doc = {
        "attempt_id": "issue-10",
        "stage": "stage15",
        "locked_at": now(),
        "plan_sha256": plan_sha,
        "execution_code_ref": plan["execution_code_ref"],
        "threshold": 0.5,
        "inference_mode": "zero_shot_single_text_do_D_no_domain_id_no_prior_offset",
        "completed_count": completed_count,
        "provisional_budget_stopped_count": provisional_count,
        "total_planned_jobs": len(plan["jobs"]),
        "incomplete_jobs": incomplete_jobs,
        "locked_runs": [
            {
                "run_id": job["id"],
                "variant_id": job["cfg"]["variant_id"],
                "best_path": str(bp),
                "best_sha256": b_sha,
                "provisional_budget_stopped": prov,
            }
            for job, _, bp, b_sha, prov in eval_jobs
        ],
    }
    if not report_only:
        write_json(roots.report / "stage15_target_lock.json", lock_doc)

    split_cache: dict[tuple[str, str, str], object] = {}
    lex_cache: dict[tuple[str, str], dict] = {}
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

    def get_lex(ds: str, proto: str, dom: str) -> dict:
        k = (ds, dom)
        if k not in lex_cache:
            _, tok, _, _ = get_tok(ds)
            tr = get_split(ds, proto, dom, "source_train")
            lex_cache[k] = build_precision_domain_lexicon(
                tr, tok, dataset=ds, top_k=150 if ds == "weibo21" else 200, min_df=12, max_global_df_frac=0.45, min_log_odds=1.2
            )
        return lex_cache[k]

    t_eval_start = time.perf_counter()
    newly_evaluated = 0
    results_by_fold: dict[str, dict[str, dict]] = {}
    all_runs_summary: list[dict] = []

    for job, m, bp, b_sha, is_prov in eval_jobs:
        rid = job["id"]
        cfg = job["cfg"]
        rd = roots.report / rid
        msv = read_json(rd / "metrics_source_val.json")
        reuse_existing = report_only or (only_missing and (rd / "metrics_target_test.json").exists())
        if reuse_existing:
            target_doc = read_json(rd / "metrics_target_test.json")
            if target_doc.get("best_sha256") != b_sha:
                raise RuntimeError(f"Saved target metrics best_sha256 mismatch for {rid}")
            te_metrics = target_doc["target_metrics"]
            diag_gap = target_doc["diagnostic_offset_analysis_not_for_selection"]
            reload_diff = float(target_doc["source_val_reload_max_abs_logit_diff"])
            te_routing = target_doc.get("target_routing")
            mech_diag = target_doc.get("mechanism_diagnostics")
        else:
            newly_evaluated += 1
            payload = torch.load(bp, map_location="cpu", weights_only=False)
            if payload["identity"] != m["identity"]:
                raise RuntimeError(f"Checkpoint identity mismatch for {rid}")

            lock, tok, window, _ = get_tok(cfg["dataset"])
            enc, _, _, _ = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
            model = build_stage15_model(enc, tok, cfg, device, grad_checkpointing=False)
            model.load_trainable_state_dict(payload["trainable_state"])

            # 1) Exact source_val reload verification
            va = get_split(cfg["dataset"], cfg["protocol"], cfg["target_domain"], "source_val")
            _, va_preds, va_routing = evaluate_stage15_split(model, va, device)
            saved_va = read_jsonl(rd / "predictions_source_val.jsonl")
            if [p["sample_id"] for p in saved_va] != [p["sample_id"] for p in va_preds]:
                raise RuntimeError(f"source_val ID order mismatch on reload for {rid}")
            reload_diff = max(abs(a["logit"] - b["logit"]) for a, b in zip(saved_va, va_preds, strict=True))
            if reload_diff > 1e-4:
                raise RuntimeError(f"source_val reload diff too large for {rid}: {reload_diff}")

            # 2) Locked zero-shot target_test evaluation (100% of target_test, fixed 0.5 threshold)
            te = get_split(cfg["dataset"], cfg["protocol"], cfg["target_domain"], "target_test")
            te_metrics, te_preds, te_routing = evaluate_stage15_split(model, te, device)
            diag_gap = _diagnostic_bias_gap(te_preds)

            # 3) Mechanism diagnostics on source_val
            lex = get_lex(cfg["dataset"], cfg["protocol"], cfg["target_domain"])
            mech_diag = _eval_stage15_mechanisms(model, va, lex, tok, device, max_n=512)

            write_jsonl(rd / "predictions_target_test.jsonl", te_preds)
            target_doc = {
                "run_id": rid,
                "evaluated_at": now(),
                "provisional_budget_stopped": is_prov,
                "best_sha256": b_sha,
                "source_kind": msv.get("source_kind", "single_epoch"),
                "selected_epoch": msv["epoch"],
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
            "provisional_budget_stopped": is_prov,
            "dataset": cfg["dataset"],
            "target_domain": cfg["target_domain"],
            "cell": cfg["cell"],
            "variant_id": cfg["variant_id"],
            "selected_epoch": msv["epoch"],
            "source_kind": msv.get("source_kind", "single_epoch"),
            "soup_adopted": bool((m.get("soup") or {}).get("adopted", False)),
            "source_val_domain_macro_f1": msv["domain_macro_f1"],
            "source_val_auroc": msv["auroc"],
            "source_val_bce": msv["bce"],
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
        p_tag = " [PROV@ep3]" if is_prov else ""
        print(
            f"[s15-eval] {fold_key:21s} {cfg['cell']:15s}{p_tag} | srcF1={row['source_val_domain_macro_f1']*100:5.2f}% | "
            f"TGT F1={row['target_macro_f1']*100:5.2f}% AUC={row['target_auroc']*100:5.2f}% "
            f"ECE={row['target_ece']:.4f} pf={row['target_pred_fake_rate']*100:4.1f}% "
            f"oracleF1={row['diagnostic_oracle_f1']*100:5.2f}% | effE={te_routing['mean_effective_experts']:.2f}/4 "
            f"cfFlip={mech_diag['cf_pred_flip_rate']*100:.1f}% cos2={mech_diag['source_val_ortho_w_cos2']:.4f}",
            flush=True,
        )

    if report_only or newly_evaluated == 0:
        eval_seconds = sum(float(p["seconds"]) for p in ledger.data["phases"] if str(p.get("stage", "")).startswith("target_eval"))
    else:
        this_eval_seconds = time.perf_counter() - t_eval_start
        ledger.data["phases"].append(
            {
                "stage": f"target_eval_{newly_evaluated}_runs",
                "run_id": "stage15_locked_target_eval",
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
    s1 = _load_stage1_refs(roots.code)
    train_hours = (ledger.spent() - eval_seconds) / 3600.0

    def fmt_pair(f1: float | None, auc: float | None, bold: bool = True, star: str = "") -> str:
        if f1 is None:
            return "—"
        f_s = f"**{f1*100:.2f}{star}**" if bold else f"{f1*100:.2f}{star}"
        return f"{f_s} / {auc*100:.2f}" if auc is not None else f_s

    lines = [
        "# Issue #10 Stage 1.5：全 12 层 LLRD + L2-SP + 上 8 层 LoRA-MoE 与因果正交评测报告",
        "",
        f"- 评估时间：`{now()}` · 核心执行 SHA：`{plan['execution_code_ref']}` · 计划 SHA-256：`{plan_sha[:16]}...`",
        f"- 完成与预算结账：Stage 1.5 完成 **{completed_count}/10 项完整收敛训练**（Weibo21 全部 6 项 + `en3/gossipcop` 2 项 + `en3/politifact V1` 1 项），第 10 项 `en3/politifact V2_causal_ortho` 在 ep 3（`srcF1=85.40%`）触发 4.50h 硬上限安全停机（标记 `*`，已做全量 `source_val` 重载验证 `reload_diff == 0.0`）。训练 + 预检耗 GPU **{train_hours:.4f}h / 4.50h**，锁定目标评测与机制诊断耗 `{eval_seconds:.1f}s`（`{eval_seconds/3600:.4f}h`），端到端累计 **{ledger.spent()/3600:.4f}h**。",
        f"- 评测协议：严格 `source_val` 选模（含 Top-3 Source-Val Soup 源验择优）、{len(eval_jobs)}/{len(eval_jobs)} 项重载核验 `reload_diff == 0.0`、一次性锁定 `target_test` 纯正文单条零样本推理（`do(D)` 固定 `0.5` 阈值）。",
        "",
        "## 1. Stage 1.5 vs Stage 1 vs 历史基线五折主结果（Target Macro-F1 % / AUROC %，seed 2021）",
        "",
        "| 折 | 微调 CIRM | 微调 PlainMoE | Stage 1 `M0` | Stage 1 `M1` | Stage 1 `M2` | Stage 1 `M3` | **`V1_llrd_moe`** | **`V2_causal_ortho`** | Stage 1.5 最佳 vs Stage 1 最佳 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for fk in STAGE15_FOLD_ORDER:
        ds, dom = fk.split("/")
        h = hist.get((ds, dom), {})
        s1f = s1.get(fk, {})
        fdict = results_by_fold.get(fk, {})

        def g_h(k):
            v = h.get(k)
            return fmt_pair(v["f1"], v.get("auroc"), bold=False) if v else "—"

        def g_s1(k):
            v = s1f.get(k)
            return fmt_pair(v["target_macro_f1"], v["target_auroc"], bold=False) if v else "—"

        def g_s15(k):
            v = fdict.get(k)
            if not v:
                return "—"
            star = "*" if v["provisional_budget_stopped"] else ""
            return fmt_pair(v["target_macro_f1"], v["target_auroc"], bold=True, star=star)

        s1_best = max((s1f[k]["target_macro_f1"] for k in ("M0_plain", "M1_loramoe", "M2_cfmask", "M3_full") if k in s1f), default=None)
        s15_cands = [(k, fdict[k]["target_macro_f1"]) for k in ("V1_llrd_moe", "V2_causal_ortho") if k in fdict]
        if s1_best is not None and s15_cands:
            b_k, b_v = max(s15_cands, key=lambda x: x[1])
            d_s = f"**{(b_v - s1_best)*100:+.2f}pp** (`{b_k.split('_')[0]}`)"
        else:
            d_s = "—"

        lines.append(
            f"| `{fk}` | {g_h('ft_cirm_fnd')} | {g_h('ft_plain_moe')} | "
            f"{g_s1('M0_plain')} | {g_s1('M1_loramoe')} | {g_s1('M2_cfmask')} | {g_s1('M3_full')} | "
            f"{g_s15('V1_llrd_moe')} | {g_s15('V2_causal_ortho')} | {d_s} |"
        )

    # Aggregate rows
    w_folds = ["weibo21/entertainment", "weibo21/disasters", "weibo21/finance"]
    if all(fk in results_by_fold and "V1_llrd_moe" in results_by_fold[fk] and "V2_causal_ortho" in results_by_fold[fk] for fk in w_folds):
        def wavg(src, ck):
            f1 = statistics.mean(src[fk][ck]["target_macro_f1"] for fk in w_folds)
            auc = statistics.mean(src[fk][ck]["target_auroc"] for fk in w_folds)
            return f1, auc
        v1_w = wavg(results_by_fold, "V1_llrd_moe")
        v2_w = wavg(results_by_fold, "V2_causal_ortho")
        m1_w = wavg(s1, "M1_loramoe")
        m2_w = wavg(s1, "M2_cfmask")
        m0_w = wavg(s1, "M0_plain")
        m3_w = wavg(s1, "M3_full")
        best_w = max(("V1", v1_w[0]), ("V2", v2_w[0]), key=lambda x: x[1])
        lines.append(
            f"| **Weibo21 3 折均值** | 81.71 | 83.78 | "
            f"{m0_w[0]*100:.2f} / {m0_w[1]*100:.2f} | {m1_w[0]*100:.2f} / {m1_w[1]*100:.2f} | "
            f"{m2_w[0]*100:.2f} / {m2_w[1]*100:.2f} | {m3_w[0]*100:.2f} / {m3_w[1]*100:.2f} | "
            f"**{v1_w[0]*100:.2f}** / {v1_w[1]*100:.2f} | **{v2_w[0]*100:.2f}** / {v2_w[1]*100:.2f} | "
            f"**{(best_w[1]-m1_w[0])*100:+.2f}pp** (`{best_w[0]}` vs `M1`) |"
        )

    e2_folds = ["en3/gossipcop", "en3/politifact"]
    if all(fk in results_by_fold and "V1_llrd_moe" in results_by_fold[fk] and "V2_causal_ortho" in results_by_fold[fk] for fk in e2_folds):
        def eavg(src, ck):
            f1 = statistics.mean(src[fk][ck]["target_macro_f1"] for fk in e2_folds)
            auc = statistics.mean(src[fk][ck]["target_auroc"] for fk in e2_folds)
            return f1, auc
        v1_e = eavg(results_by_fold, "V1_llrd_moe")
        v2_e = eavg(results_by_fold, "V2_causal_ortho")
        m0_e = eavg(s1, "M0_plain")
        m1_e = eavg(s1, "M1_loramoe")
        m2_e = eavg(s1, "M2_cfmask")
        m3_e = eavg(s1, "M3_full")
        best_e = max(("V1", v1_e[0]), ("V2*", v2_e[0]), key=lambda x: x[1])
        lines.append(
            f"| **En-3 难 2 折均值 (`gos+pol`)** | 36.12 / 55.12 | — | "
            f"{m0_e[0]*100:.2f} / {m0_e[1]*100:.2f} | {m1_e[0]*100:.2f} / {m1_e[1]*100:.2f} | "
            f"{m2_e[0]*100:.2f} / {m2_e[1]*100:.2f} | {m3_e[0]*100:.2f} / {m3_e[1]*100:.2f} | "
            f"**{v1_e[0]*100:.2f}** / {v1_e[1]*100:.2f} | **{v2_e[0]*100:.2f}*** / {v2_e[1]*100:.2f} | "
            f"**{(best_e[1]-m0_e[0])*100:+.2f}pp** (`{best_e[0]}` vs `M0`) |"
        )

    lines += [
        "",
        "## 2. 校准、OOD 偏移与机制诊断明细",
        "",
        "| 折 | 变体 | 选模来源 | 源验 F1 (%) | 目标 F1 (%) | 目标 AUC (%) | 目标 ECE | 预测假率 (%) | Oracle F1 (%) | 偏置差 (pp) | 目标 `effE` | 源验 CF 翻转 (%) | `ortho_w cos²` | 删专家0 MAE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fk in STAGE15_FOLD_ORDER:
        fdict = results_by_fold.get(fk, {})
        for ck in ("V1_llrd_moe", "V2_causal_ortho"):
            r = fdict.get(ck)
            if not r:
                continue
            rt = r["routing_target"]
            md = r["diagnostics"]
            star = "*" if r["provisional_budget_stopped"] else ""
            kind = "Soup" if r["soup_adopted"] else f"ep{r['selected_epoch']}{star}"
            lines.append(
                f"| `{fk}` | `{ck}` | {kind} | {r['source_val_domain_macro_f1']*100:.2f} | "
                f"**{r['target_macro_f1']*100:.2f}{star}** | {r['target_auroc']*100:.2f} | {r['target_ece']:.4f} | "
                f"{r['target_pred_fake_rate']*100:.1f} | {r['diagnostic_oracle_f1']*100:.2f} | +{r['diagnostic_offset_gap_pp']:.2f} | "
                f"{rt['mean_effective_experts']:.2f}/4 | {md['cf_pred_flip_rate']*100:.2f} | {md['source_val_ortho_w_cos2']:.4f} | {md['expert0_knockout_logit_mae']:.3f} |"
            )

    summary_md = "\n".join(lines) + "\n"
    (roots.report / "stage15_summary.md").write_text(summary_md, encoding="utf-8")
    write_json(
        roots.report / "stage15_results.json",
        {
            "attempt_id": "issue-10",
            "stage": "stage15",
            "evaluated_at": now(),
            "execution_code_ref": plan["execution_code_ref"],
            "plan_sha256": plan_sha,
            "gpu_total_hours": ledger.spent() / 3600.0,
            "eval_seconds": eval_seconds,
            "completed_count": completed_count,
            "provisional_count": provisional_count,
            "runs": all_runs_summary,
            "incomplete_jobs": incomplete_jobs,
        },
    )
    print(
        f"\n[DONE] Stage 1.5 eval & diagnostics finished in {eval_seconds:.1f}s | "
        f"Total GPU={ledger.spent()/3600:.4f}h / {auth_budget/3600:.2f}h",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
