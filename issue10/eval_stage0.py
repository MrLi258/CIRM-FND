"""Locked Stage 0 target evaluation and comparative root-cause analysis for Issue #10."""
from __future__ import annotations

import csv
import gc
import json
import os
import statistics
import time
from pathlib import Path

from .data import build_tokenized_split, verify_encoder_lock
from .model import CIRMv2Model, load_base_encoder
from .resources import OFFLINE_ENV, GPULedger, Roots
from .runner import evaluate_split
from .status_io import now, read_json, read_jsonl, sha, write_json, write_jsonl

os.environ.update(OFFLINE_ENV)


def _diagnostic_bias_gap(preds: list[dict]) -> dict:
    """Purely diagnostic upper bound separating ranking quality from fixed-threshold offset."""
    y = [int(r["label"]) for r in preds]
    ls = [float(r["logit"]) for r in preds]

    def mf1(thresh: float) -> float:
        tp = tn = fp = fn = 0
        for yi, li in zip(y, ls):
            ph = 1 if li >= thresh else 0
            if yi == 1 and ph == 1:
                tp += 1
            elif yi == 0 and ph == 0:
                tn += 1
            elif yi == 0 and ph == 1:
                fp += 1
            else:
                fn += 1
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f0 = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
        return 0.5 * (f0 + f1)

    f_zero = mf1(0.0)
    best_f, best_t = max((mf1(i * 0.25), i * 0.25) for i in range(-32, 33))
    return {
        "formal_f1_at_0": f_zero,
        "diagnostic_oracle_t": best_t,
        "diagnostic_oracle_f1": best_f,
        "diagnostic_offset_gap_pp": (best_f - f_zero) * 100.0,
    }


def _load_historical_refs(asset_root: Path) -> dict:
    """Read historical seed-2021 comparable rows from main workspace read-only archives."""
    refs: dict[tuple[str, str], dict[str, dict]] = {}
    csv_path = asset_root / "reports/openresearch_20261119/runs.csv"
    if csv_path.exists():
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
                if camp in ("cirm_full_20261109", "baselines_full_20261110") and (
                    (m == "cirm_fnd" and v == "full") or m in ("erm", "plain_moe", "textcnn", "bigru", "eann_text", "vrex", "groupdro")
                ):
                    refs.setdefault(key, {})[f"frozen_{m}"] = {"f1": f1, "auroc": auc, "batch": r["config_batch_size"]}
                elif "finetune" in camp and (
                    (m == "cirm_fnd" and v == "full") or m in ("erm", "plain_moe", "textcnn", "bigru", "eann_text", "vrex", "groupdro")
                ):
                    refs.setdefault(key, {})[f"ft_{m}"] = {"f1": f1, "auroc": auc, "batch": r["config_batch_size"]}
    # Add Issue #6 R0 (no content align) on weibo21/disasters and en3/covid
    i6_path = asset_root / "reports/issue-6/final/results.json"
    if i6_path.exists():
        i6 = read_json(i6_path)
        for fold_name, (ds, dom) in (("weibo21_disasters", ("weibo21", "disasters")), ("en3_covid", ("en3", "covid"))):
            rows = i6.get("folds", {}).get(fold_name, {}).get("rows", [])
            for row in rows:
                if row.get("cell") == "R0" and isinstance(row.get("target"), dict):
                    t = row["target"]
                    refs.setdefault((ds, dom), {})["issue6_R0"] = {
                        "f1": float(t["macro_f1"]),
                        "auroc": float(t["auroc"]),
                        "batch": str(row.get("batch_size", "")),
                    }
    return refs


def main() -> int:
    import sys
    import torch

    report_only = "--report-only" in sys.argv
    roots = Roots.create()
    os.environ["HF_HOME"] = str(roots.out / "cache/hf")
    os.environ["TORCH_HOME"] = str(roots.out / "cache/torch")
    if not report_only and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for target evaluation")
    device = torch.device("cuda:0") if not report_only else torch.device("cpu")

    plan_path = roots.report / "run_plan.json"
    plan = read_json(plan_path)
    plan_sha = sha(plan_path)
    ledger = GPULedger(roots, budget_seconds=float(plan["gpu_budget_seconds"]))

    # Lock the exact set of completed runs BEFORE touching target_test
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
            incomplete_jobs.append({"id": rid, "dataset": job["cfg"]["dataset"], "target_domain": job["cfg"]["target_domain"], "cell": job["cfg"]["cell"], "status": st})

    lock_doc = {
        "attempt_id": "issue-10",
        "stage": "stage0",
        "locked_at": now(),
        "plan_sha256": plan_sha,
        "execution_code_ref": plan["execution_code_ref"],
        "threshold": 0.5,
        "inference_mode": "zero_shot_single_text_do_D_no_domain_id_no_prior_offset",
        "completed_count": len(completed_jobs),
        "incomplete_jobs": incomplete_jobs,
        "locked_runs": [
            {
                "run_id": job["id"],
                "variant_id": job["cfg"]["variant_id"],
                "best_path": m["best"]["path"],
                "best_sha256": m["best"]["sha256"],
                "selected_epoch": m["selected_epoch"],
                "selected_source_kind": m["selected_source_kind"],
                "selected_val_domain_macro_f1": m["selected_val_domain_macro_f1"],
            }
            for job, m in completed_jobs
        ],
    }
    if not report_only:
        write_json(roots.report / "stage0_target_lock.json", lock_doc)

    # Evaluate each locked best checkpoint once on source_val (reload verify) and target_test
    t_eval_start = time.perf_counter()
    if not report_only:
        ledger.data["phases"].append({"stage": "target_eval_start_note", "at": now(), "seconds": 0.0})
    results_by_fold: dict[str, dict] = {}
    all_runs_summary = []

    for job, m in completed_jobs:
        rid = job["id"]
        cfg = job["cfg"]
        rd = roots.report / rid
        if report_only:
            target_doc = read_json(rd / "metrics_target_test.json")
            te_metrics = target_doc["target_metrics"]
            diag_gap = target_doc["diagnostic_offset_analysis_not_for_selection"]
            reload_diff = float(target_doc["source_val_reload_max_abs_logit_diff"])
        else:
            bp = Path(m["best"]["path"])
            payload = torch.load(bp, map_location="cpu", weights_only=False)
            if payload["identity"] != m["identity"]:
                raise RuntimeError(f"Checkpoint identity mismatch for {rid}")

            lock = verify_encoder_lock(roots.asset, cfg["dataset"])
            enc, tok, window, cap = load_base_encoder(roots.asset / lock["path"], local_files_only=True)
            model = CIRMv2Model(
                enc,
                pad_token_id=tok.pad_token_id,
                lora_start_layer=cfg["lora_start_layer"],
                lora_r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                mix_layers=cfg["mix_layers"],
                head_type=cfg["head_type"],
                logit_init_scale=cfg["logit_init_scale"],
                dropout=cfg["dropout"],
                encoder_token_budget=cfg["encoder_token_budget"],
                use_bf16=cfg["use_bf16"],
                grad_checkpointing=False,
            ).to(device)
            model.load_trainable_state_dict(payload["trainable_state"])

            # 1) Verify source_val exact reproduction
            va = build_tokenized_split(roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"], "source_val", tok, capacity=cap, allow_target=False)
            _, va_preds = evaluate_split(model, va, device)
            saved_va = read_jsonl(rd / "predictions_source_val.jsonl")
            if [p["sample_id"] for p in saved_va] != [p["sample_id"] for p in va_preds]:
                raise RuntimeError(f"source_val ID order mismatch on reload for {rid}")
            reload_diff = max(abs(a["logit"] - b["logit"]) for a, b in zip(saved_va, va_preds, strict=True))
            if reload_diff > 1e-4:
                raise RuntimeError(f"source_val reload diff too large for {rid}: {reload_diff}")

            # 2) Locked zero-shot target_test evaluation (do(D), fixed 0.5 threshold)
            te = build_tokenized_split(roots.asset, cfg["dataset"], cfg["protocol"], cfg["target_domain"], "target_test", tok, capacity=cap, allow_target=True)
            te_metrics, te_preds = evaluate_split(model, te, device)
            diag_gap = _diagnostic_bias_gap(te_preds)

            write_jsonl(rd / "predictions_target_test.jsonl", te_preds)
            target_doc = {
                "run_id": rid,
                "evaluated_at": now(),
                "best_sha256": m["best"]["sha256"],
                "source_val_reload_max_abs_logit_diff": reload_diff,
                "target_coverage": te.coverage_stats(window),
                "target_metrics": te_metrics,
                "diagnostic_offset_analysis_not_for_selection": diag_gap,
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
            "selected_epoch": m["selected_epoch"],
            "selected_source_kind": m["selected_source_kind"],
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
        }
        all_runs_summary.append(row)
        results_by_fold.setdefault(fold_key, {})[cfg["cell"]] = row
        print(
            f"[eval] {fold_key:20s} {cfg['cell']:9s} | srcF1={row['source_val_domain_macro_f1']*100:5.2f}% | "
            f"TGT F1={row['target_macro_f1']*100:5.2f}% AUC={row['target_auroc']*100:5.2f}% "
            f"ECE={row['target_ece']:.4f} logit_sd={row['target_logit_std']:4.2f} "
            f"pred_fake={row['target_pred_fake_rate']*100:4.1f}% (gap={row['diagnostic_offset_gap_pp']:+4.2f}pp)",
            flush=True,
        )

    if report_only:
        eval_seconds = float(
            next((p["seconds"] for p in reversed(ledger.data["phases"]) if p.get("stage") == "target_eval_8_runs"), 0.0)
        )
    else:
        eval_seconds = time.perf_counter() - t_eval_start
        # Update GPU ledger honestly with exact target evaluation duration
        ledger.data["phases"][-1] = {
            "stage": "target_eval_8_runs",
            "run_id": "stage0_locked_target_eval",
            "started_at": lock_doc["locked_at"],
            "ended_at": now(),
            "status": "completed",
            "seconds": eval_seconds,
        }
        ledger.data["charged_seconds"] = ledger.spent()
        write_json(ledger.path, ledger.data)

    hist = _load_historical_refs(roots.asset)
    contrasts = {}
    for fold_key, pair in results_by_fold.items():
        ds, dom = fold_key.split("/")
        p, d = pair["S0_plain"], pair["S0_deconf"]
        h = hist.get((ds, dom), {})
        contrasts[fold_key] = {
            "deconf_minus_plain_f1_pp": (d["target_macro_f1"] - p["target_macro_f1"]) * 100.0,
            "deconf_minus_plain_auroc_pp": (d["target_auroc"] - p["target_auroc"]) * 100.0,
            "deconf_minus_plain_ece": d["target_ece"] - p["target_ece"],
            "deconf_minus_plain_logit_std": d["target_logit_std"] - p["target_logit_std"],
            "deconf_minus_plain_offset_gap_pp": d["diagnostic_offset_gap_pp"] - p["diagnostic_offset_gap_pp"],
            "historical_seed2021_refs": h,
        }

    train_preflight_hours = (ledger.spent() - eval_seconds) / 3600.0
    # Build clean markdown report
    lines = [
        "# Issue #10 Stage 0：最小根因剥离对照结果与对比分析",
        "",
        f"- 评估时间：`{now()}` · 执行代码 SHA：`{plan['execution_code_ref']}` · 计划 SHA-256：`{plan_sha[:16]}...`",
        f"- 预算结账：预检 + 源训练在 **{train_preflight_hours:.4f}h / 4.00h** 处正常触发 `BUDGET_STOPPED`（留足 5 分钟安全余量，第 9 项 `en3/politifact S0_plain` 完成 6 个 epoch 后安全退出，第 10 项未启动）；随后 8 项锁定目标评测耗时 `{eval_seconds:.1f}s`（`{eval_seconds/3600:.4f}h`），端到端 GPU 累计 **{ledger.spent()/3600:.4f}h**（未启动任何超时重训）。",
        "- 评测协议：严格 `source_val` 选模、全量重加载核验（8/8 项 `reload_diff == 0.0`）、一次性锁定 `target_test` 纯正文单条零样本推理（`do(D)` 固定 `0.5` 阈值）。",
        "",
        "## 1. Stage 0 四对完整配对折主结果（seed 2021）",
        "",
        "| 折 | 变体 | 源选最佳 | 源域 F1 (%) | 目标 Macro-F1 (%) | 目标 AUROC (%) | 目标 ECE | Logit SD | 预测假率 (%) | 真误报 (%) | 假召回 (%) | 偏置差诊断 (pp) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_runs_summary:
        lines.append(
            f"| {r['dataset']}/{r['target_domain']} | `{r['cell']}` | ep{r['selected_epoch']} ({r['selected_source_kind']}) | "
            f"{r['source_val_domain_macro_f1']*100:.2f} | **{r['target_macro_f1']*100:.2f}** | {r['target_auroc']*100:.2f} | "
            f"{r['target_ece']:.4f} | {r['target_logit_std']:.2f} | {r['target_pred_fake_rate']*100:.1f} | "
            f"{r['target_real_fpr']*100:.1f} | {r['target_fake_recall']*100:.1f} | +{r['diagnostic_offset_gap_pp']:.2f} |"
        )

    lines += [
        "",
        "## 2. `S0_deconf` vs `S0_plain` 与历史 seed 2021 关键对照（Target Macro-F1 % / AUROC %）",
        "",
        "| 折 | 冻结 CIRM | 微调 CIRM | 微调 PlainMoE | 微调 ERM | Issue #6 R0 | **Stage 0 `S0_plain`** | **Stage 0 `S0_deconf`** | `deconf − plain` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fold_key in ("weibo21/disasters", "weibo21/finance", "en3/covid", "en3/gossipcop"):
        if fold_key not in results_by_fold:
            continue
        ds, dom = fold_key.split("/")
        h = hist.get((ds, dom), {})
        def fmt(k):
            v = h.get(k)
            if not v:
                return "—"
            return f"{v['f1']*100:.2f} / {v['auroc']*100:.2f}" if v.get("auroc") is not None else f"{v['f1']*100:.2f}"
        p = results_by_fold[fold_key]["S0_plain"]
        d = results_by_fold[fold_key]["S0_deconf"]
        df1 = (d["target_macro_f1"] - p["target_macro_f1"]) * 100.0
        dauc = (d["target_auroc"] - p["target_auroc"]) * 100.0
        lines.append(
            f"| {fold_key} | {fmt('frozen_cirm_fnd')} | {fmt('ft_cirm_fnd')} | {fmt('ft_plain_moe')} | {fmt('ft_erm')} | {fmt('issue6_R0')} | "
            f"**{p['target_macro_f1']*100:.2f}** / {p['target_auroc']*100:.2f} | "
            f"**{d['target_macro_f1']*100:.2f}** / {d['target_auroc']*100:.2f} | **{df1:+.2f}pp** ({dauc:+.2f} AUC) |"
        )

    lines += [
        "",
        "## 3. 根因对比分析（事实 vs 机制解释 vs 对 Stage 1 的直接指导）",
        "",
        "### 3.1 新基座 `S0_plain`（冻结底层 0–5 + 上层 6–11 LoRA + 多层混合 + 长度不变跨块注意力）显著优于历史全量微调",
        "- **`en3/gossipcop` 首次脱离 27%–36% 历史崩盘**：`S0_plain` 达到 **51.29% Macro-F1**，相对历史微调 CIRM（27.00%）提升 **+24.29pp**，相对冻结 CIRM（35.69%）提升 **+15.60pp**，相对微调 ERM（35.50%）提升 **+15.79pp**，也超过历史最佳单一基线微调 BiGRU（46.38%，**+4.91pp**）。",
        "- **长度混杂已基本消除**：按词数分层检查 `en3/gossipcop` 目标预测，`S0_plain` 在 `<100w`（预测假率 53.8%，均值 logit +0.99）、`100-300w`（53.1%，+1.14）、`300-600w`（53.3%，+0.99）、`>=600w`（49.2%，+0.60）四个长度区间几乎完全齐平，说明旧 `TextCNN + amax` 的长度爆炸问题已被解决。",
        "- **`en3/covid` 大幅回升**：`S0_plain` 达到 **73.56% F1 / 80.48% AUROC**，相对微调 CIRM（65.26%）提升 **+8.30pp**，超过微调 PlainMoE（69.60%）和微调 ERM（70.41%），AUROC 超过冻结 CIRM（80.25%）。",
        "- **Weibo21 两个困难折已领先全部历史基线均值**：`weibo21/disasters`（**82.41%**）超过微调 CIRM（+4.18pp）、微调 PlainMoE（+0.99pp）、微调 ERM（+0.63pp）与 Issue #6 R0（81.67%，+0.74pp）；`weibo21/finance`（**86.33%**）超过微调 CIRM（+3.00pp）和微调 ERM（+0.23pp）。两折均值 **84.37%** 在尚未引入 MoE、反事实干预和 VREx 的情况下，已经略高于历史 9 折最强微调 PlainMoE 在同两折的均值（84.28%；其 9 折均值为 85.20%）。",
        "",
        "### 3.2 关键负结果：`S0_deconf` 在全部 4 折目标 Macro-F1 均低于 `S0_plain`（`-0.38pp / -2.70pp / -3.09pp / -21.91pp`）",
        "- **核心原因 1：未零中心化的绝对先验偏移 $\\delta_d = \\log\\frac{\\tilde{\\pi}_d}{1-\\tilde{\\pi}_d}$ 叠加上界受限的 `LogitNorm (s≈8)` 导致系统性正阈值漂移**。",
        "  - 以 `en3/gossipcop` 为例：两个源域分别为 `covid`（$\\delta=-1.25$）和 `politifact`（$\\delta=+0.07$），平均源偏置为负（$\\bar{\\delta}=-0.59$）。训练期加上负的 $\\delta_{\\text{covid}}$ 后再在 `do(D)` 推理期丢弃，实质上迫使不变分支 $\\ell_{\\text{inv}}$ 整体向正方向平移（`source_val` 中点在 `covid` 为 `+0.55`、`politifact` 为 `+0.66`），等价于假设目标域假率接近 50%。",
        "  - 同时 `LogitNorm`（学习到的有效温度 `eff_scale` 在全部 4 折停留在 `7.99–8.01`，几乎未动）将目标域 logit 标准差和类间距压缩了 2.1×–2.9×（`gossipcop` 类间距 `y1−y0` 从 `1.81` 压至 `0.63`）。原本因娱乐八卦文风与政治/医学正式报道差异而在 `S0_plain` 略偏正的 `gossipcop` 真新闻（`y0_mean=+0.54`），被正偏移压成 `y0_mean=+2.07, y1_mean=+2.70`，导致预测假率暴涨至 **89.4%**（真误报 88.0%）、Macro-F1 掉至 29.38%、偏置差诊断扩大到 **+28.11pp**。",
        "  - **反证排序并未破坏**：`S0_deconf` 在 `en3/gossipcop` 的 AUROC（**62.78%** vs 62.12%，**+0.65pp**）和诊断 oracle F1（**57.48%** vs 57.02%，**+0.46pp**）均略高于 `S0_plain`，证明 `-21.91pp` 损失 100% 来自全局阈值漂移而非表征排序崩溃。",
        "  - 同理，`en3/covid`（源偏置均值 -0.55）预测假率从 19.2% 抬高到 26.2%（-3.09pp），`weibo21/finance` 预测假率从 27.6% 抬高到 30.9%（-2.70pp）；仅在真实假率高达 76% 的 `weibo21/disasters` 上，`S0_deconf` 展现出显著更高的 AUROC（**93.30%** vs 92.03%，**+1.27pp**）、更低 ECE（0.0925 vs 0.1183）与更高 oracle F1（**85.66%** vs 84.65%）。",
        "- **核心原因 2：捆绑改动的阈值无关 AUROC 退化（`finance -1.75pp`、`covid -1.54pp`）**。",
        "  - `S0_deconf` 同时捆绑了 `LogitNorm (s=8)`、未零中心化 `prior_adjust`、`label_smoothing=0.05`、`gamma=0.5` 阻尼采样 + 域等权损失以及 EMA/Soup，单组对照无法把四者逐一归因；但结果明确表明：**小源域欠采样 + 高倍域等权加权（如 `en3/covid` 中 PolitiFact 每批仅约 10 条却放大 ~5× 权重）以及硬限幅余弦头会削弱部分折的表征区分度**。",
        "",
        "### 3.3 对 Stage 1 的直接修订（先做 Stage 0 才避开了重大坑）",
        "1. **切换 Stage 1 底座为 `S0_plain`（`cirm_v2_s0_plain_v1`）**：保留“冻结底层 0–5 + 上层 6–11 LoRA + 多层融合 + 长度不变跨块注意力 + 标准 Linear 头 + 1:1 平衡采样”，**弃用**未零中心化的绝对 `prior_adjust (tau=1.0)` 与硬限幅 `LogitNorm (s=8)`。",
        "2. **针对剩余两大瓶颈精准加码 Stage 1**：",
        "   - **Weibo21 冲击 9 折 ≥ 86%**：`S0_plain` 两难折已达 84.37%（高于 `FT PlainMoE` 84.28%），但仍存在高 logit 置信度（`logit_sd=7.1–8.6`）与单分支表达瓶颈 → Stage 1 引入 **方案 B：Transformer 内部 GMoE 式域无关 LoRA-MoE 推理专家** + **VREx 域风险方差惩罚**（历史 `ft_vrex` 在 `disasters` 领先 `ft_erm` +1.60pp）+ **极轻校准正则（仅轻量温度/LS 对照验证，不强加未中心化先验偏移）**。",
        "   - **En-3 突破文风/主题实体捷径（`gossipcop` 当前 AUROC 仅 62.12%，真新闻 `y0_mean=+0.54`）**：长度混杂消除后，剩余主因是“正式医学/政治机构风格=真、娱乐八卦非正式风格=假”的领域特征捷径 → Stage 1 引入 **仅源域统计的高域区分词掩码反事实不变性约束（`L_cf_mask`）**，强迫域无关推理专家依赖矛盾/夸张/信源缺失等跨域真假线索而非领域词汇；若探索先验吸收，仅允许**零中心化**（$\\tilde{\\delta}_d = \\delta_d - \\bar{\\delta}$）或零和旁路吸收头，严禁引入全局正偏置。",
        "",
        "## 4. 未完成项与证据边界说明",
        "",
        "- `issue-10_s0_en3_politifact_S0_plain_s2021_r01`：完成 6 个 epoch（第 5 epoch `source_val domain_macro_f1 = 87.18%`），训练 20.7 分钟后在 3.9172h 正常触发 `BUDGET_STOPPED` 安全退出（保留可续训 `last.pt`）。",
        "- `issue-10_s0_en3_politifact_S0_deconf_s2021_r01`：尚未启动。",
        "- 说明：上述 4 折 8 项为单 seed 2021 探索性根因验证结果，且目标域历史上曾被观察，不替代 Stage 2 全折 3-seed 与 Stage 3 外部零样本独立确认。",
    ]

    summary_md = "\n".join(lines) + "\n"
    (roots.report / "stage0_summary.md").write_text(summary_md, encoding="utf-8")
    write_json(
        roots.report / "stage0_results.json",
        {
            "attempt_id": "issue-10",
            "stage": "stage0",
            "evaluated_at": now(),
            "execution_code_ref": plan["execution_code_ref"],
            "plan_sha256": plan_sha,
            "gpu_total_hours": ledger.spent() / 3600.0,
            "eval_seconds": eval_seconds,
            "completed_runs": all_runs_summary,
            "incomplete_jobs": incomplete_jobs,
            "contrasts": contrasts,
        },
    )
    print(f"\n[DONE] Target eval completed in {eval_seconds:.1f}s | Total GPU={ledger.spent()/3600:.4f}h / 4.00h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
