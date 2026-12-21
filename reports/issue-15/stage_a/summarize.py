"""CPU-only Stage A report. Run from repo root with python -B reports/issue-15/stage_a/summarize.py."""

from pathlib import Path
from collections import Counter
import json
import os
import sys

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
R = Path("reports/issue-15/stage_a")
G = Path("reports/issue-10/stage2b")
C = Path("reports/issue-10/stage2c/confirmation.json")
sys.path.insert(0, str(Path.cwd()))
from issue15.eval_stage_a import FOLDS, CONTRASTS, paired, scores
from issue10.stage2c_calibration import fit_source_temperature, audit_temperature
from issue10.eval_stage0 import _diagnostic_bias_gap
from issue10.status_io import read_json as read, read_jsonl, sha

cells = ["A0", "A1", "A2", "A3", "G1"]
plan = read(R / "run_plan.json")
lock = read(R / "source_lock.json")
once = read(R / "target_once.lock")
attr = read(R / "attribution.json")
post = read(R / "postprocessing_ledger.json")
ledger = read(R / "gpu_ledger.json")
marker = read(R / "TRAINING_COMPLETE")
history = read(C)["runs"]
ids = [j["id"] for j in plan["jobs"]]
assert len(ids) == len(set(ids)) == 36
assert marker["completed"] == ids == once["run_ids"] == list(lock["runs"])
assert marker["plan_sha256"] == lock["plan_sha256"] == sha(R / "run_plan.json")
assert sha(R / "source_lock.json") == once["source_lock_sha256"] == attr["source_lock_sha256"]
assert post["status"] == "completed" and post["seconds"] <= post["cap"] == 3600
assert ledger["active"] is None and ledger["charged_seconds"] == marker["gpu_spent_seconds"] <= 75600
assert all(sha(p) == h for p, h in plan["source_hashes"].items())
assert (attr["draws"], attr["seed"], attr["patterns"]) == (20000, 2021, 512)
assert set(attr["contrasts"]) == {a + "-" + b for a, b in CONTRASTS}
rows = {f: {} for f in FOLDS}
matrix = {f: {} for f in FOLDS}
keys = ["macro_f1", "accuracy", "auroc", "bce", "ece", "real_fpr", "fake_recall", "logit_median"]
for i, fold in enumerate(FOLDS):
    for k, cell in enumerate(cells):
        old = cell == "G1"
        ref = plan["g1"][fold] if old else plan["jobs"][4 * i + k]
        run = ref["id"]
        d = (G if old else R) / run
        m, t = [read(d / name) for name in ("run_manifest.json", "metrics_target_test.json")]
        cfg = m["cfg"]
        assert m["status"] == "completed" and m["run_id"] == t["run_id"] == run
        assert cfg["cell"] == cell and cfg["target_domain"] == fold
        assert (
            cfg["seed"] == cfg["split_seed"] == 2021 and cfg["batch_size"] == 32 and cfg["threshold"] == 0.5
        )
        assert m["reload_max_abs_logit_diff"] == m["base_encoder_max_delta"] == m["emb_delta"] == 0
        entry = history[run] if old else lock["runs"][run]
        assert m["best_sha256"] == t["best_sha256"] == entry["best_sha256"]
        assert sha(d / "run_manifest.json") == (ref if old else entry)["manifest_sha256"]
        if not old:
            assert cfg == ref["cfg"] and len(m["attempts"]) == 1
            assert m["attempts"][0]["retry_id"] == m["attempts"][0]["resumed_from_step"] == 0
            assert m["identity"]["execution_code_ref"] == plan["execution_code_ref"]
            assert t["source_lock_sha256"] == once["source_lock_sha256"]
            assert sha(d / "predictions_source_val.jsonl") == entry["source_predictions_sha256"]
        assert sha(d / "predictions_target_test.jsonl") == t["predictions_sha256"]
        src = read_jsonl(d / "predictions_source_val.jsonl")
        preds = rows[fold][cell] = read_jsonl(d / "predictions_target_test.jsonl")
        assert len(preds) == t["n"] == t["target_split"]["n"]
        assert all(r["prediction"] == int(r["logit"] >= 0) for r in preds)

        def inputs(items):
            return [r["logit"] for r in items], [r["label"] for r in items]

        temp = fit_source_temperature(*inputs(src))
        assert np.isclose(temp, entry["T_src"], rtol=1e-9)
        audit = audit_temperature(*inputs(preds), entry["T_src"])
        saved = entry if old else t["calibration"]
        for mode in ("raw", "calibrated"):
            for key, value in audit[mode].items():
                assert abs(value - saved[mode][key]) < 1e-10
        diag = _diagnostic_bias_gap(preds)
        assert abs(diag["formal_f1_at_0"] - t["macro_f1"]) < 1e-12
        if old:
            assert abs(diag["diagnostic_oracle_f1"] - t["diagnostic_oracle_f1"]) < 1e-12
        params = m["param_counts"]
        active = params["trainable"] - (0 if cell == "A0" else 1966080)
        if not old:
            assert active == params["active_trainable_including_router"]
        else:
            assert params["trainable"] == matrix[fold]["A1"]["trainable"]
        eff = read(d / "mechanisms.json")["routing_target_test"]["mean_effective_experts"] if old else None
        matrix[fold][cell] = dict(
            run_id=run,
            directory=d.as_posix(),
            execution_code_ref=m["identity"]["execution_code_ref"],
            best_sha256=m["best_sha256"],
            predictions_sha256=t["predictions_sha256"],
            n=t["n"],
            **{key: t[key] for key in keys},
            source_val_domain_macro_f1=m["source_val"]["domain_macro_f1"],
            T_src=entry["T_src"],
            calibrated_ece=audit["calibrated"]["ece"],
            best_kind=m["best_kind"],
            best_epoch=m["best_epoch"],
            selected_epochs=entry["epochs"],
            optimizer_steps=m["optimizer_steps"],
            best_step=m["best_step"],
            stop_reason=m["stop_reason"],
            convergence=m["convergence"],
            trainable=params["trainable"],
            active_per_token=active,
            effE=eff,
            effE_status="archived_target" if old else ("no_router" if cell == "A0" else "not_saved"),
            oracle_f1=diag["diagnostic_oracle_f1"],
            oracle_gap_pp=diag["diagnostic_offset_gap_pp"],
        )
agg = {}
for cell in cells:
    group = [matrix[f][cell] for f in FOLDS]
    cm = np.bincount([2 * r["label"] + r["prediction"] for f in FOLDS for r in rows[f][cell]], minlength=4)
    f1, acc = scores(cm)[0]
    a = agg[cell] = {
        key: float(np.mean([g[key] for g in group]))
        for key in keys[:-1] + ["source_val_domain_macro_f1", "calibrated_ece", "oracle_gap_pp"]
    }
    for key in ("macro_f1", "accuracy"):
        assert abs(a[key] - attr["equal_domain"][cell][key]) < 1e-12
    for key in ("active_per_token", "trainable"):
        (a[key],) = {g[key] for g in group}
    a.update(
        n=int(cm.sum()),
        pooled_macro_f1=float(f1),
        pooled_accuracy=float(acc),
        size_weighted_fold_macro_f1=float(
            np.average([g["macro_f1"] for g in group], weights=[g["n"] for g in group])
        ),
        checkpoint_counts=dict(Counter(g["best_kind"] for g in group)),
    )
stats = {}
for a, b in CONTRASTS + [("A2", "A1"), ("A2", "A0"), ("A3", "A0")]:
    key = a + "-" + b
    calc = paired(rows, a, b)
    if key in attr["contrasts"]:
        assert calc == attr["contrasts"][key]
    rec = stats[key] = dict(
        scope="preregistered" if key in attr["contrasts"] else "supplementary",
        **attr["contrasts"].get(key, calc),
    )
    for metric in ("macro_f1", "accuracy"):
        v = rec[metric]
        diff = np.array(list(v["fold_delta_pp"].values()))
        assert abs(v["delta_pp"] - 100 * (agg[a][metric] - agg[b][metric])) < 1e-10
        v["win_tie_loss"] = [int(x.sum()) for x in (diff > 1e-12, abs(diff) <= 1e-12, diff < -1e-12)]

receipt = read(R / "training_receipt.json")
report = dict(
    attempt_id="issue-15",
    stage="stage_a",
    task_revision=1,
    seed=2021,
    batch_size=32,
    protocol="weibo21_lodo_v1",
    scope="exploratory_single_seed",
    threshold=0.5,
    execution_code_ref=plan["execution_code_ref"],
    archive_tag_commit=receipt["archive_tag_commit"],
    training_receipt=receipt,
    source_lock_sha256=once["source_lock_sha256"],
    attribution_sha256=sha(R / "attribution.json"),
    G1_calibration_sha256=sha(C),
    statistics=dict(
        bootstrap_draws=20000,
        seed=2021,
        sign_patterns=512,
        adjusted=False,
        paired_unit="sample within fold",
        primary="equal-domain macro_f1",
        WTL="positive, zero, negative with 1e-12 pp tolerance",
    ),
    oracle="post-hoc only, best logit cut on [-8,8] step .25 minus fixed 0.5 probability F1",
    aggregate=agg,
    folds=matrix,
    contrasts=stats,
)
(R / "stage_a_summary.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
)

lines = [
    "# Issue #15 · Weibo21 九折消融评测（Stage A，修订 1）",
    "",
    "seed 与 split_seed 均为 2021，逻辑批量 32。固定 p(fake) ≥ 0.5。主指标为各目标域等权 Macro-F1，Accuracy 为辅助指标。已观察目标，单种子探索。",
    "",
    "## 九折汇总",
    "",
    "各方法覆盖同一组 "
    + str(agg["G1"]["n"])
    + " 个目标样本。除 BCE、参数量外均为百分数。池化先合并样本混淆矩阵再算分。另列按折样本量加权的折 F1，避免与非线性的池化 F1 混用。其余均值为域等权。",
    "",
]


def table(header, data):
    lines.extend(["| " + header + " |", "|" + "---|" * (1 + header.count("|"))])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in data)
    lines.append("")


def pct(x):
    return f"{100*x:.3f}"


def fmt(d, names):
    return [pct(d[k]) for k in names.split()]


table(
    "方法 | F1 | Acc | 池化 F1 | 池化 Acc | 加权折 F1 | AUROC | BCE | ECE | 校准 ECE | 真误报 | 假召回 | 可训参数 | 活跃参数/token | 源验证域 F1",
    (
        [
            c,
            *fmt(a, "macro_f1 accuracy pooled_macro_f1 pooled_accuracy size_weighted_fold_macro_f1 auroc"),
            f"{a['bce']:.5f}",
            *fmt(a, "ece calibrated_ece real_fpr fake_recall"),
            a["trainable"],
            a["active_per_token"],
            pct(a["source_val_domain_macro_f1"]),
        ]
        for c, a in agg.items()
    ),
)
lines.extend(
    [
        "A0 为单路 r32，A1 为四专家 Top-2 × r16 单视图及配套正则。A2 保留双视图和 ortho_w，关闭掩码。A3 保留掩码，关闭 ortho_w。G1 为 Issue #10 Stage 2B 历史完整配方，校准复用 Stage 2C 的 confirmation.json 并从源预测复算。正温度仅改变概率，ECE 使用 10 个等宽概率区间。",
        "",
        "各格 FFN 活跃系数均为 1,966,080。活跃参数含共享可训项及路由，G1 按同构 A1 的口径扣除两个未选专家的 FFN 系数。稠密计算仍执行所有专家。参数量、路由噪声、正则与优化轨迹有差异，A1−A0 只能解释为专家包对照。",
        "",
        "## 配对差值",
        "",
        "左减右，单位为百分点。折内按标签与两侧预测联合频数多项抽样，20,000 次，seed 2021，折等权百分位 95% 区间。另枚举 512 种折符号翻转。两种 p 均双侧、未校正。胜/平/负按九折差值符号统计。抽样区间只覆盖给定折与模型的样本变动，训练域重叠，折间可交换性有限，不能据此推断跨种子稳定性。",
        "",
    ]
)
for metric in ("macro_f1", "accuracy"):
    lines.extend(["### " + metric, ""])
    rows_out = []
    for key, s in stats.items():
        x = s[metric]
        lo, hi = x["bootstrap_ci95_pp"]
        rows_out.append(
            [
                key,
                "预注册" if s["scope"] == "preregistered" else "补充诊断",
                f"{x['delta_pp']:+.3f}",
                f"[{lo:+.3f}, {hi:+.3f}]",
                f"{x['bootstrap_p_two_sided']:.5f}",
                f"{x['exact_p_two_sided']:.6f}",
                "/".join(map(str, x["win_tie_loss"])),
            ]
        )
    table("对照 | 用途 | 差值 | 样本 95% CI | bootstrap p | 折检验 p | 胜/平/负", rows_out)
    table(
        "差值 pp | " + " | ".join(FOLDS),
        ([key, *[f"{s[metric]['fold_delta_pp'][f]:+.3f}" for f in FOLDS]] for key, s in stats.items()),
    )
lines.extend(
    [
        "## 逐折结果",
        "",
        "F1、Acc、AUROC、源验证域 F1、真误报与假召回均为百分数。epoch 指源验证最佳单轮，平均权重所用全部轮次见 JSON。effE 为目标域平均有效专家数。A0 无路由，A1–A3 的评估器丢弃了路由返回值，锁定的预测无法恢复，记为缺失。G1 取历史 mechanisms.json。",
        "",
        "**Oracle 差仅作事后诊断**。沿用 G1，在每折目标标签上比较 −8 至 8、步长 0.25 的 logit 阈值，报告网格最大 Macro-F1 减固定 0.5 的 Macro-F1（pp）。结果有选择偏差，仅辅助区分边界偏移和排序问题，不参与选模、调参或正式评分。",
        "",
    ]
)
for f in FOLDS:
    lines.extend([f"### {f} · n={matrix[f]['G1']['n']}", ""])
    table(
        "方法 | F1 | Acc | AUROC | 源验证域 F1 | 权重 | epoch | T_src | 真误报 | 假召回 | logit 中位数 | effE | Oracle 差 pp",
        (
            [
                c,
                *fmt(x, "macro_f1 accuracy auroc source_val_domain_macro_f1"),
                x["best_kind"],
                x["best_epoch"],
                f"{x['T_src']:.4f}",
                *fmt(x, "real_fpr fake_recall"),
                f"{x['logit_median']:.4f}",
                f"{x['effE']:.3f}" if x["effE"] else ("无" if c == "A0" else "缺失"),
                f"{x['oracle_gap_pp']:.3f}",
            ]
            for c, x in matrix[f].items()
        ),
    )
lines.extend(
    [
        "## 证据与复算",
        "",
        f"执行提交 {plan['execution_code_ref']}，标签指向含启动回执的 {receipt['archive_tag_commit']}。源码摘要见 run_plan.json。训练含预检 {ledger['charged_seconds']:.3f} 秒，评测 {post['seconds']:.3f} 秒。36 个 best 经重新加载，源验证逐行一致后才写入目标结果。9 个 G1 仅复用。",
        "",
        "仓库根目录运行 `python -B reports/issue-15/stage_a/summarize.py` 可用归档 JSON/JSONL 复算，无需检查点。逐运行目录、哈希、停止原因、收敛标记、轮次与统计明细见 stage_a_summary.json。",
    ]
)
(R / "stage_a_summary.md").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
