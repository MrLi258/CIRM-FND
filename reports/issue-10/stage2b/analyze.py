"""CPU-only Stage 2B analysis. Run from repository root with PYTHONPATH set to it."""
import csv
import itertools
import math
from statistics import fmean
from pathlib import Path

import numpy as np

from issue10.data import compute_metrics
from issue10.stage2b_runner import stage2b_roots, FOLDS, VARIANTS
from issue10.status_io import read_json, read_jsonl, sha, write_json

ROOT = stage2b_roots()
R = ROOT.report
KEYS = ("accuracy", "macro_f1", "auroc", "ece")
B = 20000
SEED = 20211219


def means(rows):
    n = sum(x["n"] for x in rows.values())
    return dict(n=n, folds=len(rows),
                domain_equal={k: fmean(x[k] for x in rows.values()) for k in KEYS},
                sample_weighted={k: sum(x[k]*x["n"] for x in rows.values())/n for k in KEYS})


def paths():
    for stage, cell in [("stage2a", "Final"), ("stage1", "M1_loramoe")]:
        for rd in sorted((R.parent/stage).glob(f"issue-10_*_weibo21_*_{cell}_s2021_r01")):
            fold = rd.name.split("_")[3]
            yield cell, fold, rd, dict(batch=128, campaign=stage, root="code")
    index = ROOT.asset / "reports/openresearch_20261119/runs.csv"
    with index.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["protocol"] != "weibo21_lodo_v1" or row["seed"] != "2021":
                continue
            if row["campaign"] == "finetune_fulltext_v1" and row["model"] in ("erm","plain_moe","dear","eann_text"):
                cell = "ft_" + row["model"]
            elif row["campaign"] == "cirm_full_20261109" and row["model"] == "cirm_fnd" and row["variant"] == "full":
                cell = "frozen_cirm_fnd"
            else:
                continue
            meta = {k: row[k] for k in ("record_id","campaign","profile","precision","split_seed","result_path","config_sha256")}
            yield cell, row["domain"], (ROOT.asset/row["result_path"]).parent, dict(
                meta, batch=int(row["config_batch_size"]), root="asset")


def collect(inputs):
    metrics, pairs = {}, {}
    for cell, fold, rd, meta in inputs:
        if fold in metrics.setdefault(cell, {}):
            raise ValueError("Duplicate fold")
        pred = rd/"predictions_target_test.jsonl"
        saved = rd/"metrics_target_test.json" if meta["root"] == "code" else ROOT.asset/meta["result_path"]
        record = read_json(saved)
        expected = record.get("target_metrics", record)
        rows = sorted(read_jsonl(pred), key=lambda x:x["sample_id"])
        if (len(rows) != expected["n"] or len({p["sample_id"] for p in rows}) != len(rows)
                or any(p["domain"] != fold or p["prediction"] != int(p["logit"] >= 0) for p in rows)):
            raise ValueError(f"Invalid predictions {pred}")
        # np.where evaluates both sigmoid branches. Some historical DEAR logits
        # exceed 1,000 in magnitude, but the selected branch is always stable.
        with np.errstate(over="ignore"):
            actual = compute_metrics([dict(class_id=p["label"], domain=fold) for p in rows], [p["logit"] for p in rows])
        if not all(math.isfinite(actual[k]) for k in KEYS):
            raise ValueError(f"Nonfinite metrics for {pred}")
        for k in KEYS[:3]:
            if not math.isclose(actual[k], expected[k], abs_tol=1e-6):
                raise ValueError((pred, k, actual[k], expected[k]))
        manifest = read_json(rd/"run_manifest.json")
        cfg = manifest.get("cfg", {})
        identity = manifest["identity"]
        if cfg and (cfg["batch_size"] != meta["batch"] or cfg["split_seed"] != 2021 or cfg["seed"] != 2021):
            raise ValueError(f"Recipe mismatch {rd}")
        split_sha = (identity.get("source_train_manifest_sha256") or identity.get("split_manifest_hash")
                     or identity["split"]["manifest.json"])
        meta.update(split_manifest_sha256=split_sha,
                    recipe={k:cfg[k] for k in ("batch_size","dropout","epochs","max_epochs","patience",
                                               "encoder_windowing","encoder_token_budget","use_bf16") if k in cfg},
                    selected_step=manifest.get("selected_step", record.get("training",{}).get("selected_step")),
                    best_sha256=record.get("best_sha256"))
        base = getattr(ROOT, meta["root"])
        metrics[cell][fold] = dict(meta, **{k:actual[k] for k in ("n", *KEYS)},
                                   predictions=pred.relative_to(base).as_posix(), predictions_sha256=sha(pred),
                                   metrics_sha256=sha(saved), manifest_sha256=sha(rd/"run_manifest.json"))
        pairs.setdefault(cell, {})[fold] = [(p["sample_id"], p["label"], p["prediction"]) for p in rows]
    for cell, data in pairs.items():
        ids = [row[0] for fold in data.values() for row in fold]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Repeated target sample in {cell}")
    return metrics, pairs


def macro(counts):
    # The last two axes encode the true label and a single model prediction.
    tn, fp, fn, tp = counts.reshape(-1, 4).T
    return tn/np.maximum(1, 2*tn+fp+fn) + tp/np.maximum(1, 2*tp+fp+fn)


def paired(left, right, metrics, pairs):
    rng = np.random.default_rng(SEED)
    histograms, deltas, draws = {}, {}, []
    for fold in FOLDS:
        if fold not in metrics[right]:
            continue
        a, b = pairs[left][fold], pairs[right][fold]
        if [x[:2] for x in a] != [x[:2] for x in b]:
            raise ValueError(f"Unpaired IDs or labels in {fold}")
        # Paired row bootstrap via sufficient counts of (label, prediction A, prediction B).
        counts = np.bincount([4*y+2*u+v for (_,y,u),(_,_,v) in zip(a,b,strict=True)], minlength=8)
        histograms[fold] = counts.tolist()
        sample = rng.multinomial(len(a), counts/len(a), size=B).reshape(B,2,2,2)
        draws.append(100*(macro(sample.sum(3))-macro(sample.sum(2))))
        deltas[fold] = {k:100*(metrics[left][fold][k]-metrics[right][fold][k]) for k in KEYS}
    diff = np.array([d["macro_f1"] for d in deltas.values()])
    estimate = float(diff.mean())
    dist = np.mean(draws, axis=0)
    signs = np.array(list(itertools.product([-1,1], repeat=len(diff))))
    return dict(n=sum(map(sum,histograms.values())), deltas_pp=deltas, paired_counts=histograms,
                wins=int(sum(diff>1e-10)), losses=int(sum(diff< -1e-10)), ties=int(sum(abs(diff)<=1e-10)),
                left_mean=fmean(metrics[left][f]["macro_f1"] for f in deltas),
                right_mean=fmean(metrics[right][f]["macro_f1"] for f in deltas),
                delta_f1_pp=estimate, percentile95_pp=np.quantile(dist,[.025,.975]).tolist(),
                p_bootstrap_centered=(1+int(sum(abs(dist-estimate)>=abs(estimate))))/(B+1),
                p_exact_fold_signflip=float(np.mean(abs(signs@diff/len(diff))>=abs(estimate)-1e-10)))


def audit_run(job, lock_sha):
    run, cfg = job["id"], job["cfg"]
    rd = R/run
    m, t, d = [read_json(rd/f"{key}.json") for key in ("run_manifest","metrics_target_test","mechanisms")]
    claim_time, claimed = (rd/"target_once.lock").read_text().split()
    source = read_json(rd/"metrics_source_val.json")
    if not (claimed == lock_sha == t["lock_sha256"] and t["predictions_sha256"] == sha(rd/"predictions_target_test.jsonl")
            and t["best_sha256"] == m["best_sha256"] == source["best_sha256"] and t["reload_max_abs_logit_diff"] == 0
            and t["run_id"] == m["run_id"] == run == d["run_id"] and d["n_eval"] == source["n"]
            and d["lexicon_mode"] == "cjk_bigram" and len(d["per_expert_knockout"]) == 4
            and claim_time < t["evaluated_at"] and math.isclose(t["macro_f1"], (t["f1_real"]+t["f1_fake"])/2)):
        raise ValueError(f"Unverified result {run}")
    reference = -math.inf
    for row in read_json(rd/"learning_curve.json"):
        if row["domain_macro_f1"] >= reference + cfg["min_delta"]:
            reference, last_reset = row["domain_macro_f1"], row["epoch"]
    return dict(run_id=run, cell=cfg["cell"], fold=cfg["target_domain"], claimed_at=claim_time,
                source_f1=source["domain_macro_f1"], convergence=m["convergence"], last_reset=last_reset,
                optimizer_steps=m["optimizer_steps"], retries=[x["retry_id"] for x in m["attempts"]],
                best_kind=m["best_kind"], checkpoint=f"outputs/issue-10/stage2b/{run}/best.pt",
                checkpoint_status="retained_local", target=t, diagnostics=d)



def results():
    plan = read_json(R/"run_plan.json")
    lock = read_json(R/"source_only_winner_lock.json")
    seal = sha(R/"source_only_winner_lock.json")
    ledger = read_json(ROOT.out/"gpu_ledger.json")
    complete = read_json(ROOT.out/"TRAINING_COMPLETE")
    phases = [p for p in ledger["phases"] if p["stage"] == "evaluation"]
    if (ledger["active"] or [p["run_id"] for p in phases] != complete["completed"]
            or any(p["status"] != "completed" or p["claim"] != seal for p in phases)
            or ledger["charged_seconds"] > plan["gpu_budget_seconds"]
            or not math.isclose(complete["gpu_spent_seconds"] + sum(p["seconds"] for p in phases),
                                ledger["charged_seconds"])):
        raise ValueError("Incomplete ledger")
    runs = [audit_run(j, seal) for j in plan["jobs"]]
    if any(x["claimed_at"] <= lock["locked_at"] for x in runs):
        raise ValueError("Claim predated source selection")
    inputs = [(x["cell"],x["fold"],R/x["run_id"],dict(root="code",batch=32,campaign="stage2b")) for x in runs]
    metrics, pairs = collect(inputs + list(paths()))
    for group in metrics.values():
        for fold, entry in group.items():
            if entry["split_manifest_sha256"] != metrics["G1"][fold]["split_manifest_sha256"]:
                raise ValueError(f"Split manifest mismatch for {fold}")
    groups = {k:means(v) for k,v in metrics.items()}
    if len(groups) != 9 or any(v["n"] != (3405 if k == "M1_loramoe" else 8713) for k,v in groups.items()):
        raise ValueError("Historical matrix mismatch")
    comparisons = {f"{cell} - {ref}":paired(cell,ref,metrics,pairs)
                   for cell in VARIANTS for ref in metrics if ref not in VARIANTS or (cell,ref)==("G2","G1")}
    star = lock["G_star"]
    groups["G_star"] = groups[star]
    scores = groups[star]["domain_equal"]
    gate = scores["macro_f1"] >= 0.86
    any_gate = any(groups[c]["domain_equal"]["macro_f1"] >= .86 for c in VARIANTS)
    if len({run["target"]["evaluator_sha256"] for run in runs}) != 1:
        raise ValueError("Inconsistent evaluation code")
    write_json(R/"stage2b_gpu_ledger.json", ledger)
    exits = read_jsonl(ROOT.out/"exit_codes.jsonl")
    if len(exits) != len(runs) or any(x["exit_code"] != 0 for x in exits):
        raise ValueError("Unexpected training exit")
    write_json(R/"training_receipt.json", dict(completion=complete, exits=exits,
               marker_sha256=sha(ROOT.out/"TRAINING_COMPLETE"), ledger_sha256=sha(ROOT.out/"gpu_ledger.json"),
               source_lock_sha256=seal, claims={run["run_id"]:dict(time=run["claimed_at"],
               sha256=sha(R/run["run_id"]/"target_once.lock")) for run in runs}))
    return dict(attempt_id="issue-10", task_revision=5, seed=2021, protocol="weibo21_lodo_v1",
                execution_code_ref=plan["execution_code_ref"], plan_sha256=sha(R/"run_plan.json"),
                track_b=plan["track_b"], lock_sha256=seal, G_star=star, selection=lock["scores"],
                verdict="PASSED" if gate else ("PARTIAL" if any_gate else "NOT_PASSED"),
                G_star_f1_verdict="PASSED" if gate else "NOT_PASSED", accuracy_gate=scores["accuracy"]>=.873,
                per_variant_f1_gate={c:groups[c]["domain_equal"]["macro_f1"]>=.86 for c in VARIANTS},
                gpu_seconds=dict(training_with_preflight=complete["gpu_spent_seconds"],
                                 evaluation=sum(p["seconds"] for p in phases), total=ledger["charged_seconds"]),
                means=groups, folds=metrics, runs=runs, comparisons=comparisons,
                inference=dict(draws=B,seed=SEED,unit="paired sample_id within fixed fold",
                               statistic="domain-equal macro-F1 difference in pp",counts_order="4*y+2*left+right",
                               multiplicity="unadjusted exploratory", alternative="two-sided"))


def table(lines, headers, rows):
    lines.extend(["| "+" | ".join(headers)+" |", "|"+ "---|"*len(headers)])
    for row in rows:
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")


def pct(x):
    return f"{100*x:.2f}"


def summary(out):
    star, groups, comp = out["G_star"], out["means"], out["comparisons"]
    main = groups[star]["domain_equal"]
    gpu = out["gpu_seconds"]
    lines = ["# Issue #10 · Stage 2B 评估与归档", "",
             f"**{out['verdict']}**。源域锁定的 {star} 在 Weibo21 九折域等权 Macro-F1 为 {pct(main['macro_f1'])}%，"
             f"距 86.00% 门槛 {100*main['macro_f1']-86:+.2f} pp。Accuracy 为 {pct(main['accuracy'])}%，"
             f"距 87.30% 门槛 {100*main['accuracy']-87.3:+.2f} pp。"
             f"相对 ft_plain_moe 的 Macro-F1 差值为 {comp[star+' - ft_plain_moe']['delta_f1_pp']:+.2f} pp，"
             f"相对 Stage 2A Final 为 {comp[star+' - Final']['delta_f1_pp']:+.2f} pp。","",
             f"按 86.00% Macro-F1 对主候选单独判定为 **{out['G_star_f1_verdict']}**。"
             "总评 PASSED 表示主候选过线，PARTIAL 表示只有对照过线，NOT_PASSED 表示两组均未过线。Accuracy 独立报告。"
             f"G1 为 {pct(groups['G1']['domain_equal']['macro_f1'])}% F1、{pct(groups['G1']['domain_equal']['accuracy'])}% Accuracy。"
             "固定源选结果，不根据目标表现改选。","",
             f"仅用 18 份源验证结果锁定 G_star。G1 与 G2 的域等权源验证 Macro-F1 分别为 "
             f"{100*out['selection']['G1']['domain_macro_f1']:.4f}% 和 {100*out['selection']['G2']['domain_macro_f1']:.4f}%。"
             f"锁文件 [SHA-256 {out['lock_sha256']}](source_only_winner_lock.json)。G_star 是 {star} 的别名，未重复计数。","",
             "## 总体结果","",
             "协议 weibo21_lodo_v1，训练与划分种子均为 2021。数值单位为 %，ECE 越小越好。域等权列对折取算术平均，"
             "样本加权列按各折 n 加权，保留各折独立计算的 F1、AUROC 和十箱 ECE。"
             "九折共 8,713 条，Stage 1 M1_loramoe 仅有 disasters、finance、entertainment 共 3,405 条。",""]
    names = ["G1","G2","G_star","Final","ft_plain_moe","ft_eann_text","ft_erm","ft_dear","frozen_cirm_fnd","M1_loramoe"]
    table(lines, ["方法","折数"]+[w+" "+k for w in ("等权","加权") for k in ("Acc","F1","AUC","ECE")],
          [[c,groups[c]["folds"]]+[pct(groups[c][w][k]) for w in ("domain_equal","sample_weighted") for k in KEYS]
           for c in names])
    names.remove("G_star")
    lines += ["G1 冻结底座，G2 微调顶三层并加 L2-SP，均用 B32、r16、自然洗牌、样本均权 BCE、BF16 编码与 FP32 路由和损失。"
              "全文按独立窗口编码后聚合。适配器和分类头 dropout 均为 0.10，双视图保持适配器开启。"
              "Stage 2A Final 上限 6 轮，Stage 1 M1 上限 20 轮，二者 B128。ft 系列全文微调，"
              "ft_erm 包含 B32 和 B128，其余三项 B32。frozen_cirm_fnd 为冻结截断历史协议。"
              "历史划分清单摘要逐折相符。历史结果仅作同目标样本比较，更新预算、训练策略和长度等差异限制归因。",""]
    for k in KEYS:
        lines.extend([f"## 逐折 {k}（%）",""])
        table(lines, ["目标域","n"]+names,
              [[f,out["folds"]["G1"][f]["n"]]+[pct(out["folds"][c][f][k]) if f in out["folds"][c] else "—"
                                               for c in names] for f in FOLDS])
    lines.extend(["## 配对 Macro-F1 差值","",
                  "按折逐条核对 sample_id 与标签，在各折内成对有放回重抽原样本数，用标签及两侧预测的八格计数等价抽样。"
                  f"固定种子 {SEED}，{B:,} 次，报告域等权差的百分位区间及以观测差为中心的双侧 bootstrap p（加一修正）。"
                  "另列逐折差值穷举符号翻转双侧 p。胜负按左侧相对右侧计算。M1 仅在共同三折配对。"
                  "区间以固定模型和测试域为条件。训练集跨折重叠、同域样本相关及多重比较未校正会限制推断，所有检验均属探索性。",""])
    table(lines,["比较","n","左 F1%","右 F1%","胜/平/负","差 pp","95% CI pp","p 样本","p 折"],
          [[name,v["n"],pct(v["left_mean"]),pct(v["right_mean"]),f"{v['wins']}/{v['ties']}/{v['losses']}",
            f"{v['delta_f1_pp']:+.3f}"," ～ ".join(f"{t:+.3f}" for t in v["percentile95_pp"]),
            f"{v['p_bootstrap_centered']:.5f}",f"{v['p_exact_fold_signflip']:.5f}"] for name,v in comp.items()])
    delta = comp["G2 - G1"]["deltas_pp"]
    lines += ["G2 相对 G1 在三个预指定域的 Macro-F1 变化为 "+
              "、".join(f"{f} {delta[f]['macro_f1']:+.2f} pp" for f in ("finance","science","society"))+
              "。单种子对照只能描述顶层解冻与锚定正则这一组合的表现，无法单独识别各项修复的因果效应。","",
              "## 收敛与选模","",
              "C1 要求自然早停、最佳单轮不晚于第 18 轮且峰后至少 6 轮。C2 检查最佳及末轮适配器学习率均不低于 1.25×10⁻⁵。"
              "C3 要求最低 BCE 至少早于末轮两轮或末三轮极差小于 0.005。C4 描述 B32 最佳单轮步数是否落在 1,000–2,800。"
              "C4 不参与停止或选模。源验增益相对首轮。单轮峰值用于计时，正式 best.pt 按源验证 F1 优先、BCE 次优选择单轮或 Top-3/5 权重平均。",""]
    rows = []
    for x in out["runs"]:
        a = x["convergence"]
        rows.append([x["fold"],x["cell"],a["stop_reason"],a["best_epoch"],x["last_reset"],a["last_epoch"],
                     a["best_step"],x["optimizer_steps"],f"{100*a['val_f1_gain_vs_epoch1']:+.2f}",
                     *["✓" if a["C"+str(i)] else "×" for i in range(1,5)],x["best_kind"],str(x["target"]["epochs"])])
    table(lines,["域","组","停止","峰","重置","末","峰步","总步","增益 pp","C1","C2","C3","C4","best","轮次"],rows)
    lines += ["15 项自然早停。health G1 第 12→14 轮从 93.8510% 到 93.8544%，G2 第 4→5 轮从 92.3367% 到 92.3775%。"
              "两次提升均小于 min_delta=0.0005（0.05 pp），没有重置耐心计数。第 18 和第 10 轮分别早停，"
              "离实际单轮峰值仅 4 和 5 轮，严格 C1 均未通过。G2 的 entertainment、politics、science 到达 24 轮上限，"
              "C1 也未通过。没有预算截断，不能据此宣称全部充分收敛。","",
              "## 最佳权重的机制诊断","",
              "全量源验证集计算四个域无关专家各自清零输出增量后的 logit MAE、同类跨域质心差与分类向量的平均 cos²，"
              "以及源训练 cjk_bigram 词典掩码命中文档的翻转率和路由 JS。路由沿用训练端的批次平均，effE 为各模块 exp(H) 均值，"
              "share 为最大单专家份额。目标增益为完整模型减关闭全部适配器，G2 仍保留微调过的顶层。",""]
    rows = []
    for x in out["runs"]:
        d = x["diagnostics"]
        rows.append([x["fold"], x["cell"], *[f"{d[s]['mean_effective_experts']:.3f} / {pct(d[s]['max_single_expert_share'])}"
                     for s in ("routing_source_val","routing_target_test")],
                     " / ".join(f"{e['logit_mae']:.3f}" for e in d["per_expert_knockout"]),
                     f"{d['cf_hits']}/{d['n_eval']}",pct(d["cf_pred_flip_rate"]), f"{d['cf_route_js']:.6f}",
                     f"{d['source_val_ortho_w_cos2']:.5f}", *[f"{d['anchor_gain_pp'][k]:+.2f}" for k in ("macro_f1","auroc")]])
    table(lines,["域","组","源 effE/share%","目标 effE/share%","敲除 MAE 0–3","命中/源 n","翻转%","JS","cos²","ΔF1 pp","ΔAUC pp"],rows)
    lines += ["## 类别与阈值诊断","",
              "正式预测仅按单条文本的 logit ≥ 0（p ≥ 0.5）判假。按批并行推理，无域标签或目标适配。"
              "Oracle 仅在已保存的目标 logits 上扫描 −8 至 8、步长 0.25 的网格，差值为网格最高 F1 减正式 F1，未回写阈值。",""]
    table(lines, ["域","组","真 F1%","假 F1%","BCE","预测假%","ℓ真","ℓ假","Oracle F1%","logit 阈值","差 pp"],
          [[x["fold"],x["cell"],pct(t["f1_real"]),pct(t["f1_fake"]),f"{t['bce']:.4f}",pct(t["pred_fake_rate"]),
            f"{t['l_real']:.3f}",f"{t['l_fake']:.3f}",pct(t["diagnostic_oracle_f1"]),t["diagnostic_oracle_t"],
            f"{t['diagnostic_offset_gap_pp']:.2f}"] for x in out["runs"] for t in [x["target"]]])
    lines += ["## 范围与证据","",
              f"预检及训练 {gpu['training_with_preflight']:.2f} 秒，评估诊断 {gpu['evaluation']:.2f} 秒，"
              f"合计 {gpu['total']/3600:.4f} / 14.00 GPU 小时（按阶段墙钟计费）。"
              "Track B ARG-CN 为 waiting_for_external_asset。没有自动扩种、合并或晋升。","",
              "历史目标结果已影响设计，源选锁约束本轮选择。单种子结果、路由分散和小 JS 均不足以证明因果不变性或专家语义分工。"
              "逐项身份、诊断、配对计数见 [结果](stage2b_results.json)，配方与环境见 [计划](run_plan.json)，"
              "训练及评估见 [账本](stage2b_gpu_ledger.json)。"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    out = results()
    write_json(R/"stage2b_results.json",out)
    (R/"stage2b_summary.md").write_text(summary(out),encoding="utf-8",newline="\n")
