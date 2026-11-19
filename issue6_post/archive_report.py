"""Report the independently checked rows of the finite Issue 6 experiment."""
import hashlib
import json
from pathlib import Path

from .archive_screen import CORE, usable


def f(value):
    return "—" if value is None else f"{value:.4f}"


def table(headers, rows):
    return ["", "| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def render(data, slots):
    lines = ["# Issue 6 · 类别条件 MMD 的锁定结果", "",
             f"task_revision 1 · 训练提交 `{data['training_execution_code_ref']}` · "
             f"后处理提交 `{data['post_execution_code_ref']}`。", "",
             "归档按 8 个比较槽验收。7 个槽本轮训练。英文 R1 严格复用 Issue 3 的 D、其源选 best 及原目标预测。"
             "每折单独判断。默认晋升为 `not_in_scope`。", "",
             "源主指标为各源域等权的 Macro-F1。目标预测用源域选出的 best、固定 0.5 阈值，"
             "AUROC 使用连续分数。混淆矩阵行是真值、列是预测，顺序均为真新闻 0、假新闻 1。",
             "", "## 科学评审修订 · 等待第二次复审", "",
             "训练、独立诊断、目标评价与归档均已完成。本报告沿用冻结契约第 7、8 节及全部原判定。",
             "", "**中文。** R3 相对无对齐的 R0，在 c、e_all、z 上均降低了所测源域可读性，并通过源任务保留门槛"
             "（exploratory_support）。c 的线性 BA 降幅只比 3 个百分点门槛高 0.17 个百分点。"
             "在 749 条锁定目标样本上，Macro-F1 从 0.8167 降至 0.7835（下降 3.32 个百分点），"
             "AUROC 从 0.9324 降至 0.9248。源探针衡量源表示可读出的信息，目标指标衡量原分类头迁移后的辨别能力。"
             "本折仍可读出领域信息，两项观察可以同时成立。直接检验替换 GRL 的 R1→R2 仅使 c 线性 BA 下降 1.06 个百分点；"
             "R2→R3 扩大覆盖并重分配权重后，c 线性与 MLP BA 分别回升 1.22 和 1.96 个百分点。两项均为 not_supported。",
             "", "**英文。** 三项均保留 inconclusive。下列百分点差值区分测量资格和已观测到的不利方向。",
             "", "- R1→R2 的必要槽均收敛，任务保留通过。c 的线性、MLP 条件域 BA 分别上升 5.77、3.33 个百分点。"
             "两种探针同向反升，已测得的领域可辨识性变化不支持预期的域混淆改善。MLP 下降量为负触发契约第 8 节的判定。",
             "- R2→R3 的 z/y1 MLP（R3）达到 200 epoch 上限，z 的条件 MLP 均值仅供描述。"
             "z 的线性 BA 仅下降 0.02 个百分点。正式源 F1 下降 1.34 个百分点，c 任务探针 F1、AUROC 分别下降 2.25、1.12 个百分点，任务保留失败。",
             "- R0→R3 的 R0 c/y0 与 R3 z/y1 两个 MLP 达到上限。c、e_all、z 的线性 BA 分别下降 2.75、2.36、1.38 个百分点，均低于 3 个百分点。"
             "正式源 F1 下降 2.38 个百分点，c、e_all 任务探针 F1 分别下降 2.56、2.05 个百分点，任务保留失败。"]
    for fold, group in data["folds"].items():
        rows = group["rows"]
        comparisons = group["comparisons"]
        lines.extend(["", f"## {fold}", ""])
        lines.extend(table(("方法", "源域等权 F1", "源合并 F1", "目标 F1", "目标 AUROC", "准确率",
                            "真误报", "假召回", "预测假占比", "目标 n", "混淆矩阵"),
            [[r["cell"], f(r["source"]["domain_macro_f1"]), f(r["source"]["macro_f1"]),
              *[f(r["target"][k]) for k in ("macro_f1", "auroc", "accuracy", "true_news_false_positive_rate",
                  "fake_news_recall", "predicted_fake_fraction")], r["target"]["n"], r["target"]["confusion_matrix"]]
             for r in rows]))
        lines.extend(["下表差值为后者减前者。域探针下降值在后续表中采用前者减后者。R3 相对 R2 "
                      "同时把对齐位置扩至 e_all、z 并将 c 的权重降至三分之一。"])
        lines.extend(table(("前→后", "判定", "源域等权 F1 差", "目标 F1 差", "目标 AUROC 差", "F1/AUROC 反向"),
            [[f"{v['old']}→{v['new']}", v["status"], f(-v["task_old_minus_new"]["formal_source_domain_macro_f1"]),
              f(v["target_new_minus_old"]["macro_f1"]), f(v["target_new_minus_old"]["auroc"]),
              {True:"是",False:"否",None:"未定义"}[v["opposite_target_macro_f1_auroc"]]] for v in comparisons]))
        for cmp in comparisons[:3]:
            lines.append(f"### {cmp['old']} → {cmp['new']} · {cmp['status']}")
            lines.append("")
            for key, label in (("missing_or_insufficient","缺失或覆盖不足"), ("challenge_evidence","挑战证据"),
                               ("domain_gate_failures","域门槛未过"), ("task_retention_violations","任务下降超过 .01")):
                if cmp[key]:
                    reasons = [reason.replace(" (cross-probe conflict)", "（触发 MLP 负下降量规则）")
                               for reason in cmp[key]]
                    lines.append(f"- {label} · " + "、".join(reasons))
            lines.extend(table(("表示", "线性 BA 下降", "MLP BA 下降", "任务 F1 下降", "任务 AUROC 下降"),
                  [[rep, f(cmp["domain_ba_old_minus_new"][rep]["linear_domain"]),
                    f(cmp["domain_ba_old_minus_new"][rep]["mlp_domain"]),
                    f(cmp["task_old_minus_new"][rep+"/macro_f1"]), f(cmp["task_old_minus_new"][rep+"/auroc"])]
                   for rep in CORE]))
        lines.append("类别条件 BA 先对全部预期源域的召回率等权，再对 y0、y1 等权。"
                     "单项星号表示该槽不可评价或未达到操作性收敛。条件均值须两槽均合格；带星号的均值仅供描述。")
        rep_rows = []
        for r in rows:
            for rep in CORE:
                sc = r["core"][rep]
                def cell(kind, metric):
                    qualified = (usable(slots[r["run_id"], kind, rep, metric])
                                 if metric in ("y0", "y1") else sc[kind]["usable"])
                    return f(sc[kind][metric]) + ("" if qualified else "*")
                rep_rows.append([r["cell"], rep, *[cell(k,x) for k in ("linear_domain","mlp_domain")
                                                   for x in ("y0","y1","conditional_ba")],
                                cell("task","macro_f1"), cell("task","auroc")])
        lines.extend(table(("方法","表示","线性 y0","线性 y1","线性均值","MLP y0","MLP y1","MLP均值",
                            "任务 F1","任务 AUROC"),rep_rows))
        health = []
        for r in rows:
            cov, h = r["coverage"], r["health"]
            train_flags = r["training_saturation"]
            sustained = sorted({rep for e in train_flags or [] for rep in e["persistent"]})
            route = (h.get("router_all") or {}).get("top1_fraction")
            health.append([r["cell"], f"{r['selected_step']} / {r['last_step']}",
                  r["selected_exposure"]["active_steps"], r["selected_exposure"]["body_tokens"],
                  " / ".join(f(x) for x in cov.get("valid_step_fractions_y0_y1", [])) or "不适用",
                  ", ".join(sustained) or ("无" if train_flags is not None else "历史未测"),
                  " / ".join(f(x) for x in route) if route else "未评估",
                  h["gradient_batches_measured"]])
        lines.extend(table(("方法","best / last 步","至 best 活跃步","至 best 正文 token","y0/y1 有效步占比",
                            "训练持续饱和表示","五专家 top1 占比","梯度实测批数"),health))
        for r in rows:
            if r["health"]["kernel_warnings"]:
                lines.append(f"- {r['cell']} 固定源子集核诊断 · " + ", ".join(r["health"]["kernel_warnings"]))
    budget = data["budget"]
    lines.extend(["","## 资源与复核","",
                 f"前置、训练及恢复 {budget['training_gpu_seconds']/3600:.4f} GPU 小时；"
                 f"后处理 GPU {budget['post_gpu_seconds']/3600:.4f} 小时。"
                 f"归档前已闭合 CPU {budget['closed_cpu_seconds']/3600:.4f} 小时（含 intake）。"
                 "该 CPU 数是归档退出前快照。最终关闭账本记录 CPU 1,044.08 秒、全部 GPU 35,223.33 秒。"
                 "训练状态写入修复为 `cc5141680f050e0958589099e584fc839a23a1fd`，"
                 "CPU 归档恢复为 `43ac3cfc42942e0fa494fb7634dcd58bb7fd1be5`。",
                 "", f"预声明 480 个探针槽，{data['slot_statuses']['completed']} 个完成，"
                 f"{data['probe_evaluable']} 个可评价，{data['probe_converged']} 个达到操作性收敛条件。"
                 "其余两个 MLP 到达 200 epoch 上限。", "",
                 "完整逐例预测、480 槽及其收敛记录、各方法的 17 个表示、固定核尺度及成对覆盖、"
                 "专家干预／配对、路由按源域和标签的统计、无更新梯度及过程记录均由证据索引定位。"
                 "结果 JSON 保存全部指标、选模与暴露、六组新旧方向及失败原因。"
                 "本地 best 的 SHA-256 已复查，权重备份状态按 manifest 登记。",
                 "", "## 解释边界", "",
                 "单训练 seed 为 2021，各方法初始数值轨迹、早停与累计辅助暴露各异。"
                 "source_val 同时用于挑选 checkpoint 和诊断，两个目标折已有历史观测。"
                 "阈值是工程筛选线，不能推出统计显著性或非劣性。", "",
                 "MMD 使用含对角项的经验平方估计，有限样本存在偏差。固定子集的核饱和是诊断警告，"
                 "训练中连续三个轮末极值才计持续饱和。oracle 干预使用真实标签，只作诊断。"
                 "路由分布无法单独确立专家语义或所有 Hc 表示的统计独立。", "",
                 "Issue 3 的中文线性探针曾有 59 个收敛警告，英文 MLP 有 3 个触顶；历史英文 D 的 "
                 "expert 2 mean_gate 约 99.996740%。本次新探针按统一口径另行记录。", "",
                 "[机器可读结果](results.json) · [证据和全版本索引](evidence.json) · "
                 "[完整阶段账本](../postprocess/phase_ledger.json) · [终端状态](../postprocess/terminal_state.json)", ""])
    return "\n".join(lines)


def render_saved():
    """Render the fixed Issue 6 report from archived summaries without model dependencies."""
    root = Path(__file__).resolve().parents[1] / "reports/issue-6"
    probes = root / "postprocess/probes"
    raw = (probes / "results.jsonl").read_bytes()
    summary = json.loads((probes / "summary.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != summary["results_sha256"]:
        raise ValueError("Probe records differ from the archived summary")
    rows = [json.loads(line) for line in raw.splitlines()]
    slots = {(r["run_id"], r["kind"], r["representation"], r["condition"]): r for r in rows}
    if len(slots) != len(rows) or len(rows) != 480:
        raise ValueError("Expected 480 distinct probe slots")
    return render(json.loads((root / "final/results.json").read_bytes()), slots)
