"""Report the independently checked rows of the finite Issue 6 experiment."""
from .archive_screen import CORE


def f(value):
    return "—" if value is None else f"{value:.4f}"


def table(headers, rows):
    return ["", "| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def render(data):
    lines = ["# Issue 6 · 类别条件 MMD 的锁定结果", "",
             f"task_revision 1 · 训练提交 `{data['training_execution_code_ref']}` · "
             f"后处理提交 `{data['post_execution_code_ref']}`。", "",
             "归档按 8 个比较槽验收。7 个槽本轮训练。英文 R1 严格复用 Issue 3 的 D、其源选 best 及原目标预测。"
             "每折单独判断。默认晋升为 `not_in_scope`。", "",
             "源主指标为各源域等权的 Macro-F1。目标预测用源域选出的 best、固定 0.5 阈值，"
             "AUROC 使用连续分数。混淆矩阵行是真值、列是预测，顺序均为真新闻 0、假新闻 1。"]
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
                    lines.append(f"- {label} · " + "、".join(cmp[key]))
            lines.extend(table(("表示", "线性 BA 下降", "MLP BA 下降", "任务 F1 下降", "任务 AUROC 下降"),
                  [[rep, f(cmp["domain_ba_old_minus_new"][rep]["linear_domain"]),
                    f(cmp["domain_ba_old_minus_new"][rep]["mlp_domain"]),
                    f(cmp["task_old_minus_new"][rep+"/macro_f1"]), f(cmp["task_old_minus_new"][rep+"/auroc"])]
                   for rep in CORE]))
        lines.append("类别条件 BA 先对全部预期源域的召回率等权，再对 y0、y1 等权。"
                     "带星号的探针有缺组、未评估或未操作性收敛，对应值只作描述。")
        rep_rows = []
        for r in rows:
            for rep in CORE:
                sc = r["core"][rep]
                def cell(kind, metric):
                    return f(sc[kind][metric]) + ("" if sc[kind]["usable"] else "*")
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
                 "归档 worker 自身的完整墙时在队列关闭后写入 phase_ledger.json。",
                 "", f"探针预留 480 槽，各状态为 `{data['slot_statuses']}`。", "",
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
