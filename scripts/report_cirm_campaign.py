"""Build auditable CIRM reports from this sealed campaign only, including partial state."""
import collections
import csv
import datetime as dt
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import ROOT, read_json, sha, write_json


def atomic(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    write_json(temp, value)
    temp.replace(path)


def summarize_training(rd):
    rd = Path(rd)
    path = rd / "training_diagnostics.json"
    if path.exists():
        return read_json(path)
    sums = collections.Counter()
    counts = collections.Counter()
    first = last = None
    batches = 0
    experts = []
    log = rd / "train_log.jsonl"
    if log.exists():
        lines = log.read_text(encoding="utf-8").splitlines()
    else:
        with zipfile.ZipFile(rd / "checkpoints_and_training_log.zip") as z:
            lines = z.read("train_log.jsonl").decode("utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        first = row if first is None else first
        last = row
        batches += 1
        for key, val in row.items():
            if isinstance(val, (int, float)) and math.isfinite(val):
                sums[key] += val
                counts[key] += 1
        if row.get("expert_mean"):
            experts.append(row["expert_mean"])
    result = dict(logged_steps=batches, first_step=first.get("step") if first else None,
                  last_step=last.get("step") if last else None,
                  means={k: sums[k] / counts[k] for k in sums},
                  expert_mean=[statistics.mean(v[k] for v in experts) for k in range(len(experts[0]))] if experts else None,
                  last_step_diagnostics={k: v for k, v in (last or {}).items() if k != "sample_ids"},
                  parameter_updates=read_json(rd / "parameter_updates.json"))
    atomic(path, result)
    return result


def aggregate(records):
    groups = collections.defaultdict(list)
    for row in records:
        variant = row["variant"]
        groups[(row["dataset"], variant)].append(row)
    result = []
    for (dataset, variant), rr in sorted(groups.items()):
        per_seed = collections.defaultdict(dict)
        per_domain = collections.defaultdict(list)
        for r in rr:
            assert r["target"] not in per_seed[r["seed"]], "duplicate domain/seed"
            per_seed[r["seed"]][r["target"]] = r["macro_f1"]
            per_domain[r["target"]].append(r["macro_f1"])
        seed_means = {str(s): statistics.mean(v.values()) for s, v in sorted(per_seed.items())}
        expected = 9 if dataset == "weibo21" else 3
        complete = set(per_seed) == {2021, 2022, 2023} and all(len(v) == expected for v in per_seed.values())
        mean_metrics = {}
        for metric in ("accuracy", "bce", "auroc", "real_precision", "real_recall", "real_f1", "fake_precision", "fake_recall", "fake_f1"):
            seed_values = []
            for seed in per_seed:
                values = [r[metric] for r in rr if r["seed"] == seed and r[metric] is not None]
                if values:
                    seed_values.append(statistics.mean(values))
            mean_metrics[metric] = statistics.mean(seed_values) if seed_values else None
        domain_means = {d: statistics.mean(v) for d, v in per_domain.items()}
        result.append(dict(dataset=dataset, variant=variant, completed_runs=len(rr), expected_runs=3*expected,
                           complete=complete, mean_macro_f1=statistics.mean(seed_means.values()),
                           std_seed_means=statistics.stdev(seed_means.values()) if len(seed_means) > 1 else None,
                           seed_domain_means=seed_means, domain_seed_matrix=dict(per_seed), domain_means=domain_means,
                           worst_domain=min(domain_means, key=domain_means.get), worst_domain_macro_f1=min(domain_means.values()),
                           **mean_metrics))
    return result


def write_csv(path, records, fields):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def pct(value):
    return "—" if value is None else f"{value*100:.2f}"


def build_report(folder, state="running", current=None, error=None):
    folder = Path(folder)
    campaign = read_json(folder / "campaign.json")
    records, statuses, failures = [], [], []
    for job in campaign["jobs"]:
        path = folder / "results" / (job["job_id"] + ".json")
        result = read_json(path) if path.exists() else {"status": "pending"}
        cfg = job["cfg"]
        variant = cfg.get("ablation", "full" if cfg["model_id"] == "cirm_fnd" else "plain_moe")
        status = dict(job_id=job["job_id"], dataset=cfg["dataset"], variant=variant,
                      target=cfg["target_domain"], seed=cfg["seed"], status=result["status"],
                      run_dir=result.get("run_dir", ""), error=result.get("error", ""))
        statuses.append(status)
        if result["status"] == "failed":
            failures.append(status)
        if result["status"] != "completed":
            continue
        rd = Path(result["run_dir"])
        mt = read_json(rd / "metrics_target_test.json")
        source = read_json(rd / "metrics.json")
        manifest = read_json(rd / "run_manifest.json")
        resource = read_json(rd / "resource_usage.json")
        diag = read_json(rd / "training_diagnostics.json")
        reload = read_json(rd / "reload_check.json")
        archived = read_json(rd / "archive.json")
        assert reload["passed"] and manifest["identity"]["code_hash"] == campaign["code_hash"]
        step_epoch = math.ceil(manifest["train_n"] / cfg["batch_size"])
        row = dict(job_id=job["job_id"], model_id=cfg["model_id"], dataset=cfg["dataset"],
                   protocol=cfg["protocol"], profile=cfg["profile"], variant=variant,
                   target=cfg["target_domain"], seed=cfg["seed"], track=job["track"],
                   n=mt["n"], macro_f1=mt["macro_f1"], accuracy=mt["accuracy"], bce=mt["bce"], auroc=mt["auroc"],
                   source_domain_macro_f1=source["domain_macro_f1"], train_n=manifest["train_n"], val_n=manifest["val_n"],
                   best_epoch=source["step"] / step_epoch, last_step=diag["last_step"],
                   last_epoch=diag["last_step"] / step_epoch if diag["last_step"] else None,
                   elapsed_training_seconds=resource["elapsed_seconds"], parameters=resource["parameters"],
                   peak_reserved_gib=resource["peak_reserved_gib"], ram_gib=resource["ram_gib"],
                   donor_ratio=diag["means"].get("donor_ratio"), mask_mean=diag["means"].get("mask_mean"),
                   sample_entropy=diag["means"].get("sample_entropy"), batch_entropy=diag["means"].get("batch_entropy"),
                   route_js=diag["means"].get("route"), prediction_js=diag["means"].get("prediction"),
                   reload_delta=reload["max_abs_logit_delta"],
                   archive_seconds=archived.get("archive_seconds", 0),
                   run_dir=str(rd), checkpoint=f"{result['archive']}::best.pt", archive_sha256=result["archive_sha256"])
        for i, name in enumerate(("real", "fake")):
            for metric in ("precision", "recall", "f1"):
                row[f"{name}_{metric}"] = mt[metric][i]
        records.append(row)
    grouped = aggregate(records)
    counts = collections.Counter(r["status"] for r in statuses)
    commands = [json.loads(x) for x in (folder / "commands.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()] if (folder / "commands.jsonl").exists() else []
    wall = sum(c["wall_seconds"] for c in commands)
    archive_wall = sum(r["archive_seconds"] for r in records)
    main_done = sum(r["track"] == "main" for r in records)
    elapsed_per_done = (wall + archive_wall) / max(1, len(records))
    remaining_hours = elapsed_per_done * (306-len(records)) / 3600 if records else None
    progress = dict(state=state, updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    expected=306, completed=len(records), main_completed=main_done, main_expected=36,
                    ablation_completed=len(records)-main_done, ablation_expected=270,
                    failed=counts["failed"], pending=counts["pending"], running=counts["running"],
                    current_job=current, command_wall_hours=wall/3600, archive_wall_hours=archive_wall/3600,
                    rough_remaining_hours=remaining_hours,
                    remaining_estimate_note="Observed command time plus recorded lossless archive time; first two deflate archive times uninstrumented. Domains/ablations differ; not a completion guarantee",
                    blocker=error)
    atomic(folder / "progress.json", progress)
    atomic(folder / "aggregate.json", dict(groups=grouped, records=records,
             aggregation="equal domains within each seed, then mean and sample SD across three seed means",
             complete=len(records)==306 and not failures, publication_reproduction_status="not_claimed"))
    write_csv(folder / "RUN_STATUS.csv", statuses, list(statuses[0]))
    fields = ["job_id","model_id","dataset","protocol","profile","variant","target","seed","track","n",
              "macro_f1","accuracy","bce","auroc","real_precision","real_recall","real_f1","fake_precision","fake_recall","fake_f1",
              "source_domain_macro_f1","train_n","val_n","best_epoch","last_epoch","elapsed_training_seconds","parameters",
              "peak_reserved_gib","ram_gib","donor_ratio","mask_mean","sample_entropy","batch_entropy","route_js","prediction_js",
              "reload_delta","archive_seconds","run_dir","checkpoint","archive_sha256"]
    write_csv(folder / "ALL_RUNS.csv", records, fields)
    for dataset in ("weibo21", "en3"):
        write_csv(folder / f"dg_main_{dataset}.csv", [r for r in records if r["track"]=="main" and r["dataset"]==dataset], fields)
    write_csv(folder / "cirm_ablations.csv", [r for r in records if r["dataset"]=="weibo21"], fields)
    by_key = {(r["dataset"],r["variant"],r["target"],r["seed"]):r for r in records}
    comparisons=[]
    for group in grouped:
        if group["dataset"]!="weibo21" or group["variant"]=="full":
            continue
        pairs=[]
        for r in records:
            if r["dataset"]=="weibo21" and r["variant"]==group["variant"]:
                full=by_key.get(("weibo21","full",r["target"],r["seed"]))
                if full:pairs.append(dict(target=r["target"],seed=r["seed"],delta=full["macro_f1"]-r["macro_f1"]))
        seeds=collections.defaultdict(list)
        for pair in pairs:seeds[pair["seed"]].append(pair["delta"])
        means={s:statistics.mean(v) for s,v in seeds.items()}
        comparisons.append(dict(variant=group["variant"],pairs=len(pairs),complete=len(pairs)==27,
                                mean_full_minus_variant=statistics.mean(means.values()) if means else None,
                                std_seed_delta=statistics.stdev(means.values()) if len(means)>1 else None,
                                seed_mean_delta=means,positive_pairs=sum(p["delta"]>0 for p in pairs),
                                negative_pairs=sum(p["delta"]<0 for p in pairs)))
    atomic(folder / "paired_ablation_deltas.json", comparisons)
    title="完整实验报告" if len(records)==306 and not failures else "实验进度与阶段报告（尚未全部完成）"
    lines=[f"# CIRM-FND {title}","",f"更新：{progress['updated_utc']}；状态：`{state}`；完成 **{len(records)}/306**，失败 {len(failures)}。",
           "", "## 实验范围与预注册", "",
           "用户已授权完整模型＋全部消融与对照。中文 Weibo21 九个目标域×三个训练种子=27次，英文 En-3 三目标域×三个种子=9次；中文九项非full CIRM消融与PlainMoE各27次，共270次。完整模型中文27次同时作为消融full行，不重复训练。共306个作业ID，但只有279个不同训练配置组合：routing_consistency与no_specialization是同一配置的两个名称，重复27个domain×seed。原始结果全部保留，两个别名不视为独立机制证据或额外种子。见QUEUE_CONTENTS_AUDIT.md。",
           "",f"代码基线 `{campaign['git_base']}`；训练源文件hash `{campaign['code_hash']}`；完整队列hash `{sha(folder/'campaign.json')}`。所有306份配置在首个目标评价前冻结，搜索预算为0，不根据目标成绩改参。",
           "", "## 数据、协议与模型", "",
           "Weibo21公开处理快照经DG去重后8713条；M3FEND released En-3 processed snapshot经DG处理后26341条。标签0=real、1=fake；语义和14份split通过既有证据及本次审计。中文是主题领域泛化，英文同时含来源差异，不等同事件严格隔离。每折目标域全部留作最终测试，其余域按domain×label约80/20划分源训练/验证；split_seed=2021。训练种子2021/2022/2023不改变划分。",
           "", "仅新闻正文输入。真实中文hfl/chinese-roberta-wwm-ext、英文FacebookAI/roberta-base固定快照冻结且eval，长度128；实际资产hash见pretrained/encoders.lock.json和run_manifest。mask=768→128→1；路由768→128→5；五独立TextCNN专家，窗口1/2/3/5/10，各64通道，320维融合。",
           "", "训练仅使用源域；donor来自当前源训练batch、同标签不同源域。反事实整个构造停止梯度并重置padding，perturbed分支对共享参数求导。源域对抗通过GRL实现；loss初值specific=.1、adv=.1、route=1、prediction=1、specialization=.01，alpha_max=.2。逐式与草稿差异见CIRM-FND/docs/FORMULAS.md和METHOD_ALIGNMENT.md；这些机制不构成因果识别证明。",
           "", "## 固定训练设置与选模", "",
           "硬件local_rtx5060ti_16gb：RTX5060Ti16GB、torch2.7.1+cu128。已再次完成FP32/BF16/FP16真实CUDA优化检查；本实验仍使用已校准FP32计算与FP16 Token缓存。batch32，中文每源域4条、英文每源域16条，域内自然标签分布，独立采样器/配对/alpha RNG；无普通梯度累积。每个fold/配置先做完整三步源数据校准，随后从声明seed重新初始化。",
           "", "AdamW lr=.0003、weight_decay=.01（bias和一维参数不衰减）、全局梯度裁剪1，无学习率scheduler，下游无dropout。最多20epoch，源验证连续5epoch未改善早停；第1epoch只分类，第2–3epoch线性增加辅助系数。一个epoch=ceil(source_train_n/32)个均衡采样更新，不承诺每个源样本恰好出现一次。以源域等权Macro-F1最大选best，平局选BCE更低再选更早epoch。阈值固定.5。目标域不参加训练、配对、早停或调参；仅源选模及独立reload通过后执行最终评价。",
           "", "## 正式结果", "",
           "下表F1/Accuracy/AUROC以百分数表示；±为先域等权、再三个seed均值的样本标准差。缺域/缺seed的行仅是临时描述，不能当完整正式结论。完整逐域×seed、两类precision/recall/F1、BCE、AUROC和路径见ALL_RUNS.csv。",
           "", "| 数据 | 变体 | 完成/应有 | Macro-F1 ± SD | Accuracy | AUROC | 最差域均值 |", "|---|---|---:|---:|---:|---:|---|"]
    for g in grouped:
        lines.append(f"| {g['dataset']} | {g['variant']} | {g['completed_runs']}/{g['expected_runs']} | {pct(g['mean_macro_f1'])} ± {pct(g['std_seed_means'])} | {pct(g['accuracy'])} | {pct(g['auroc'])} | {g['worst_domain']} {pct(g['worst_domain_macro_f1'])} |")
    if not grouped:lines.append("| 待运行 | — | 0 | — | — | — | — |")
    lines += ["", "### 完整模型逐域×seed", "", "| 数据 | 目标域 | seed2021 | seed2022 | seed2023 | 均值 |", "|---|---|---:|---:|---:|---:|"]
    for dataset in ("weibo21","en3"):
        targets=sorted({j['cfg']['target_domain'] for j in campaign['jobs'] if j['track']=='main' and j['cfg']['dataset']==dataset})
        for target in targets:
            vals=[by_key.get((dataset,'full',target,s),{}).get('macro_f1') for s in (2021,2022,2023)]
            present=[v for v in vals if v is not None]
            lines.append(f"| {dataset} | {target} | {' | '.join(pct(v) for v in vals)} | {pct(statistics.mean(present) if present else None)} |")
    lines += ["", "## 消融比较与结论边界", "", "差值=完整CIRM − 对照，单位为Macro-F1百分点。只比较相同domain/seed；完整性不足不下总体结论，不把27个域×seed当作27个独立seed。仅3个训练seed，不自动声称统计显著。", "", "| 对照 | 配对数 | F1差值 ± seed差值SD | 正/负配对 |", "|---|---:|---:|---:|"]
    for c in comparisons:
        lines.append(f"| {c['variant']} | {c['pairs']}/27 | {pct(c['mean_full_minus_variant'])} ± {pct(c['std_seed_delta'])} | {c['positive_pairs']}/{c['negative_pairs']} |")
    completed_comparisons=[c for c in comparisons if c['complete']]
    if completed_comparisons:
        lines += ["", "已完成的成对比较显示："]
        for c in completed_comparisons:
            delta=c['mean_full_minus_variant']
            lines.append(f"- 相对 `{c['variant']}`，完整模型域等权Macro-F1 {'高' if delta>=0 else '低'} {abs(delta)*100:.2f} 个百分点；这是当前冻结配置的实测差异。")
    lines += ["", "本campaign不包含其余基线的正式运行，故不能据此声称优于所有基线或达到SOTA。仅frozen profile、未搜索默认超参数和128-token截断；没有端到端微调、超参敏感性曲线或因果有效性验证。PlainMoE是本次唯一结构基线；已知领域MDFEND和额外输入M3FEND没有混入主表。paper_result_reproduced=false。",
              "", "## 机制诊断、验证和资源", "",
              "每个run保留训练损失、辅助系数、donor比例、扰动大小、mask分位数、专家平均门控与熵、梯度范数。training_diagnostics.json和原始压缩train_log.jsonl可审计；ALL_RUNS.csv给出主要均值。best/last含optimizer、RNG、真实encoder引用及身份，独立进程实际重载encoder并严格加载下游state_dict；源验证logit最大误差容差1e-6，在线/FP16缓存logit容差.01。",
              "",f"已完成命令累计耗时 {wall/3600:.2f} 小时（含记录的失败尝试、编码/校准/训练/独立reload/target命令）；另已记录无损归档耗时 {archive_wall/3600:.2f} 小时。前两次DEFLATE归档未单独计时；报告生成和队列检查开销未计入。"]
    if records:
        lines += [f"已完成run的训练器GPU峰值reserved最大 {max(r['peak_reserved_gib'] for r in records):.3f} GiB、RAM最大 {max(r['ram_gib'] for r in records):.3f} GiB；这些是进程/allocator口径，非全系统占用。",
                  f"独立reload最大logit差 {max(r['reload_delta'] for r in records):.3g}。训练循环均值 {statistics.mean(r['elapsed_training_seconds'] for r in records)/60:.2f} 分钟/已完成run。当前均值推算余量约 {remaining_hours:.1f} 小时，仅排期参考，各语言/域大小/消融/早停不同。"]
    if (folder/'resources_latest.json').exists():
        r=read_json(folder/'resources_latest.json')
        lines += [f"最近启动前磁盘：项目 {r['project_gib']:.2f} GiB，D盘空闲 {r['free_disk_gib']:.2f} GiB，活跃.pt {r['active_checkpoint_gib']:.2f} GiB，Token cache {r['token_cache_gib']:.2f} GiB。"]
    lines += ["", "## 产物、归档与续跑", "",
              "- campaign.json及campaign.sha256：冻结队列、配置与数据hash、代码身份、授权范围。",
              "- configs/：306份实际执行YAML；commands.jsonl：命令、返回码、日志、实际时间。",
              "- logs/及console.log：逐run训练/目标评估与控制台日志；RUN_STATUS.csv：逐run状态和错误。",
              "- ALL_RUNS.csv、dg_main_weibo21.csv、dg_main_en3.csv、cirm_ablations.csv：逐run指标；aggregate.json、paired_ablation_deltas.json：正确聚合与成对差值。",
              "- 每run的resolved_config.yaml、run_manifest.json、learning_curve.jsonl、metrics*.json、predictions_*.jsonl、reload_check.json及resource_usage.json保留在run_dir。",
              "- EXPERIMENT_DESIGN.md：冻结的逐变体权重/开关与12折样本/训练步数表；STORAGE_CALIBRATION.json：真实归档成本及维护记录。",
              "- 新完成run的best.pt/last.pt/train_log.jsonl无损存入同目录checkpoints_and_training_log.zip；archive.json记录逐文件SHA256和恢复命令。逐字节hash和ZIP CRC验证后才移除这三个新run原件；历史产物不改动。",
              "", "在项目根目录重新运行（自动跳过已完成，失败项重试；训练中断按最近保存epoch续跑）：", "", "```powershell",
              ".venv/Scripts/python.exe -u scripts/run_cirm_campaign.py --execute",
              ".venv/Scripts/python.exe scripts/run_cirm_campaign.py --report-only",
              '.venv/Scripts/python.exe scripts/run_cirm_campaign.py --restore-run "<ALL_RUNS.csv中的run_dir>"',
              "```", "", "可双击根目录 START_CIRM_FULL.cmd 打开可见PowerShell。窗口与训练独立于聊天会话；运行时临时阻止自动系统休眠，退出后恢复。关机、重启、关闭终端或手动休眠仍会中断。需要在本项完成后暂停时，在报告目录创建PAUSE_AFTER_CURRENT文件；删除该文件后重新启动续跑。",
              "", "## 阻塞与失败", ""]
    if error:lines += ["```text",error,"```"]
    if failures:
        for f in failures:lines += [f"### {f['job_id']}","```text",f['error'],"```"]
    elif not error:lines.append("当前没有已记录的运行失败。未完成项仍按队列状态显示，不计为通过。")
    if (folder / 'FINAL_ACCEPTANCE_AUDIT.json').exists():
        audit = read_json(folder / 'FINAL_ACCEPTANCE_AUDIT.json')
        lines += ["", "## 完成后产物核查", "", f"核查时间UTC：{audit['checked_utc']}；通过：{audit['passed']}；306项的独立重载证据、真实encoder检查、参数更新、目标预测数量、协议冻结身份及全部归档SHA256已逐项检查，聚合均值独立复算。证据：FINAL_ACCEPTANCE_AUDIT.json；命令：powershell -NoProfile -ExecutionPolicy Bypass -File scripts/audit_cirm_completion.ps1。归档成员解压CRC沿用原运行时验证，本次重新读取完整归档计算SHA256，不重复GPU训练或重载。结果解读见FINAL_REVIEW.md。"]
    (folder / "EXPERIMENT_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    # Preserve all previous STATUS content beneath a replaceable campaign block.
    start="<!-- CIRM_CAMPAIGN_STATUS_START -->"; end="<!-- CIRM_CAMPAIGN_STATUS_END -->"
    status_path=ROOT/'STATUS.md'; old=status_path.read_text(encoding='utf-8')
    if start in old:
        a=old.index(start); b=old.index(end,a)+len(end); old=(old[:a]+old[b:]).lstrip()
    block=f"{start}\n# CIRM-FND 正式实验：{state}\n\n更新 {progress['updated_utc']}；完成 {len(records)}/306（主模型 {main_done}/36，新增消融/对照 {len(records)-main_done}/270），失败 {len(failures)}。当前项：{current or '见本地窗口及progress.json'}。\n\n用户已明确授权完整模型＋全部消融。全部配置已在目标评价前冻结；真实CUDA检查、14份协议审计及13项相关测试通过。运行于独立可见PowerShell，额度/对话结束不影响进程。\n\n报告与逐项证据：reports/cirm_full_20261109/EXPERIMENT_REPORT.md、RUN_STATUS.csv、commands.jsonl。当前尚未完成的实验不能写成full_run_completed。续跑：START_CIRM_FULL.cmd。\n{end}\n\n"
    temp=status_path.with_suffix('.md.tmp');temp.write_text(block+old,encoding='utf-8');temp.replace(status_path)
    return progress


if __name__ == '__main__':
    build_report(ROOT/'reports/cirm_full_20261109')
