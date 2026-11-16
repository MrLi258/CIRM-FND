"""Build a self-contained, read-only research handoff from audited metrics."""
import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def pct(x):
    return f"{100*x:.2f}"

def signed(x):
    return f"{x:+.2f}" if abs(x) >= .005 else "≈0.00"

def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

m = read(OUT / "metrics.json")
d = read(OUT / "diagnostic_summary.json")
audit = read(OUT / "implementation_audit.json")
ds = {"weibo21": "Weibo21", "en3": "En-3"}
target = dict(disasters="灾难", education="教育", entertainment="娱乐", finance="财经",
              health="健康", military="军事", politics="政治", science="科技", society="社会",
              covid="COVID", gossipcop="GossipCop", politifact="PolitiFact", seen="已知域")
variant_order = ["full", "plain_moe", "disentangled_moe", "prediction_consistency",
                 "routing_consistency", "no_domain_adversary", "no_domain_supervision",
                 "route_only_consistency", "unmasked_expert_input", "unmasked_router_input"]
model_names = {"bigru": "BiGRU", "dear": "DEAR", "eann_text": "EANN-Text", "erm": "ERM",
               "groupdro": "GroupDRO", "mermaid": "MERMAID", "plain_moe": "PlainMoE",
               "textcnn": "TextCNN", "vrex": "VREx"}

rows = []
for key, x in m["frozen_full_three_seeds"].items():
    name, protocol = key.split("/")
    mt = x["metrics"]
    rows.append([ds[name], "已知域" if protocol == "upstream_seen_domain" else "LODO",
                 x["n_runs"], pct(mt["macro_f1"]["mean"]) + " ± " + pct(mt["macro_f1"]["sample_sd_of_seed_means"]),
                 pct(mt["accuracy"]["mean"]), pct(mt["auroc"]["mean"]) if "auroc" in mt else "—"])
frozen = table(["数据", "协议", "运行数", "Macro-F1 ± SD", "Accuracy", "AUROC"], rows)
rows = []
for key in ("weibo21/weibo21_lodo_v1", "en3/en3_m3fend_lodo_v1"):
    x = m["frozen_full_three_seeds"][key]
    mat = x["archived_group"]["domain_seed_matrix"]
    for domain in mat["2021"]:
        rows.append([ds[key.split("/")[0]], target[domain],
                     *[pct(mat[str(seed)][domain]) for seed in (2021, 2022, 2023)],
                     pct(x["fold_or_domain"][domain]["macro_f1"])])
frozen += "\n\n完整模型旧版 LODO 逐域 Macro-F1：\n\n" + table(
    ["数据", "目标域", "seed2021", "seed2022", "seed2023", "三seed均值"], rows)

pair_rows, fold_rows = [], []
for key, x in m["same_seed_full_pairs"].items():
    name, protocol = key.split("/")
    label = "已知域" if protocol == "upstream_seen_domain" else "LODO"
    ac, f1 = x["metrics"]["accuracy"], x["metrics"]["macro_f1"]
    pair_rows.append([ds[name], label, x["n_folds"],
                      pct(ac["frozen_seed2021"]) + " → " + pct(ac["finetune_seed2021"]),
                      pct(f1["frozen_seed2021"]) + " → " + pct(f1["finetune_seed2021"]),
                      signed(f1["delta_pp"]), "/".join(map(str, x["batches"]))])
    for r in x["records"]:
        old = r["paired_changes"][0]
        fold_rows.append([ds[name], target[r["target"]], r["metrics"]["n"],
                          r["batch_size"], pct(old["frozen_macro_f1"]),
                          pct(r["metrics"]["macro_f1"]), signed(old["macro_f1_pp"])])
paired = table(["数据", "协议", "折数", "Accuracy 旧→新", "Macro-F1 旧→新", "F1差值", "新版batch"], pair_rows)
folds = table(["数据", "目标／协议", "测试n", "新版batch", "旧F1 seed2021", "新F1 seed2021", "差值"], fold_rows)
extra_path = ROOT / "outputs/finetune_fulltext_v1/001_weibo21_cirm_fnd_disasters_2022/result.json"
if extra_path.exists():
    extra = read(extra_path)
    old = m["frozen_full_three_seeds"]["weibo21/weibo21_lodo_v1"]["archived_group"]["domain_seed_matrix"]["2022"]["disasters"]
    new = extra["target_metrics"]["macro_f1"]
    folds += (f"\n\n另有一个已完成的补充运行：中文灾难折seed2022，旧版F1={pct(old)}，"
              f"微调全文B32为{pct(new)}，变化{signed(100*(new-old))}个百分点。"
              "它单独保留，不混入统一seed2021主表，也不能据单折补跑估计新版整体种子方差。")

oldab = m["frozen_weibo21_lodo_ablation_and_plainmoe_three_seeds"]
newab = m["finetune_weibo21_lodo_ablations"]
rows, effects = [], []
for variant in variant_order:
    old = oldab[variant]["metrics"]["macro_f1"]
    new = newab.get(variant)
    if new:
        n9 = pct(new["all_9_folds"]["metrics"]["macro_f1"]["mean"])
        n7 = pct(new["matched_B256_7_folds"]["metrics"]["macro_f1"]["mean"])
    else:
        baseline = next(r for r in m["baseline_snapshot"]["complete_groups"] if r["model"] == "plain_moe")
        n9, n7 = pct(baseline["mean_macro_f1"]) + "（B32）", "无同B256对照"
    display = "no_specialization / routing_consistency" if variant == "routing_consistency" else variant
    rows.append([display, pct(old["mean"])+" ± "+pct(old["sample_sd_of_seed_means"]), n9, n7])
    if variant != "full" and new:
        delta = oldab[variant]["full_minus_variant_delta_pp"]["macro_f1"]
        nd = new["full_minus_variant_matched_B256_delta_pp"]["macro_f1"]
        effects.append([display, signed(delta["mean"]) + " ± " + f'{delta["sample_sd_of_seed_means"]:.2f}',
                        signed(nd["mean"]), f'{nd["full_wins"]}/7'])
ablation = table(["配置", "旧三seed九折 F1 ± SD", "新seed2021九折 F1", "新同B256七折 F1"], rows)
effects = ("差值=full−对应配置，正数表示full更高。disentangled_moe、prediction_consistency和"
           "no_domain_supervision与full存在多个损失开关差异，不能分别归因为某一个损失的贡献。\n\n" +
           table(["对照配置", "旧九折三seed差值 ± seed差值SD", "新B256七折差值", "新full胜出折数"], effects))

rows = []
for r in m["baseline_snapshot"]["complete_groups"]:
    rows.append([model_names.get(r["model"], r["model"]), ds[r["dataset"]],
                 f'{r["n_completed_folds"]}/{r["n_expected_folds"]}',
                 "/".join(map(str,r["batches"])), pct(r["mean_frozen_macro_f1"]),
                 pct(r["mean_accuracy"]), pct(r["mean_macro_f1"])])
base = m["baseline_snapshot"]
baseline = (f'汇总快照：seed2021队列{base["total_seed2021_completed"]}/{base["total_seed2021_expected"]}项完成；'
            "CIRM完整模型14项、唯一消融72项全部完成。以下基线均为中文LODO完整九折；英文和已知域基线组尚未完整。\n\n" +
            table(["模型", "数据", "完成折数", "新版batch集合", "旧seed2021 F1", "新版Accuracy", "新版F1"], rows))

rows = []
for name in ("weibo21", "en3"):
    r = d["frozen_source_validation"]["seed2021"][name+"_seed2021"]["best_checkpoint_source_validation_existing_heads"]
    s = r["statistics"]
    rows.append(["冻结版 "+ds[name]+f' {r["n_folds"]}折完整源验证',
                 pct(s["specific_domain_macro_accuracy"]["mean"]),
                 pct(s["invariant_domain_macro_accuracy"]["mean"]), pct(r["random_balanced_accuracy"])])
for r in d["fulltext_best_source_validation_samples"]["runs"]:
    s = r["best_checkpoint_subset_statistics"]
    rows.append(["微调版 "+ds[r["dataset"]]+" "+target[r["target"]]+"折64条源验证",
                 pct(s["domain_head_macro_accuracy"]["specific"]),
                 pct(s["domain_head_macro_accuracy"]["invariant"]),
                 pct(s["domain_head_uniform_reference"])])
probe = table(["检查范围", "u领域识别准确率（%）", "c领域识别准确率（%）", "随机参考（%）"], rows)
rows = []
for r in d["fulltext_best_source_validation_samples"]["runs"]:
    x = r["counterfactual_replay"]["means"]
    rows.append([ds[r["dataset"]]+" "+target[r["target"]]+"折", pct(x["perturb_relative"])+"%",
                 f'{x["route"]:.3e}', f'{x["prediction"]:.3e}',
                 f'{x["prediction_delta"]*100:.3f}个百分点', pct(x["donor_ratio"])+"%"])
cf = table(["最佳模型抽样", "特征相对扰动", "路由JS", "预测JS", "预测概率平均绝对变化", "有效donor"], rows)
rows = []
for r in d["en3_seed2021_paired_predictions"]:
    if r["protocol"] == "upstream_seen_domain":
        continue
    old, new = r["target_test"]["frozen"], r["target_test"]["fulltext"]
    source = r["source_val"]["fold_domain_equal_macro_f1"]
    pair = lambda field: pct(old[field])+" → "+pct(new[field])
    rows.append([target[r["target"]], pct(source["frozen"])+" → "+pct(source["fulltext"]),
                 pair("macro_f1"), pair("auroc_from_logits_float64_sigmoid"),
                 pair("false_positive_rate_real_to_fake"), pair("predicted_fake_rate")])
failure = table(["目标域", "源验证域等权F1 旧→新", "目标F1 旧→新", "目标AUROC 旧→新",
                 "真新闻误报率 旧→新", "判为假比例 旧→新"], rows)

replacements = dict(FROZEN_SUMMARY=frozen, PAIRED_SUMMARY=paired, PAIRED_FOLDS=folds,
                    ABLATION_TABLE=ablation, MATCHED_EFFECTS=effects, BASELINE_TABLE=baseline,
                    DOMAIN_PROBE_TABLE=probe, CF_TABLE=cf, ENGLISH_FAILURE_TABLE=failure)
text = (OUT/"report_template.md").read_text(encoding="utf-8")
for key, val in replacements.items():
    assert text.count("@@"+key+"@@") == 1, key
    text = text.replace("@@"+key+"@@", val)
assert not re.search(r"@@[A-Z_]+@@", text)
report_name = "CIRM-FND_架构实验与机制分析_20261116.md"
(OUT/report_name).write_text(text, encoding="utf-8")
(OUT/report_name.replace(".md",".txt")).write_text(text, encoding="utf-8")

# Export only the source necessary to review this method; no raw news or weights.
archive = "reports/dual_domain_20261112/runtime_source/"
excerpts = [
    (archive+"CIRM-FND/model.py", None),
    (archive+"CIRM-FND/loss.py", None),
    (archive+"common/modules.py", [(1,87),(150,178)]),
    (archive+"common/objectives.py", None),
    (archive+"common/metrics.py", None),
    (archive+"common/data.py", [(234,275)]),
    (archive+"common/training.py", [(80,100)]),
    ("finetune_fulltext/runtime.py", [(1,22)]),
    ("finetune_fulltext/encoding.py", None),
    ("finetune_fulltext/heads.py", [(1,27),(116,177)]),
    ("finetune_fulltext/train.py", [(30,101),(122,178),(239,256),(260,380),(381,422)]),
]
code_parts = [
    "CIRM-FND 实际执行代码摘录\n\n"
    "日期：2026-11-16。用途为代码审阅，不是可独立运行的训练包。\n"
    "下游取实际 archived runtime；微调入口取已通过campaign摘要核对的文件。\n"
    "每节包含完整原文件SHA256；正文为带原行号的摘录。省略处保留行号跨度。\n"
    "冻结版头部与新版封存头部的对应核对见 implementation_audit.json。\n"
]
source_meta = []
for name, spans in excerpts:
    path = ROOT/name
    digest = sha(path)
    expected = audit["source_resolution"]["code_review_files_and_sha256"].get(name)
    assert digest == expected, name
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    spans = spans or [(1,len(lines))]
    code_parts.append("\n"+"="*72+f"\n原文件：{name}\nSHA256：{digest}\n")
    for start,end in spans:
        end = min(end,len(lines))
        code_parts.append(f"\n原行号 {start}–{end}\n")
        code_parts.extend(f"{i}: {lines[i-1]}\n" for i in range(start,end+1))
    source_meta.append(dict(path=name,sha256=digest,excerpts=spans))
# Preserve minimal direct evidence of actual frozen and seen settings.
config_files=[
    "reports/cirm_full_20261109/configs/000_weibo21_cirm_fnd_disasters_2021.yaml",
    "reports/cirm_seen_20261113/configs/seen_weibo21_cirm_fnd_seen_2021.yaml",
    "reports/finetune_fulltext_20261113/configs/seen_en3_cirm_fnd_seen_2021.yaml",
]
for name in config_files:
    path=ROOT/name
    lines=path.read_text(encoding="utf-8-sig").splitlines()
    code_parts.append("\n"+"="*72+f"\n实际配置：{name}\nSHA256：{sha(path)}\n")
    code_parts.extend(f"{i}: {line}\n" for i,line in enumerate(lines,1))
    source_meta.append(dict(path=name,sha256=sha(path),excerpts=[(1,len(lines))]))
old_zip=ROOT/"reports/code/6cd2899567ab780fb4d3534790ab5999babaf87077403879cf00ded55827456f.zip"
assert sha(old_zip)==audit["source_resolution"]["old_lodo_source_zip_file_sha256"]
with zipfile.ZipFile(old_zip) as z:
    for member,spans in (("common/data.py",[(75,140)]),("common/modules.py",[(87,145)])):
        blob=z.read(member)
        lines=blob.decode("utf-8-sig").splitlines()
        digest=hashlib.sha256(blob).hexdigest()
        ref=old_zip.relative_to(ROOT).as_posix()+"::"+member
        code_parts.append("\n"+"="*72+f"\n旧LODO封存源码：{ref}\n成员SHA256：{digest}\n")
        for start,end in spans:
            end=min(end,len(lines))
            code_parts.extend(f"{i}: {lines[i-1]}\n" for i in range(start,end+1))
        source_meta.append(dict(path=ref,sha256=digest,excerpts=spans))
code_name="CIRM-FND_代码摘录_20261116.txt"
(OUT/code_name).write_text("".join(code_parts),encoding="utf-8")
for name in ("ft_source_sample_probe.json","probe_ft_source_sample.py","frozen_diagnostics.json","ft_diagnostics.json"):
    shutil.copy2(ROOT/"output/module_audit_20261116"/name,OUT/name)

deliverables=[report_name,report_name.replace(".md",".txt"),code_name,
              "metrics.json","diagnostic_summary.json","implementation_audit.json",
              "ft_source_sample_probe.json","probe_ft_source_sample.py",
              "frozen_diagnostics.json","ft_diagnostics.json",
              "build_metrics.py","build_diagnostic_summary.py","build_report.py","report_template.md"]
manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),
              purpose="Offline review handoff. Contains no model weights or original news text.",
              main_report=report_name,code_excerpt=code_name,
              original_source_excerpts=source_meta,
              files=[dict(name=name,bytes=(OUT/name).stat().st_size,sha256=sha(OUT/name)) for name in deliverables])
(OUT/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
zip_path=OUT/"CIRM-FND_完整交接材料_20261116.zip"
with zipfile.ZipFile(zip_path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for name in deliverables+["manifest.json"]:
        z.write(OUT/name,name)
with zipfile.ZipFile(zip_path) as z:
    assert z.testzip() is None
assert text.count("~~~") % 2 == 0
assert text.count("$$") % 2 == 0
print(json.dumps(dict(report=report_name,report_chars=len(text),report_lines=len(text.splitlines()),
                      code_chars=len("".join(code_parts)),zip_bytes=zip_path.stat().st_size,
                      tables=sum(line.startswith("|---") or line.startswith("| ---") for line in text.splitlines()),
                      unresolved_placeholders=False),ensure_ascii=False))
