# Issue #3 最终执行回传

[Codex 执行回传] Issue #3 / task_revision 1 / attempt_id issue-3。

**固定计算、检查、结果分析和本地全版本归档已完成；远程交付状态由本轮 delivery.md、远端读回凭证及 Issue 最终回执共同确认。** 本报告不预写自己的提交 SHA。任务完成不表示候选机制在两折都成立，也不表示默认模型晋升。

整理时间：2026-11-18T08:56:31.788970+08:00。有限流程于 **2026-11-18T02:27:47.8389758+08:00** 正常结束，exec 会话实际回收 exit_code=0。结果汇总证据时间 2026-11-18T08:48:14.976722+08:00；进程观察时间 2026-11-18T08:48:14.976722+08:00，没有本任务或旧队列的活动 Python 训练进程。夜间离线快照和阶段提交作为历史保留，不替代此次终态。

## 一、实际完成范围

四个方法实现 → 41 项相关 CPU/梯度用例 → 8 项真实源域 smoke（各 20 步）→ 固定 8 项训练 → 8 个 source-selected best 的机制诊断 → 锁定目标评价集合 → 8 项一次性目标评价 → 三份真实结果审计 → 分析、图表和全部方法归档，均完成。CPU 41 项为实际历史记录，今晨没有冒称重测。另有报告层合成检查，其范围不等同模型梯度或真实数据验证。

正式矩阵按中文 A/B/C/D、英文 A/B/C/D 顺序完成，train/split seed 均 2021；84 个实际完成 epoch、28270 次正式优化器更新。每项仅 1 次正式 invocation，retry_id=0，无 OOM 降额、恢复、隐藏重训或额外 seed/折/基线。早停均因连续 5 轮无改善，不是预算触顶。最初旧任务占用时按规则 waiting_for_resource；用户自行停止旧任务后才使用 GPU，Codex 没有终止旧任务，也未重启旧基线。

实际驱动为 `scripts/run_issue3_console.ps1`，18 条阶段命令均 exit 0；完整命令与 run_id 在每个 `reports/issue-3/<run_id>/run_manifest.json` 的 command 字段和 `reports/issue-3/console/20261117_123835.jsonl`。Python 为 `D:/course_files/mentor_group/graduate_paper/experiments/.venv/Scripts/python.exe`，工作目录为 `D:/course_files/mentor_group/graduate_paper/cirm-issue-3`。固定入口示例（历史执行说明，不是重跑指令）：

```text
python -m cirm_attempts.runner train --asset-root D:/course_files/mentor_group/graduate_paper/experiments --run-root D:/course_files/mentor_group/graduate_paper/cirm-issue-3/outputs/issue-3 --run-id <已登记run_id>
python -m cirm_attempts.runner diagnose ...
python -m cirm_attempts.runner lock-target ...
python -m cirm_attempts.runner evaluate-target ...
```

32 个闭合 GPU 阶段会话：smoke 189.4277 秒、train 48623.2812 秒、diagnose 534.9488 秒、evaluate-target 528.9516 秒，合计 **49876.6092 秒 = 13.8546 / 48 小时**，ledger.active=null。会话墙钟含阶段内 CPU 拟合/验证/IO，属于保守预算口径，不是 GPU kernel 时间。46 小时优化器停线、48 小时硬上限均未触发。最终新增资产/磁盘可用量见 `final_resource_status.json`，20 GiB / 25 GiB 加保存余量规则不变。

未执行的范围内计算：无。运行失败：无。英文B移除专家4、英文D移除专家2因至少一条样本的剩余门控质量过小而合法不可评估；其余110干预和80专家对相关/Jaccard都有结果。两项不可评估与59个线性探针收敛警告均保留，未填零或追加拟合。未执行的新增研究：更多 seed/折、其他基线、CF/语义能力测试、校准与新模型，均未获本轮授权，也不是本轮验收缺项。

## 二、执行与输入身份

- base_commit：`c483208d46bef1f2e6d46e8f4fa29020b446d766`。
- 架构 implementation_revision 1 / 初始 CPU 与 smoke 源快照：`24a074827142b07f5736f021a8289a01406a12d6`。
- 正式训练、诊断和目标 evaluation 的 **execution_code_ref：`c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`**。后续报告/图表提交不是新的执行身份。
- 任务分支 `codex/issue-3-dual-conditional`，独立 worktree 如上；原工作树 HEAD 保持 `8836eefd9281549959631e5bf00fa53b2bb71124`。
- 实际导入本 worktree 的 `cirm_attempts/`、四 variant 和 `reports/dual_domain_20261112/runtime_source` 封存公共组件，不导入可变旧运行代码。33 源码、8 配置、固定 probe protocol 的原始 Git 字节与 c6 全部匹配；含 LF/CRLF，不能归一化后声称原始源码哈希匹配。
- 完整配置、环境、encoder/tokenizer 来源及哈希、划分/输入身份、初始化与采样顺序见 `run_plan.json`、`initialization_manifest.json`、`environment.json`、`environment_packages.json`、8 份 manifest/config。28 项旧 split/encoder 哈希匹配。原文与预训练权重只读引用旧资产根，不上传。

A=`cirm_mask_uncond_v1`，B=`cirm_dual_uncond_v1`，C=`cirm_mask_cond_v1`，D=`cirm_dual_cond_v1`；parent 与谱系见 registry 和各 METHOD。A 为简化 disentangled_moe 对照，并非历史 full CIRM。五专家仍以域无关推理能力为设计目标，未重新定义成领域专家。

共同协议：B32、h768、encoder 微调、全文独立不重叠窗口（不是无限全局注意力）、BF16 encoder / FP32 下游、固定阈值 0.5、最多 20 epoch / patience 5。主预测仅接收 hidden/mask，不接收真实 y/d；真实 y 用于训练监督、C/D辅助头的条件选择及离线诊断，不进入真假主链推理。CF、donor、alpha、route/pred consistency 和 specialization 不执行。两映射使用独立 Linear768→768+ReLU，bias=0；B/D 比 mask 净多 **1082623** 个参数，容量混杂如实保留。无条件/条件版本都执行两套克隆第一仿射、同参数容器及顺序，仅选择方式不同，不声称梯度张量数不同。

初始化/采样配对和重置 RNG 已核验，但没有逐 bit CUDA 轨迹保证。`numerical_trajectory_audit.json` 与 `paired_warmup_trajectory_audit.json` 记录四对首轮零辅助损失期的数值分歧；英文 A/C、B/D 首步 preclip 梯度范数在首个 optimizer step 之前已有微小差值。不能归因于首个优化器更新、特定 CUDA 算子或解释为训练 seed 方差；其成因尚未定位。所选 best 的末次更新系数英文 A=0.5，其余=1；并非全程恒定系数/累计作用量。中文 A 也直到第3轮最后一次更新才达1。

今晨独立 CPU 只读核验：source 8×20 条检查通过，diagnostics 444 槽位/112 干预行/80 专家对核验通过，target 8/8 保存预测重算与原划分身份通过，执行/资产审计 294/294 通过，79 保护项和旧 HEAD 通过。八 best 重载预测最大绝对差均为0。未做新的模型前向或探针拟合。h16 详细梯度用替代 encoder，h768 初始化/容量/短前向的历史测试边界保留于 validation_summary，真实窗口路径由8项smoke覆盖。

## 三、结果与解释

### 四格任务结果

best 只由源验证域等权 Macro-F1 最大、再 BCE 更低、再更早选定。源整体 Macro-F1 由合并混淆计数计算，不是各域 F1 的样本权重均值。源验证中文1592条、英文4075条；英文 politifact 只有124条，却在域等权主指标中占一半。不能混淆整体与域等权的改善。

| 折 / 格 | 源域等权 F1 % | 源整体 F1 % | 源 BCE | best 轮 / 步 | 实际轮 / 更新 | 训练会话秒 | 峰值 allocated GiB |
|---|---|---|---|---|---|---|---|
| weibo21 / A | 90.1426 | 91.3588 | 0.370165 | 3 / 600 | 8 / 1600 | 515.87 | 2.7543 |
| weibo21 / B | 91.8164 | 92.2439 | 0.667237 | 6 / 1200 | 11 / 2200 | 698.98 | 2.7706 |
| weibo21 / C | 91.4466 | 92.7108 | 0.439358 | 10 / 2000 | 15 / 3000 | 930.73 | 2.7574 |
| weibo21 / D | 90.7223 | 92.4459 | 0.553137 | 8 / 1600 | 13 / 2600 | 829.36 | 2.7706 |
| en3 / A | 81.9542 | 82.0092 | 0.306584 | 2 / 1020 | 7 / 3570 | 8200.82 | 4.8175 |
| en3 / B | 83.2126 | 82.9759 | 0.383241 | 6 / 3060 | 11 / 5610 | 13013.72 | 5.0542 |
| en3 / C | 84.2267 | 81.0666 | 0.385296 | 4 / 2040 | 9 / 4590 | 10749.64 | 4.8175 |
| en3 / D | 84.3715 | 82.2021 | 0.377022 | 5 / 2550 | 10 / 5100 | 13684.15 | 5.0542 |

上表训练时间包含训练 CPU、验证与检查点 IO。token 与吞吐定义、全部损失/学习曲线和实际更新记录见 paired_results、normalized_results 及逐 run 日志。best epoch/step 与实际总训练量明确分开；live.json 只代表最后记录批次。

以下为固定一次统一目标评价，中文 disasters N749、英文 covid N5968，两个目标此前已在旧研究中观察，均为探索性结果。

| 折 / 格 | N | Macro-F1 % | AUROC % | Accuracy % | 真新闻误报 % | 假新闻召回 % | 预测为假 % |
|---|---|---|---|---|---|---|---|
| weibo21 / A | 749 | 78.9898 | 92.1451 | 82.7770 | 16.1111 | 82.4253 | 66.4887 |
| weibo21 / B | 749 | 83.1561 | 88.5296 | 87.5834 | 24.4444 | 91.3884 | 75.3004 |
| weibo21 / C | 749 | 80.5816 | 90.5956 | 84.5127 | 17.7778 | 85.2373 | 69.0254 |
| weibo21 / D | 749 | 82.5496 | 92.6958 | 86.3818 | 17.7778 | 87.6977 | 70.8945 |
| en3 / A | 5968 | 67.4389 | 80.9605 | 72.9893 | 27.8001 | 75.9839 | 37.8519 |
| en3 / B | 5968 | 67.6577 | 81.3924 | 81.0824 | 8.0669 | 39.9197 | 14.7118 |
| en3 / C | 5968 | 65.4572 | 76.9308 | 70.4591 | 31.4419 | 77.6707 | 41.0858 |
| en3 / D | 5968 | 68.8431 | 78.5028 | 77.4296 | 17.9123 | 59.7590 | 26.6421 |

中文 B 的目标 F1 最高，D 的 AUROC 最高；D 相对 A 的目标 F1 +3.5597pp，但相对 B −0.6066pp。英文 D 的目标 F1 最高，相对 A +1.4042pp，但 AUROC −2.4576pp，真假召回/误报取舍改变；B 的 Accuracy/AUROC 更高而 fake recall 更低。英文 C 源域等权分数上升、目标 F1 比 A 下降1.9817pp，保留负结果，不宣称条件化普遍改善。

预设配对效应（单 seed 点差；交互为 D−B−C+A）：

| 折 | 对比 | 源域等权 F1 Δpp | 目标 F1 Δpp | 目标 AUROC Δpp |
|---|---|---|---|---|
| weibo21 | B-A | +1.6739 | +4.1663 | -3.6155 |
| weibo21 | C-A | +1.3040 | +1.5918 | -1.5495 |
| weibo21 | D-B | -1.0942 | -0.6066 | +4.1662 |
| weibo21 | D-C | -0.7243 | +1.9679 | +2.1002 |
| weibo21 | interaction_D-B-C+A | -2.3982 | -2.1984 | +5.7157 |
| en3 | B-A | +1.2583 | +0.2188 | +0.4319 |
| en3 | C-A | +2.2725 | -1.9817 | -4.0296 |
| en3 | D-B | +1.1589 | +1.1854 | -2.8896 |
| en3 | D-C | +0.1448 | +3.3859 | +1.5720 |
| en3 | interaction_D-B-C+A | -1.1135 | +3.1671 | +1.1400 |

全指标效应在 `four_cell_contrasts.csv`，不能把中文、英文合并成总提升，不作跨 seed SD 或显著性声明。

### 最佳权重机制诊断

所有17种表示、3种条件的408个线性槽位，以及 c/e_concat/z 在 A/D 两折的36个固定 MLP 槽位全部完成（444 ok）。每个槽位只拟合一次，无搜索。source_train 按(d,y)最多128条拟合/调参划分，source_val全量最终测量；source_val已经参与CIRM选模，不能称独立确认。**59个中文线性槽位均达到200次预设上限并有收敛警告**（A20/B9/C24/D6；是同59项的两种标志，不是118次失败）；MLP无该警告，不重拟合。

冻结判据是 e_concat **或** z 的按真实y0/y1等权平均条件域BA至少下降3pp、源域等权任务F1下降不超过1pp、相应固定MLP方向相容，并且A高于chance+3pp；保留OR筛选性质和全表示结果。

| 折 | D−A源任务F1 pp | e_concat BA降低 pp：线性 / MLP | z BA降低 pp：线性 / MLP | 冻结判定 |
|---|---:|---:|---:|---|
| Weibo21 disasters | +0.579704 | −35.042698 / −36.123221 | −41.263906 / −46.263524 | not_supported |
| En3 covid | +2.417297 | +8.677005 / +5.574469 | +7.817297 / +12.783558 | exploratory_support |

这里“降低”为A−D，中文负号表示D可读域信息明显更多。两个核心表示的A都不在近机会范围。完整逐类别值、17表示方向、路由、14种×8项=112行专家干预/80专家对、合法未定义项及正式source指标与诊断缓存指标的差异，详见 **`reports/issue-3/mechanism_result_analysis.md`**、`probe_results.csv`、`expert_diagnostics.csv`、`expert_pairs.csv` 和逐run diagnostics。报告不以诊断缓存分数替换正式选模成绩。

英文D的 mean_gate[2]=0.9999673963、top1全部为expert2，single2预测与actual完全相同；等权混合源域F1只有26.137585%。英文B类似集中于expert4。**英文域探针下降的支持不能延伸为五专家形成有效互补、语义推理能力或普遍域不变性。** oracle使用真实标签，仅是诊断上界，不能替代正式部署成绩。低probe分数也不是独立性证明。

解释性假设（未证实）：容量、优化轨迹、早停及辅助项暴露差异都可能影响性能；英文路由集中可能使多个专家不足以承担有效组合。数值初始分歧与具体路由成因尚待新协议，不能由本轮单seed相关关系确定。下一优先问题是解释现有路由集中/源聚合差异、再预先决定独立确认方案；本轮不自动重训、扩seed或改loss。

科学图表为 `reports/issue-3/figures/task_macro_f1.(png|pdf)` 和 `conditional_domain_probes.(png|pdf)`；输入/输出hash、独立CPU绘图环境与人工视觉核对分别见plot_manifest、plot_environment、visual_review。没有虚构误差条。

## 四、归档与默认项

四种结构与所有负结果均保留在 `CIRM-FND/variants/<variant_id>/`、`registry.yaml` 及8份manifest。全部best在本独立worktree的 `outputs/issue-3/<run_id>/best.pt`，状态 **retained_local / backed_up=false**。GitHub不含权重、缓存、原始新闻或预训练资产；“可重新训练”不替代实际权重保留状态。

| run_id | best SHA-256 |
|---|---|
| issue-3_weibo21_disasters_A_s2021_r01 | `c7b4ff9cab2e1212910fca42c00f6a642fa22973486fe0df964282dbdd150cab` |
| issue-3_weibo21_disasters_B_s2021_r01 | `d213b7ea4f3ec2da8cd52b40c2f88f75d1fdfa1a4bfdf7fb52e66f145ac58c7e` |
| issue-3_weibo21_disasters_C_s2021_r01 | `56de6aa0aede18a4940ff5a66cc4b0b393e7930d19fad5787b2c5691db9514d4` |
| issue-3_weibo21_disasters_D_s2021_r01 | `6728a3570b61b6f064f780f93d95bf99ed4270c33571087dc59fef2698a2fab3` |
| issue-3_en3_covid_A_s2021_r01 | `6663d0d55aebc2c50ef0e5a71406ea9de3beedc486610167c9135f39baedbfe2` |
| issue-3_en3_covid_B_s2021_r01 | `65c96ed9a934234d7d4f3379a620f16885a4eef11110b590232f6c84b575673b` |
| issue-3_en3_covid_C_s2021_r01 | `f8d515e277f94e48cf7f5b351c3f7739d14b16effac6270db60dbd5a23248847` |
| issue-3_en3_covid_D_s2021_r01 | `2867171d71111bd1d4db47630132baa2de1d5a1c8b8e267f63cde3c456228ca4` |

8个best合计3813867592字节；16个表示缓存合计534727826字节；初始化/采样4件56570506字节均保留并校验。8个本轮last/optimizer仅在对应best重载核验后按预声明策略清理，当前无活动训练需要恢复。manifest保留准备期checkpoint_status=not_created这一旧字段；其历史字段不代表现在资产缺失，实际存在/hash见asset_status和final_execution_audit。

架构标签 `arch/cirm_mask_uncond_v1-r1`、`arch/cirm_dual_uncond_v1-r1`、`arch/cirm_mask_cond_v1-r1`、`arch/cirm_dual_cond_v1-r1` 全部保持24a提交；项目约定不移动，未声称平台受保护。最终远端再次核验见交付凭证。旧 proposed_v1、champion.yaml、旧默认入口、原训练工作树/终端/队列/旧best都保留；用户先前停止旧任务不由本轮重启。

本地归档验收通过，代码可审查、8best可本地加载，分享边界保留。远端代码/轻量证据归档由下一节交付记录核验，**权重未备份至远端**。不合并PR、不晋升默认模型。exploratory_selection=true；单训练seed、旧目标已观察、源验证重复使用、容量与数值轨迹差异，均未满足独立确认条件。

## 五、验收与远程交付

| Issue验收项 | 证据与状态 |
|---|---|
| 规则/授权/base/隔离/旧任务保护 | takeover、冻结契约、远端接手回执、preservation_check，完成 |
| 四格/损失/CF关闭/初始化/源码配对 | METHOD、实现/梯度检查、初始化、execution_ref_byte_audit、final_execution_audit，完成 |
| CPU/真实smoke/固定8项/预算恢复 | validation_summary、8份manifest、32session ledger，完成 |
| source-only选模与统一一次目标评价 | source_result_audit、target_evaluation_lock、target_result_audit，完成 |
| best独立条件probe/任务保留/专家诊断 | 444probe、112干预、80专家对和diagnostics_result_audit，完成；59警告保留 |
| 实现/机制/性能边界与负结果 | 本报告、完整机制分析、四格效应CSV，完成 |
| 全版本/权重/旧方法/默认状态 | registry、asset_status、final_execution_audit，完成；未改变默认 |
| PR推送、逐项远端读回、Issue最终回执 | [PR #4](https://github.com/MrLi258/CIRM-FND/pull/4)，准确snapshot/delivery SHA及验证状态写入delivery.md和最终回执 |

evidence_snapshot_commit、delivery_commit 不在本文件中自引用：推送本最终证据快照后由 `delivery.md` 和 `remote_readback_final_evidence.json` 记录前者，后续交付提交及Issue/PR读回记在最终回执。此前阶段已发布，但不能拿旧阶段SHA冒充本次终态。远端仍需读取该指定提交中的 `docs/research_handoff/HANDOFF_CURRENT.md`、本response、完整机制分析、三份结果审计、final_execution_audit、registry、8份manifest/target_result和其预测/诊断文件。完整路径列表与Git blob SHA对照在远端凭证中。

下一次接手：先按最终Issue回执固定SHA读HANDOFF_CURRENT及本报告；本轮计算已完成，不再运行smoke/train/diagnose/evaluate-target。若进行研究评审，按RESULT_TEMPLATE保存实际审阅SHA与证据路径，建议仍为proposed；合并、默认晋升和新实验等待用户决定。
