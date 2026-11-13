# CIRM-FND 完整实验报告

更新：2026-11-09T22:20:50.422145+00:00；状态：`completed`；完成 **306/306**，失败 0。

## 实验范围与预注册

用户已授权完整模型＋全部消融与对照。中文 Weibo21 九个目标域×三个训练种子=27次，英文 En-3 三目标域×三个种子=9次；中文九项非full CIRM消融与PlainMoE各27次，共270次。完整模型中文27次同时作为消融full行，不重复训练。共306个作业ID，但只有279个不同训练配置组合：routing_consistency与no_specialization是同一配置的两个名称，重复27个domain×seed。原始结果全部保留，两个别名不视为独立机制证据或额外种子。见QUEUE_CONTENTS_AUDIT.md。

代码基线 `837a00e60626fe7838a96d45fedc279fb6e63ce7`；训练源文件hash `6cd2899567ab780fb4d3534790ab5999babaf87077403879cf00ded55827456f`；完整队列hash `ef86ea3125106a288e7523c2e10532741c46589f60cfcda411e14fb59d586271`。所有306份配置在首个目标评价前冻结，搜索预算为0，不根据目标成绩改参。

## 数据、协议与模型

Weibo21公开处理快照经DG去重后8713条；M3FEND released En-3 processed snapshot经DG处理后26341条。标签0=real、1=fake；语义和14份split通过既有证据及本次审计。中文是主题领域泛化，英文同时含来源差异，不等同事件严格隔离。每折目标域全部留作最终测试，其余域按domain×label约80/20划分源训练/验证；split_seed=2021。训练种子2021/2022/2023不改变划分。

仅新闻正文输入。真实中文hfl/chinese-roberta-wwm-ext、英文FacebookAI/roberta-base固定快照冻结且eval，长度128；实际资产hash见pretrained/encoders.lock.json和run_manifest。mask=768→128→1；路由768→128→5；五独立TextCNN专家，窗口1/2/3/5/10，各64通道，320维融合。

训练仅使用源域；donor来自当前源训练batch、同标签不同源域。反事实整个构造停止梯度并重置padding，perturbed分支对共享参数求导。源域对抗通过GRL实现；loss初值specific=.1、adv=.1、route=1、prediction=1、specialization=.01，alpha_max=.2。逐式与草稿差异见CIRM-FND/docs/FORMULAS.md和METHOD_ALIGNMENT.md；这些机制不构成因果识别证明。

## 固定训练设置与选模

硬件local_rtx5060ti_16gb：RTX5060Ti16GB、torch2.7.1+cu128。已再次完成FP32/BF16/FP16真实CUDA优化检查；本实验仍使用已校准FP32计算与FP16 Token缓存。batch32，中文每源域4条、英文每源域16条，域内自然标签分布，独立采样器/配对/alpha RNG；无普通梯度累积。每个fold/配置先做完整三步源数据校准，随后从声明seed重新初始化。

AdamW lr=.0003、weight_decay=.01（bias和一维参数不衰减）、全局梯度裁剪1，无学习率scheduler，下游无dropout。最多20epoch，源验证连续5epoch未改善早停；第1epoch只分类，第2–3epoch线性增加辅助系数。一个epoch=ceil(source_train_n/32)个均衡采样更新，不承诺每个源样本恰好出现一次。以源域等权Macro-F1最大选best，平局选BCE更低再选更早epoch。阈值固定.5。目标域不参加训练、配对、早停或调参；仅源选模及独立reload通过后执行最终评价。

## 正式结果

下表F1/Accuracy/AUROC以百分数表示；±为先域等权、再三个seed均值的样本标准差。缺域/缺seed的行仅是临时描述，不能当完整正式结论。完整逐域×seed、两类precision/recall/F1、BCE、AUROC和路径见ALL_RUNS.csv。

| 数据 | 变体 | 完成/应有 | Macro-F1 ± SD | Accuracy | AUROC | 最差域均值 |
|---|---|---:|---:|---:|---:|---|
| en3 | full | 9/9 | 54.11 ± 0.32 | 58.25 | 68.39 | gossipcop 34.88 |
| weibo21 | disentangled_moe | 27/27 | 82.39 ± 0.17 | 84.01 | 91.29 | disasters 80.82 |
| weibo21 | full | 27/27 | 82.32 ± 0.34 | 84.14 | 91.32 | entertainment 79.74 |
| weibo21 | no_domain_adversary | 27/27 | 82.36 ± 0.30 | 84.13 | 91.21 | entertainment 79.92 |
| weibo21 | no_domain_supervision | 27/27 | 81.85 ± 0.54 | 83.71 | 91.13 | science 79.00 |
| weibo21 | no_specialization | 27/27 | 82.56 ± 0.14 | 84.27 | 91.23 | entertainment 79.96 |
| weibo21 | plain_moe | 27/27 | 81.78 ± 0.29 | 83.65 | 91.17 | entertainment 79.61 |
| weibo21 | prediction_consistency | 27/27 | 82.40 ± 0.25 | 84.10 | 91.28 | entertainment 80.21 |
| weibo21 | route_only_consistency | 27/27 | 82.35 ± 0.29 | 84.07 | 91.29 | entertainment 79.96 |
| weibo21 | routing_consistency | 27/27 | 82.56 ± 0.14 | 84.27 | 91.23 | entertainment 79.96 |
| weibo21 | unmasked_expert_input | 27/27 | 81.92 ± 0.28 | 83.67 | 91.26 | military 78.93 |
| weibo21 | unmasked_router_input | 27/27 | 81.94 ± 0.11 | 83.61 | 90.99 | entertainment 79.91 |

### 完整模型逐域×seed

| 数据 | 目标域 | seed2021 | seed2022 | seed2023 | 均值 |
|---|---|---:|---:|---:|---:|
| weibo21 | disasters | 80.84 | 78.69 | 80.92 | 80.15 |
| weibo21 | education | 86.02 | 84.10 | 84.56 | 84.89 |
| weibo21 | entertainment | 80.39 | 79.98 | 78.84 | 79.74 |
| weibo21 | finance | 81.81 | 80.79 | 80.75 | 81.12 |
| weibo21 | health | 80.98 | 82.28 | 81.37 | 81.54 |
| weibo21 | military | 82.80 | 81.06 | 82.58 | 82.14 |
| weibo21 | politics | 83.98 | 83.95 | 85.04 | 84.32 |
| weibo21 | science | 81.18 | 80.43 | 82.32 | 81.31 |
| weibo21 | society | 85.13 | 86.03 | 85.73 | 85.63 |
| en3 | covid | 75.15 | 71.81 | 74.89 | 73.95 |
| en3 | gossipcop | 35.69 | 35.77 | 33.18 | 34.88 |
| en3 | politifact | 52.47 | 54.69 | 53.32 | 53.49 |

## 消融比较与结论边界

差值=完整CIRM − 对照，单位为Macro-F1百分点。只比较相同domain/seed；完整性不足不下总体结论，不把27个域×seed当作27个独立seed。仅3个训练seed，不自动声称统计显著。

| 对照 | 配对数 | F1差值 ± seed差值SD | 正/负配对 |
|---|---:|---:|---:|
| disentangled_moe | 27/27 | -0.08 ± 0.38 | 13/14 |
| no_domain_adversary | 27/27 | -0.04 ± 0.44 | 14/12 |
| no_domain_supervision | 27/27 | 0.46 ± 0.23 | 16/11 |
| no_specialization | 27/27 | -0.24 ± 0.42 | 11/16 |
| plain_moe | 27/27 | 0.54 ± 0.60 | 19/8 |
| prediction_consistency | 27/27 | -0.09 ± 0.37 | 10/16 |
| route_only_consistency | 27/27 | -0.03 ± 0.14 | 12/15 |
| routing_consistency | 27/27 | -0.24 ± 0.42 | 11/16 |
| unmasked_expert_input | 27/27 | 0.39 ± 0.59 | 14/13 |
| unmasked_router_input | 27/27 | 0.38 ± 0.40 | 15/12 |

已完成的成对比较显示：
- 相对 `disentangled_moe`，完整模型域等权Macro-F1 低 0.08 个百分点；这是当前冻结配置的实测差异。
- 相对 `no_domain_adversary`，完整模型域等权Macro-F1 低 0.04 个百分点；这是当前冻结配置的实测差异。
- 相对 `no_domain_supervision`，完整模型域等权Macro-F1 高 0.46 个百分点；这是当前冻结配置的实测差异。
- 相对 `no_specialization`，完整模型域等权Macro-F1 低 0.24 个百分点；这是当前冻结配置的实测差异。
- 相对 `plain_moe`，完整模型域等权Macro-F1 高 0.54 个百分点；这是当前冻结配置的实测差异。
- 相对 `prediction_consistency`，完整模型域等权Macro-F1 低 0.09 个百分点；这是当前冻结配置的实测差异。
- 相对 `route_only_consistency`，完整模型域等权Macro-F1 低 0.03 个百分点；这是当前冻结配置的实测差异。
- 相对 `routing_consistency`，完整模型域等权Macro-F1 低 0.24 个百分点；这是当前冻结配置的实测差异。
- 相对 `unmasked_expert_input`，完整模型域等权Macro-F1 高 0.39 个百分点；这是当前冻结配置的实测差异。
- 相对 `unmasked_router_input`，完整模型域等权Macro-F1 高 0.38 个百分点；这是当前冻结配置的实测差异。

本campaign不包含其余基线的正式运行，故不能据此声称优于所有基线或达到SOTA。仅frozen profile、未搜索默认超参数和128-token截断；没有端到端微调、超参敏感性曲线或因果有效性验证。PlainMoE是本次唯一结构基线；已知领域MDFEND和额外输入M3FEND没有混入主表。paper_result_reproduced=false。

## 机制诊断、验证和资源

每个run保留训练损失、辅助系数、donor比例、扰动大小、mask分位数、专家平均门控与熵、梯度范数。training_diagnostics.json和原始压缩train_log.jsonl可审计；ALL_RUNS.csv给出主要均值。best/last含optimizer、RNG、真实encoder引用及身份，独立进程实际重载encoder并严格加载下游state_dict；源验证logit最大误差容差1e-6，在线/FP16缓存logit容差.01。

已完成命令累计耗时 17.90 小时（含记录的失败尝试、编码/校准/训练/独立reload/target命令）；另已记录无损归档耗时 3.45 小时。前两次DEFLATE归档未单独计时；报告生成和队列检查开销未计入。
已完成run的训练器GPU峰值reserved最大 0.482 GiB、RAM最大 2.166 GiB；这些是进程/allocator口径，非全系统占用。
独立reload最大logit差 0。训练循环均值 3.14 分钟/已完成run。当前均值推算余量约 0.0 小时，仅排期参考，各语言/域大小/消融/早停不同。
最近启动前磁盘：项目 58.86 GiB，D盘空闲 44.29 GiB，活跃.pt 2.58 GiB，Token cache 6.60 GiB。

## 产物、归档与续跑

- campaign.json及campaign.sha256：冻结队列、配置与数据hash、代码身份、授权范围。
- configs/：306份实际执行YAML；commands.jsonl：命令、返回码、日志、实际时间。
- logs/及console.log：逐run训练/目标评估与控制台日志；RUN_STATUS.csv：逐run状态和错误。
- ALL_RUNS.csv、dg_main_weibo21.csv、dg_main_en3.csv、cirm_ablations.csv：逐run指标；aggregate.json、paired_ablation_deltas.json：正确聚合与成对差值。
- 每run的resolved_config.yaml、run_manifest.json、learning_curve.jsonl、metrics*.json、predictions_*.jsonl、reload_check.json及resource_usage.json保留在run_dir。
- EXPERIMENT_DESIGN.md：冻结的逐变体权重/开关与12折样本/训练步数表；STORAGE_CALIBRATION.json：真实归档成本及维护记录。
- 新完成run的best.pt/last.pt/train_log.jsonl无损存入同目录checkpoints_and_training_log.zip；archive.json记录逐文件SHA256和恢复命令。逐字节hash和ZIP CRC验证后才移除这三个新run原件；历史产物不改动。

在项目根目录重新运行（自动跳过已完成，失败项重试；训练中断按最近保存epoch续跑）：

```powershell
.venv/Scripts/python.exe -u scripts/run_cirm_campaign.py --execute
.venv/Scripts/python.exe scripts/run_cirm_campaign.py --report-only
.venv/Scripts/python.exe scripts/run_cirm_campaign.py --restore-run "<ALL_RUNS.csv中的run_dir>"
```

可双击根目录 START_CIRM_FULL.cmd 打开可见PowerShell。窗口与训练独立于聊天会话；运行时临时阻止自动系统休眠，退出后恢复。关机、重启、关闭终端或手动休眠仍会中断。需要在本项完成后暂停时，在报告目录创建PAUSE_AFTER_CURRENT文件；删除该文件后重新启动续跑。

## 阻塞与失败

当前没有已记录的运行失败。未完成项仍按队列状态显示，不计为通过。

## 完成后产物核查（2026-11-10）

完成后验收通过：306份归档全部重新计算SHA256并匹配，306项参数更新、真实encoder检查、独立进程重载记录、目标预测覆盖与协议冻结证据通过；独立重载最大logit差值为0。101个封存文件hash通过，12个命名组均值独立复算一致。27对别名重复配置的目标预测文件逐字节一致，不能作为额外独立证据。归档成员解压CRC沿用原作业检查，本次没有重复GPU训练/重载。详细证据见FINAL_ACCEPTANCE_AUDIT.json，研究结论与后续边界见FINAL_REVIEW.md。
