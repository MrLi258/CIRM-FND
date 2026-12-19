# Issue #10 · Stage 2B 再接手与执行回传

本轮对应 `issue-10`、`task_revision=5`、M5、COMPUTATIONAL_AI。用户在独立终端退出后明确要求按原工程书完成评估、诊断、历史对照和 GitHub 归档。以下为 Codex 对授权和执行的记录。设计及后续科学评审由山海负责，本文不代替评审。

- [Issue #10 授权转录](https://github.com/MrLi258/CIRM-FND/issues/10#issuecomment-7849995858)和[启动回执](https://github.com/MrLi258/CIRM-FND/issues/10#issuecomment-7850163620)保留在原会话。工程书 SHA-256 为 `d3acf5bc370b4ab72be77eaae099b9e787389f6127a1397338e85868d028189f`，与锁定计划一致。
- 规范采用远端 main [e8f4e68](https://github.com/MrLi258/CIRM-FND/tree/e8f4e6888d1f9eec6f9f1384c485fa48fe671afe/docs/research_handoff) 的 v0.4、执行政策 v1.1 和结果模板。任务分支从 [PR #11](https://github.com/MrLi258/CIRM-FND/pull/11) 的 `ddd6a02a8f423e5359091a91808e7dc23d4474d1` 继承旧规范及历史证据。新 Draft PR 以 main 为基线，包含 #11 尚未合入的历史。审阅本轮增量可从该父提交开始。
- 训练执行提交 `fe0f4834294a550cf54e295cf8fbcec81de7883a`。封存计划提交 `0410e86728238d044701fb751771b7fb72eb816d`。评估执行提交 `23e59ecd74499ed190c2109c4e2f3550e076bb0d`。正式评估结束后，交付代码增加了本地认领锁缺失但结果存在时拒绝重放的防护，未重跑目标推理。38 份训练源码及依赖清单摘要均与训练执行提交相符，在任务树导入 issue10 模块，没有改用当前 main 的实现。
- [锁定计划](../../../reports/issue-10/stage2b/run_plan.json) SHA-256 为 `cbd921c757ac9f5d8e4be4c704f7f0001701778e95eeeec9dd0a83508f7d2252`。其中 jobs 及逐项 run_manifest.json 记录折、输入摘要、解析配置、实际源代码和训练进程身份。资产根目录 experiments 只读，写入限定在 issue-10-stage2b-maxperf 工作树。

## 接续核验

2026-12-19 02:48:46 +08:00 启动验收见 [launch_receipt.json](../../../reports/issue-10/stage2b/launch_receipt.json)。11:51:42 训练终态为 TRAINING_COMPLETE。12:00:41 完成再接手核验，未发现训练 worker，原 queue 41928、worker 31384 均已退出，能独占取得 issue-10.lock，账本无活动项。已用 32,671.409 秒，剩余 17,728.591 秒总额度。18 项完成，失败与恢复均为 0，未再运行训练入口。

逐项核对 best.pt 的 SHA-256、执行身份、源验证指标和学习曲线。各项 reload_max_abs_logit_diff、emb_delta、lower9_max_delta 均为零，9 项 G1 的 base_encoder_max_delta 也为零。逐折曲线重算 C1–C4 与原 manifest 一致。源域选择仅使用 18 份 metrics_source_val.json，G2 92.8727%，G1 92.7249%。[胜者锁](../../../reports/issue-10/stage2b/source_only_winner_lock.json) SHA-256 为 `a582af689415b9b7c350a87b5de031aa4b023d808999d49f85fdbf1234d1e02d`。后续每项认领前重核计划、锁和 best 哈希。

## 配方与执行

Weibo21 released_v1，weibo21_lodo_v1，训练及划分 seed 2021。中文编码器及分词器 hfl/chinese-roberta-wwm-ext 修订 `5c58d0b8ec1d9014354d691c538661bf00bfdb44`。使用启动脚本同一虚拟环境，Python 3.11.15、torch 2.7.1+cu128、CUDA 12.8、RTX 5060 Ti，HF_HUB_OFFLINE=1，local_files_only=True。训练入口为 `python -B -u -m issue10.stage2b_runner queue`，本轮仅执行源锁、`python -u -c "from issue10.eval_stage2b import evaluate; evaluate()"` 和独立 CPU 分析。工作树根目录加入 PYTHONPATH。已认领的运行不得重复执行目标推理。

G1 沿用 Stage 2A 的冻结底座，将上八层注意力及四专家 FFN 的秩统一为 16。G2 继承 G1，并用预训练锚定正则 0.02 微调第 9–11 层，最高学习率 1.5e−5，逐层衰减 0.85。两者 B32，第二视图抽取 8 条。主任务为 0.8 原视图和 0.2 掩码视图的样本均权 BCE。对称 KL 和路由 JS 权重分别为 0.15 和 0.05。实际 anchor_drop_prob 和 adapter_drop 均为 0。适配器学习率 2.5e−4，18 轮余弦调度、5% 下限，最多 24 轮、耐心 6。源验证比较单轮、Top-3 和 Top-5 模型平均。

[预检](../../../reports/issue-10/stage2b/performance_lock.json)保留失败尝试。完全关闭检查点的候选在保守 10 GiB 保护线处停止，没有实测达到工程书的 13.5 GiB。实际采用 4096 token 桶，单视图填充量超过 6000 时才使用梯度检查点。G1/G2 吞吐约 67.0/65.7 条每秒。实测预检计入 87.672 秒。

目标域只作一次正式预测。每项独占认领后从本地底座重新构建模型，加载源选 best.pt，先逐条比对源验证记录，再执行纯文本 do(D)，固定 0.5 阈值。关闭适配器的第二次前向仅用于预定诊断。完整计算源验证集的四次单专家敲除、词典掩码和质心诊断。运行锁保留本地。归档结果记录各次认领时间与共同锁摘要。检查点位于 `outputs/issue-10/stage2b/<run_id>/best.pt`，状态为 retained_local，Git 不备份模型或数据。

## 核验与解读

源域锁定 G2 的目标域等权 Macro-F1 为 85.43%，Accuracy 为 86.85%。G1 分别为 86.20% 和 87.53%。主候选 86% 门槛判定 NOT_PASSED，双候选总评 PARTIAL。

G2 相对 G1 的域等权 Macro-F1 差为 -0.771 pp，2 胜 0 平 7 负，配对 bootstrap 95% 区间 [-1.501, -0.074] pp，双侧 p=0.03475，折级符号翻转 p=0.13672。

G2 相对 ft_plain_moe 的域等权 Macro-F1 差为 +0.232 pp，4 胜 0 平 5 负，配对 bootstrap 95% 区间 [-0.644, +1.090] pp，双侧 p=0.60532，折级符号翻转 p=0.55078。

G1 相对 ft_plain_moe 的域等权 Macro-F1 差为 +1.002 pp，8 胜 0 平 1 负，配对 bootstrap 95% 区间 [+0.174, +1.846] pp，双侧 p=0.01900，折级符号翻转 p=0.01172。

G2 相对 Final 的域等权 Macro-F1 差为 +1.795 pp，9 胜 0 平 0 负，配对 bootstrap 95% 区间 [+0.840, +2.749] pp，双侧 p=0.00025，折级符号翻转 p=0.00391。

G2 相对 M1_loramoe 的域等权 Macro-F1 差为 +0.343 pp，1 胜 1 平 1 负，配对 bootstrap 95% 区间 [-0.784, +1.470] pp，双侧 p=0.55087，折级符号翻转 p=1.00000。

[完整报告](../../../reports/issue-10/stage2b/stage2b_summary.md)列出域等权、样本加权四指标、历史逐折结果、全部 C1–C4、来源和机制证据。[机器结果](../../../reports/issue-10/stage2b/stage2b_results.json)保存逐项诊断及配对直方图。四项分类与校准指标由已保存预测复算，阈值扫描只作诊断。七组历史对照核对划分摘要、样本 ID 和标签，M1 限共同三折，其他共九折。历史 ft_dear 存在绝对值超过 1,000 的 logit，复算稳定 sigmoid 时只忽略未使用分支的指数溢出，最终统计量均为有限值且准确率、F1、AUROC 与原指标逐折核对。

C1/C2/C3/C4 分别有 13/18、18/18、18/18、10/18 满足。health 两折的微小峰值未触发耐心重置，另三折 G2 达到轮次上限。最佳单轮步数为 561–4,554，C4 仅描述预期区间。权重选择涉及 6 个单轮、7 个 Top-3 和 5 个 Top-5。评估及诊断用时 760.64 秒，[总账](../../../reports/issue-10/stage2b/stage2b_gpu_ledger.json) 33432.04 秒，合计 9.2867 / 14 GPU 小时。未触发恢复、预算截断或目标重复评估。Track B ARG-CN 的 train/val/test 文件缺失，状态 waiting_for_external_asset。

G1 的 F1 与准确率均过线，但两组 F1 相差 0.771 pp，未满足差距小于 0.25 pp 的联合条件。G2 在 finance、science、society 分别变化 −0.53、−3.52、+0.88 pp，只有 society 达到 +0.5 pp。未支持顶三层微调在三个域普遍改善的预期。G2 的 AUROC 比 G1 高 0.38 pp，固定阈值 F1 却较低。两组 ECE 均高于 Stage 2A，应区分排序、分类和校准。G2 对 G1 的样本与折级检验结论对重抽单位敏感。

目标路由平均有效专家数在 G1 为 3.939、G2 为 3.943。全量源验证掩码命中后的折平均翻转率分别为 1.49% 和 1.63%。18 折完整模型相对关闭适配器的 F1 和 AUROC 均为正增益，G1 平均 +9.90/+4.17 pp，G2 平均 +7.03/+3.44 pp。此比较针对训练后移除适配器，不能替代重新训练的消融。

## 结论边界与交付

G1 相对 Stage 2A 同时改变了批量、秩、损失及更新预算。G2 相对 G1 同时改变了可训练层和锚定正则。折间训练集重叠，配对重抽无法刻画换种子的训练方差。路由和敲除结果描述模型敏感性，无法证明因果不变性。历史目标结果曾参与新配方设计，证据层级为 exploratory_single_seed。假设仍待验证，包括源验证排序能否预测不同目标域表现，以及固定阈值偏移能否跨种子重现。

本轮执行工程与统计两项 INLINE 检查。训练前 9 项测试，补充排他认领、诊断权重恢复及配对统计后 12 项通过。执行命令为 `python -m pytest -q -p no:cacheprovider tests/test_issue10_stage2b.py`，CPU 归档为 `python reports/issue-10/stage2b/analyze.py`。代码变更限评估器、测试及报告目录。依再接手任务补充 OPEN_QUESTIONS.md。未更改 Stage 2A、champion、原训练入口或生成式快照。

归档与晋升分开。两代变体见[注册表](../../../CIRM-FND/variants/registry.yaml)，保留父版本与历史负结果。[Draft PR #13](https://github.com/MrLi258/CIRM-FND/pull/13) 的证据快照为 `90446f6bf8fef35386eed4725250028a84ae05e5`，两个 arch 标签均指向此快照。最终交付 SHA 由 Issue #10 执行回传记录。未合并，待山海按工程书审阅，新增种子、模型晋升须另获授权。
