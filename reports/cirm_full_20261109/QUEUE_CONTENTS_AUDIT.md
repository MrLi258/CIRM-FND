# 306 项运行队列内容与重复配置核查

核查日期：2026-11-09。以已冻结的 `campaign.json` 中 306 个 `jobs[].cfg` 及当前模型/损失实现为准。本核查不改变任何运行配置、训练代码、队列顺序或结果。

## 一项运行的含义

一项 = 数据集 × 模型/消融配置 × 留出的目标域 × 训练随机种子。每项独立训练下游模型、源域验证选 checkpoint、独立进程恢复核验、冻结后最终目标域测试并归档。共享冻结编码器与特征缓存；中断恢复除外，不继承另一项的下游训练参数。

正式队列是 36 项完整模型主实验 + 270 项新增中文消融/对照。中文完整模型的 27 项同时用于消融 full 行，不再额外训练。编号范围以下均采用终端中从 1 开始的显示序号。

| 队列位置 | 数据/版本 | 次数 | 当前实际设置与目的 |
|---|---|---:|---|
| 1–27 | Weibo21 / full | 27 | 中文完整 CIRM；9 个目标域 × 3 个种子 |
| 28–36 | En-3 / full | 9 | 英文完整 CIRM；3 个目标域 × 3 个种子 |
| 37–63 | Weibo21 / disentangled_moe | 27 | 保留掩码解耦、领域监督/对抗、MoE；关闭两项一致性与专家专门化 |
| 64–90 | Weibo21 / prediction_consistency | 27 | 在上一配置上加预测一致性；路由一致性和专门化仍关闭 |
| 91–117 | Weibo21 / routing_consistency | 27 | 再加路由一致性；预测一致性也开启，专门化关闭 |
| 118–144 | Weibo21 / no_domain_adversary | 27 | 完整模型只关闭领域对抗损失 |
| 145–171 | Weibo21 / no_domain_supervision | 27 | 完整模型关闭领域相关分支监督与领域对抗两项损失；源域 ID 仍用于均衡采样及 donor 配对 |
| 172–198 | Weibo21 / route_only_consistency | 27 | 完整模型只关闭预测一致性，保留路由一致性与专门化 |
| 199–225 | Weibo21 / no_specialization | 27 | 完整模型只关闭专门化；与 91–117 项配置相同，属于重复配置组 |
| 226–252 | Weibo21 / unmasked_expert_input | 27 | 专家读取原始编码特征 H，替代掩码后的 Hc；路由仍读取 c |
| 253–279 | Weibo21 / unmasked_router_input | 27 | 路由读取 Pool(H)，替代 Pool(Hc)；专家仍读取 Hc |
| 280–306 | Weibo21 / PlainMoE | 27 | 普通五专家 MoE 结构对照，无 CIRM 掩码解耦及辅助目标；当前仅真假分类 BCE |

中文目标域按顺序为 disasters（灾难）、education（教育）、entertainment（娱乐）、finance（财经）、health（健康）、military（军事）、politics（政治）、science（科技）、society（社会）。每折留 1 个目标域，其他 8 个作为源域。

英文目标域按顺序为 covid、gossipcop、politifact，每折剩 2 个源域。这三组同时包含主题/来源差异，不应描述为完全等同于中文的主题划分。

每个目标域依次使用训练种子 2021、2022、2023；数据划分种子固定为 2021。同一目标域下的三次运行保持源训练/源验证划分一致，用于评估训练随机性的影响，不是三次随机重划分。

## 训练目标与两个易误解的名字

完整 CIRM 的辅助权重为 specific=.1、adversarial=.1、route=1、prediction=1、specialization=.01，真假分类项权重为 1。第一轮只有分类目标，第 2–3 轮线性增加辅助系数。

- `routing_consistency` 是在预测一致性配置上增加路由一致性，包含两项一致性；不是“只保留路由一致性”。后者是 `route_only_consistency`，而且保留专门化。
- `no_domain_supervision` 关闭两项领域损失，不表示训练全过程不使用源域身份。
- PlainMoE 的继承 YAML 中仍有 CIRM 辅助权重字段，但其 `loss.py` 调用 `classification_objective`，在未启用 `grl_z` 时只使用 BCE；这些未消费的字段不构成实际训练损失。原 `EXPERIMENT_DESIGN.md` 中关于 PlainMoE “YAML zeros”的文字不准确，应以本说明及执行代码为准。

## 重复配置核查：306 个作业，279 个不同配置组合

对所有 `jobs[].cfg` 排除仅标识用途的 `ablation`、`campaign_id`、`campaign_job_id` 三个字段后，逐键比较得到 279 组不同配置；其中 27 组各有两个作业，其余均唯一。

全部重复均为 `routing_consistency` 与 `no_specialization`。相同目标域、相同 seed 下，它们使用完全相同的模型输入开关、损失权重、数据协议和训练参数。`ablation` 名字只用于目录及校准元数据，没有改变模型或损失执行分支。

例如第 91 项 `090_weibo21_routing_consistency_disasters_2021` 与第 199 项 `198_weibo21_no_specialization_disasters_2021` 是同一个训练条件。两种名字分别来自“逐步增加模块”与“从完整模型去掉一项”的比较视角，可以共用同一配置结果，科学上不需要作为两套独立条件重复训练。

现有队列构造只复用了主实验与消融中的 full，没有识别上述别名冗余。此次核查记录该事实；不把后一个别名当成新方法、新 seed 或额外独立证据。306 个作业的原始记录仍保留，任何后续调度去重应明确留痕；本次核查没有进行调度变更。

原汇总报告中“306 次唯一运行”只能表示不同 job ID，不能解读为 306 个不同训练配置。配置层面的正确数量是 279；去重前的中文消融比较表为 11 个命名行 × 9 域 × 3 seed = 297 个记录，其中包括复用的 27 个 full 以及上述 27 个别名重复。

## 统一条件与覆盖边界

- profile=`matched_frozen_v1`，真实预训练编码器冻结；中文与英文分别使用对应预训练模型，保留 Token 级 H 缓存。不是端到端微调。
- 仅正文 DG；中文 8 源域每域 4 条、英文 2 源域每域 16 条，均为 batch32；max_length128、FP32 下游计算、FP16 缓存。
- 全量协议源数据，无 smoke 样本截断；最多 20 epoch，源验证连续 5 轮无改善早停。训练种子改变不改变固定划分。
- 选模按源域等权 Macro-F1，平局按更低 BCE，再保留更早模型。目标域不用于训练、配对、参数选择、早停或调试。
- 306 项只覆盖 CIRM 主模型、九个消融名称与中文 PlainMoE；不包含 ERM/TextCNN/BiGRU/EANN/VREx/GroupDRO/DEAR/MERMAID 等其余基线的正式实验，也不包含英文消融、英文 PlainMoE、已知领域/额外输入参考、超参数网格搜索或端到端微调。

核查来源：`campaign.json`、`configs/*.yaml`、`CIRM-FND/model.py`、`CIRM-FND/loss.py`、`PlainMoE/model.py`、`PlainMoE/loss.py`、`common/losses.py`、`common/registry.py`、`common/training.py`、`scripts/run_suite.py`、`scripts/run_cirm_campaign.py`。只进行配置及代码静态核对，没有额外训练，也没有根据目标分数选择配置。
