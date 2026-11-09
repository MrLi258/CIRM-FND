# DEAR 实验参数说明

实现身份：`DEAR-paper-reimplementation`；输入协议：`weibo21_lodo_v1`。本文从三个实际 YAML 生成，结构说明按当前代码核对。

## 网络结构与固定算法参数

CLS pooler768→128、local768→128、global_projection128→128；单head attention；两个generator128→128 ReLU；两个判别器128→64(ReLU/dropout0.2)→2/Ds；λ1=.4、λ2=.6固定；默认AdaIN，Gaussian由dear_perturbation切换。

这些结构常量目前写在 model.py/trainer.py 中，未开放成通用 YAML 参数；仅在 YAML 添加同名字段不会自动改变结构。修改结构后必须单列实现身份并重新校准。

## 配置逐项说明

| 字段 | smoke | pilot | formal | 含义／当前生效范围 |
|---|---|---|---|---|
| dataset | "weibo21" | "weibo21" | "weibo21" | 数据身份；weibo21中文，en3英文；决定精确encoder锁。 |
| protocol | "weibo21_lodo_v1" | "weibo21_lodo_v1" | "weibo21_lodo_v1" | DG留一域或作者已知域reference；禁止把reference加入DG主表。 |
| target_domain | "politics" | "politics" | "politics" | 选择已经生成的split目录；DG训练不读取该域；reference使用seen。 |
| profile | "matched_frozen_v1" | "matched_frozen_v1" | "matched_frozen_v1" | 只接受matched_frozen_v1/upstream_compat_v1；finetune未实现。 |
| run_stage | "smoke" | "pilot" | "formal" | 决定步数、验证频率和辅助调度，smoke/pilot/formal不能混入同一结果表。 |
| hardware_profile | "local_rtx5060ti_16gb" | "local_rtx5060ti_16gb" | "local_rtx5060ti_16gb" | 当前仅支持local_rtx5060ti_16gb；阈值与代码中固定预算对应，不是通用硬件自动调优。 |
| seed | 2021 | 2021 | 2021 | 模型/训练采样随机种子；--seed覆盖；正式队列为2021/2022/2023。 |
| split_seed | 2021 | 2021 | 2021 | 划分身份记录；训练器不会据此重建split。现有manifest已固定2021，需另建协议才能改变划分。 |
| device | "auto" | "auto" | "auto" | auto按doctor结果选择5060Ti；也可cpu/cuda:0。多阶段资源校准仍依赖CUDA API。 |
| max_length | 128 | 128 | 128 | 包含special tokens的截断/右padding长度；改变后会产生新的缓存。 |
| num_domains | 8 | 8 | 8 | 启动时由source_domain_mapping.json覆盖；不是可任意调大的类别数。 |
| h | 768 | 768 | 768 | 编码器输出维度，当前真实权重为768；仅改YAML不会改变encoder结构。 |
| batch_size | 16 | 32 | 32 | 完整逻辑batch，不等于编码器提取batch；DG须可整除源域数，reference自然抽样。 |
| compute_dtype | "float32" | "float32" | "float32" | 实际计算只接受float32；不是AMP开关。 |
| cache_storage_dtype | "float16" | "float16" | "float16" | 声明字段，当前缓存实现固定FP16；读取时转FP32，修改字段不自动切换实现。 |
| cache_mode | "frozen_token" | "frozen_token" | "frozen_token" | 声明字段，当前实现为frozen Token H；没有在线微调cache分支。 |
| num_workers | 0 | 0 | 0 | 声明字段，当前按需同步读取npz，没有DataLoader worker池；修改不产生多进程读取。 |
| gradient_accumulation_steps | 1 | 1 | 1 | 当前只接受1；不允许用任意微batch累积冒充跨域逻辑batch。 |
| steps | 20 | 100 | null | 本模型忽略此字段；pilot.yaml的100也不代表100步！非formal按stage_steps×阶段数。 |
| max_train_samples | 256 | null | null | 源训练工程子集上限；null全量；固定2021按域×标签选子集。 |
| max_val_samples | 64 | null | null | 源验证子集上限；null全量；不读取目标分数。 |
| lr | 0.0003 | 0.0003 | 0.0003 | 下游AdamW固定学习率；没有学习率预热/衰减scheduler。 |
| weight_decay | 0.01 | 0.01 | 0.01 | AdamW decoupled decay；bias及一维参数不衰减。与MERMAID的显式L1不同。 |
| grad_clip | 1.0 | 1.0 | 1.0 | 单阶段全局梯度范数上限；DEAR/MERMAID当前固定1.0，未从此字段读取。 |
| alpha_max | 0.2 | 0.2 | 0.2 | 仅CIRM反事实强度上限；不控制DEAR AdaIN/Gaussian。 |
| loss.domain_specific | 0.1 | 0.1 | 0.1 | 本模型不读取这个CIRM模板字段；不能用它调本模型损失。 |
| loss.domain_adv | 0.1 | 0.1 | 0.1 | 本模型不读取这个CIRM模板字段；不能用它调本模型损失。 |
| loss.route | 1.0 | 1.0 | 1.0 | 本模型不读取这个CIRM模板字段；不能用它调本模型损失。 |
| loss.prediction | 1.0 | 1.0 | 1.0 | 本模型不读取这个CIRM模板字段；不能用它调本模型损失。 |
| loss.specialization | 0.01 | 0.01 | 0.01 | 本模型不读取这个CIRM模板字段；不能用它调本模型损失。 |
| warmup_steps | 0 | 10 | 0 | 非formal辅助损失预热步数；不是lr warmup。仅消耗scale的算法生效。 本模型当前不消费辅助scale。 |
| ramp_steps | 0 | 20 | 0 | 非formal辅助权重线性爬升步数。 本模型当前不消费辅助scale。 |
| paper_result_reproduced | false | false | false | 状态标签false，不是训练开关；不得将工程通过改写为论文结果复现。 |
| model_id | "dear" | "dear" | "dear" | 注册表路由到对应目录的model/loss/trainer。 |
| implementation_variant | "DEAR-paper-reimplementation" | "DEAR-paper-reimplementation" | "DEAR-paper-reimplementation" | 实现身份标签，本身不切换网络；真正开关另列。 |
| stage_steps | 3 | 3 | 3 | DEAR/MERMAID非formal每阶段真实更新数；每阶段另外3步临时校准；formal忽略此字段。 |
| epochs | — | — | 20 | 单阶段formal最大epoch；多阶段当前固定每阶段20 epoch，YAML同值不表示可自动覆盖。 |
| patience | — | — | 5 | formal按源验证连续不改善次数早停；多阶段只在refinement/gate_joint最终阶段生效。 |
| warmup_epochs | — | — | 1 | formal辅助项预热epoch数，乘当前ceil(N/B)。 本模型当前不消费辅助scale。 |
| ramp_epochs | — | — | 2 | formal辅助项线性爬升epoch数。 本模型当前不消费辅助scale。 |

## 优化、采样与选择规则

- AdamW：betas=(0.9,0.999)、eps=1e-8；学习率固定。bias/一维参数无weight decay。checkpoint中的scheduler字段记录步数/辅助调度元数据，不是学习率调度器。
- 中文DG留一域：8个源域；smoke每域2条，共16，pilot/formal每域4条，共32。域内保留自然标签分布。英文DG为2个源域且保持B16/B32。reference按当前源训练视图自然随机取batch，不要求按域平衡。
- seed控制初始化与训练采样；split、工程子集、MERMAID base/adapt划分和M3 KMeans另外固定2021。改变seed不改变已有划分。
- 源验证每个batch按B16评估；主选模指标为各源域Macro-F1等权平均，其次更低BCE，再其次保留更早checkpoint。formal patience=5；smoke/pilot不早停。目标域没有参与选模。
- 多阶段每阶段重新创建optimizer，冻结集在trainer.py显式切换；仅最后refinement/gate_joint阶段做源验证选模。formal每阶段20 epoch；前置阶段没有早停。
- 每阶段先在临时模型校准3步并恢复随机状态，再做真实stage_steps更新。Weibo21 smoke：DEAR 2×3=6步，MERMAID(8+56+2)×3=198步。其pilot配置仍每阶段3步，尚未作为100-step源域pilot执行。

| 阶段 | 此阶段可训练参数量（不含冻结encoder） |
|---|---:|
| representation_cp | 263,562 |
| refinement | 33,024 |

## 其他配置与消融

| 配置 | 相对 smoke.yaml 的差异 |
|---|---|
| configs\dear_paper_adain.yaml | {"dear_perturbation": "adain"} |
| configs\dear_public_gaussian.yaml | {"dear_perturbation": "gaussian", "implementation_variant": "DEAR-public-code-variant"} |

自动超参数搜索当前未启用；configs/search_space.yaml仅声明每方法最多8候选与源验证规则，没有执行搜索。

## 运行入口与资源

训练、验证、纯文本推理、阶段恢复见本目录 README.md；显存、RAM、cache、checkpoint与时间估计见 [RESOURCE_BUDGET.md](RESOURCE_BUDGET.md)。完整公共调用链见 [RESEARCH_CODE_GUIDE.md](../../docs/RESEARCH_CODE_GUIDE.md)。
