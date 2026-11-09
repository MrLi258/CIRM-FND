# CIRM-FND 实验参数说明

实现身份：`proposed_v1`；输入协议：`weibo21_lodo_v1`。本文从三个实际 YAML 生成，结构说明按当前代码核对。

## 网络结构与固定算法参数

mask768→128(Tanh)→1(Sigmoid)；router768→128(ReLU)→5；5×CNN，每个320维；classifier320→1；两个领域头各768→128→Ds；无LayerNorm/下游dropout。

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
| steps | 20 | 100 | null | 单阶段非空时决定优化步数；null时epochs×ceil(N/B)。多阶段不读取，见stage_steps。 |
| max_train_samples | 256 | null | null | 源训练工程子集上限；null全量；固定2021按域×标签选子集。 |
| max_val_samples | 64 | null | null | 源验证子集上限；null全量；不读取目标分数。 |
| lr | 0.0003 | 0.0003 | 0.0003 | 下游AdamW固定学习率；没有学习率预热/衰减scheduler。 |
| weight_decay | 0.01 | 0.01 | 0.01 | AdamW decoupled decay；bias及一维参数不衰减。与MERMAID的显式L1不同。 |
| grad_clip | 1.0 | 1.0 | 1.0 | 单阶段全局梯度范数上限；DEAR/MERMAID当前固定1.0，未从此字段读取。 |
| alpha_max | 0.2 | 0.2 | 0.2 | 仅CIRM反事实强度上限；不控制DEAR AdaIN/Gaussian。 |
| loss.domain_specific | 0.1 | 0.1 | 0.1 | CIRM式(23)对应辅助项系数；乘s(t)。 |
| loss.domain_adv | 0.1 | 0.1 | 0.1 | CIRM式(23)对应辅助项系数；乘s(t)。 |
| loss.route | 1.0 | 1.0 | 1.0 | CIRM式(23)对应辅助项系数；乘s(t)。 |
| loss.prediction | 1.0 | 1.0 | 1.0 | CIRM式(23)对应辅助项系数；乘s(t)。 |
| loss.specialization | 0.01 | 0.01 | 0.01 | CIRM式(23)对应辅助项系数；乘s(t)。 |
| warmup_steps | 0 | 10 | 0 | 非formal辅助损失预热步数；不是lr warmup。仅消耗scale的算法生效。 |
| ramp_steps | 0 | 20 | 0 | 非formal辅助权重线性爬升步数。 |
| paper_result_reproduced | false | false | false | 状态标签false，不是训练开关；不得将工程通过改写为论文结果复现。 |
| model_id | "cirm_fnd" | "cirm_fnd" | "cirm_fnd" | 注册表路由到对应目录的model/loss/trainer。 |
| implementation_variant | "proposed_v1" | "proposed_v1" | "proposed_v1" | 实现身份标签，本身不切换网络；真正开关另列。 |
| epochs | — | — | 20 | 单阶段formal最大epoch；多阶段当前固定每阶段20 epoch，YAML同值不表示可自动覆盖。 |
| patience | — | — | 5 | formal按源验证连续不改善次数早停；多阶段只在refinement/gate_joint最终阶段生效。 |
| warmup_epochs | — | — | 1 | formal辅助项预热epoch数，乘当前ceil(N/B)。 |
| ramp_epochs | — | — | 2 | formal辅助项线性爬升epoch数。 |

## 优化、采样与选择规则

- AdamW：betas=(0.9,0.999)、eps=1e-8；学习率固定。bias/一维参数无weight decay。checkpoint中的scheduler字段记录步数/辅助调度元数据，不是学习率调度器。
- 中文DG留一域：8个源域；smoke每域2条，共16，pilot/formal每域4条，共32。域内保留自然标签分布。英文DG为2个源域且保持B16/B32。reference按当前源训练视图自然随机取batch，不要求按域平衡。
- seed控制初始化与训练采样；split、工程子集、MERMAID base/adapt划分和M3 KMeans另外固定2021。改变seed不改变已有划分。
- 源验证每个batch按B16评估；主选模指标为各源域Macro-F1等权平均，其次更低BCE，再其次保留更早checkpoint。formal patience=5；smoke/pilot不早停。目标域没有参与选模。
- s(t)：smoke=1；pilot前10步=0，接下来20步线性到1；formal前1 epoch=0，随后2 epoch线性到1。λ_r=λ_cf，λ_p=λ_cf·β，当前β=1。
- α~Uniform[0,alpha_max]，同标签不同源域donor仅取当前训练batch；无donor不计算对应一致性anchor。

## 其他配置与消融

| 配置 | 相对 smoke.yaml 的差异 |
|---|---|
| configs\ablations\alpha_zero_diagnostic.yaml | {"alpha_max": 0.0, "ablation": "alpha_zero_diagnostic"} |
| configs\ablations\disentangled_moe.yaml | {"loss.route": 0.0, "loss.prediction": 0.0, "loss.specialization": 0.0, "ablation": "disentangled_moe"} |
| configs\ablations\full.yaml | {"ablation": "full"} |
| configs\ablations\no_domain_adversary.yaml | {"loss.domain_adv": 0.0, "ablation": "no_domain_adversary"} |
| configs\ablations\no_domain_supervision.yaml | {"loss.domain_specific": 0.0, "loss.domain_adv": 0.0, "ablation": "no_domain_supervision"} |
| configs\ablations\no_specialization.yaml | {"loss.specialization": 0.0, "ablation": "no_specialization"} |
| configs\ablations\prediction_consistency.yaml | {"loss.route": 0.0, "loss.specialization": 0.0, "ablation": "prediction_consistency"} |
| configs\ablations\route_only_consistency.yaml | {"loss.prediction": 0.0, "ablation": "route_only_consistency"} |
| configs\ablations\routing_consistency.yaml | {"loss.specialization": 0.0, "ablation": "routing_consistency"} |
| configs\ablations\unmasked_expert_input.yaml | {"ablation": "unmasked_expert_input", "unmasked_expert_input": true} |
| configs\ablations\unmasked_router_input.yaml | {"ablation": "unmasked_router_input", "unmasked_router_input": true} |

自动超参数搜索当前未启用；configs/search_space.yaml仅声明每方法最多8候选与源验证规则，没有执行搜索。

## 运行入口与资源

训练、验证、纯文本推理、阶段恢复见本目录 README.md；显存、RAM、cache、checkpoint与时间估计见 [RESOURCE_BUDGET.md](RESOURCE_BUDGET.md)。完整公共调用链见 [RESEARCH_CODE_GUIDE.md](../../docs/RESEARCH_CODE_GUIDE.md)。
