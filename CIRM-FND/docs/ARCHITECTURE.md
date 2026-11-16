# CIRM-FND 真实代码框架图与张量维度

训练源文件hash：`6cd2899567ab780fb4d3534790ab5999babaf87077403879cf00ded55827456f`。图对应当前实现；不会把论文理想结构替代真实代码。

配置维度：`{"h": 768, "num_domains": 8, "max_length": 128, "batch_size": 32}`；下游参数量：**5,559,447**，不含冻结encoder。

B 为逻辑batch；L 为实际padding后的Token长度（DG配置128，reference170）；h=768。Ds为源域数：Weibo21留一域8，En-3留一域2；MDFEND已知域D=9，M3FEND已知域D=3。B/L在代码中可变，不能把CPU核验B=2、L=17写成正式实验参数。

图中蓝色=输入/冻结编码器，绿色=计算模块，橙色及虚线=训练专用路径，紫色=参考模型必需输入，灰色=持久状态。共享编码器和CNN细节见根目录docs/architecture/shared。

“训练专用”表示该分支用于训练目标。当前DEAR forward仍计算e，MERMAID forward仍计算domain_logits；图没有声称代码已自动裁剪这些分支。预测概率通过sigmoid或概率混合得到，ModelOutput接口保存的是logit。

本次只用CPU合成张量做shape核验，不进行新训练、不读取真实目标域模型分数。前向hook原始记录见根目录docs/architecture/SHAPE_AUDIT.json。

## CIRM-FND / Clean forward and pure-text inference

c and u are training auxiliary outputs. Domain heads, donors and consistency losses are expanded on the next CIRM sheet. Default unmasked_* flags are false.

![CIRM-FND / Clean forward and pure-text inference](diagrams/cirm_fnd.svg)

[PNG预览](diagrams/cirm_fnd.png) · [可编辑SVG](diagrams/cirm_fnd.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Frozen text encoder / shared | texts[B] -> ids,a [B,L] | H [B,L,768]; a [B,L] | DG L=128; reference L=170；FP32 compute; FP16 cache -> FP32 | [common/data.py:52](../../common/data.py) |
| Token mask / mask_net | H [B,L,768] | M [B,L,1] | 768->128; tanh; 128->1; sigmoid；M = a * mask; no LayerNorm | [CIRM-FND/model.py:14](../model.py) |
| Candidate invariant token branch | M [B,L,1]; H [B,L,768] | Hc = M*H [B,L,768] | Experts consume Hc by default | [CIRM-FND/model.py:44](../model.py) |
| Domain-related token branch | M [B,L,1]; H [B,L,768] | Hs = (1-M)*H [B,L,768] | c=Pool(Hc,a); u=Pool(Hs,a)；c,u each [B,768] | [CIRM-FND/model.py:44](../model.py) |
| Domain-related valid-token mean | Hs [B,L,768]; a [B,L] | u [B,768] | Used by specific-domain head and donor；See the CIRM training sheet | [common/modules.py:21](../../common/modules.py) |
| Pool + content router | Hc [B,L,768]; a [B,L] | c [B,768] -> g [B,5] | MLP 768->128(ReLU)->5; softmax；unmasked_router_input: use Pool(H) | [CIRM-FND/model.py:44](../model.py) |
| Five independent TextCNN experts | Hc [B,L,768]; a [B,L] | E [B,5,320] | ReLU CNNs; all five evaluated；unmasked_expert_input: use H | [CIRM-FND/model.py:44](../model.py) |
| Dense feature mixture | g [B,5]; E [B,5,320] | z [B,320] | sum over experts of g[:,:,None]*E | [CIRM-FND/model.py:44](../model.py) |
| Authenticity head | z [B,320] | logits [B]; P [B,2] | Linear 320->1; squeeze; p=sigmoid；P=[1-p,p]; pure-text inference | [CIRM-FND/model.py:44](../model.py) |

## CIRM-FND / Training branches and counterfactual losses

sg stops gradients through the entire Htilde construction and clean JS references. It does not freeze the shared perturbed network. Losses are scalar [].

![CIRM-FND / Training branches and counterfactual losses](diagrams/cirm_training.svg)

[PNG预览](diagrams/cirm_training.png) · [可编辑SVG](diagrams/cirm_training.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Clean forward / previous sheet | H [B,L,768]; a [B,L] | M [B,L,1]; Hc,Hs [B,L,768] | c,u [B,768]; g [B,5]; P [B,2]；logits [B] -> BCE(logits,y) | [CIRM-FND/model.py:44](../model.py) |
| Source-only supervision | y [B]; domain d [B] | donor index j [B]; valid V [B] | Same label; different source domain；Current source_train batch only | [CIRM-FND/loss.py:13](../loss.py) |
| Counterfactual token construction | Hc,Hs,M,u_j; alpha [B,1,1] | Htilde [B,L,768] | sg(Hc+(1-alpha)Hs； +alpha*(1-M)*u_j[:,None,:])*a | [CIRM-FND/loss.py:32](../loss.py) |
| Two source-domain heads | u [B,768]; GRL(c) [B,768] | specific/invariant logits [B,Ds] | Each: 768->128(ReLU)->Ds；Two CE losses; weights .1 and .1 | [CIRM-FND/model.py:14](../model.py) |
| Same mask/router/experts/head | Htilde [B,L,768]; a [B,L] | gtilde [B,5]; Ptilde [B,2] | Parameter sharing, not a second model；No second pretrained-encoder pass | [CIRM-FND/loss.py:47](../loss.py) |
| Routing consistency | sg(g),gtilde [B,5]; valid [B] | L_route [] | mean_valid JS; weight=1；No valid donor -> zero | [CIRM-FND/loss.py:47](../loss.py) |
| Prediction consistency | sg(P),Ptilde [B,2]; valid [B] | L_prediction [] | mean_valid JS; weight=1；alpha ~ Uniform(0,.2) | [CIRM-FND/loss.py:47](../loss.py) |
| Expert specialization | g [B,5]; mean(g) [5] | L_specialization [] | mean entropy(g)-entropy(mean(g))；Weight .01; negative values allowed | [CIRM-FND/loss.py:47](../loss.py) |
| Weighted total / backward | BCE + 5 auxiliary scalar losses | L [] -> downstream gradients | L=BCE+scale*(.1Ls+.1La； +Lroute+Lpred+.01Lspec) | [CIRM-FND/loss.py:47](../loss.py) |

## 实际叶子模块前向核验

输入使用H=[2,17,768]、mask=[2,17]，第二条有效长度11。下表记录真实Python模块hook（同模块多次调用只展示第一次）；非模块算子详见上方张量流图。

| Python模块路径 | 类型 | 观测输入 | 观测输出 | 参数维度 |
|---|---|---|---|---|
| mask_net.0 | Linear | [[2, 17, 768]] | [2, 17, 128] | {"weight": [128, 768], "bias": [128]} |
| mask_net.1 | Tanh | [[2, 17, 128]] | [2, 17, 128] | {} |
| mask_net.2 | Linear | [[2, 17, 128]] | [2, 17, 1] | {"weight": [1, 128], "bias": [1]} |
| router.0 | Linear | [[2, 768]] | [2, 128] | {"weight": [128, 768], "bias": [128]} |
| router.1 | ReLU | [[2, 128]] | [2, 128] | {} |
| router.2 | Linear | [[2, 128]] | [2, 5] | {"weight": [5, 128], "bias": [5]} |
| experts.0.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| experts.0.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| experts.0.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| experts.0.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| experts.0.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| experts.1.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| experts.1.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| experts.1.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| experts.1.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| experts.1.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| experts.2.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| experts.2.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| experts.2.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| experts.2.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| experts.2.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| experts.3.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| experts.3.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| experts.3.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| experts.3.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| experts.3.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| experts.4.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| experts.4.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| experts.4.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| experts.4.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| experts.4.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| classifier | Linear | [[2, 320]] | [2, 1] | {"weight": [1, 320], "bias": [1]} |
| specific.0 | Linear | [[2, 768]] | [2, 128] | {"weight": [128, 768], "bias": [128]} |
| specific.1 | ReLU | [[2, 128]] | [2, 128] | {} |
| specific.2 | Linear | [[2, 128]] | [2, 8] | {"weight": [8, 128], "bias": [8]} |
| invariant.0 | Linear | [[2, 768]] | [2, 128] | {"weight": [128, 768], "bias": [128]} |
| invariant.1 | ReLU | [[2, 128]] | [2, 128] | {} |
| invariant.2 | Linear | [[2, 128]] | [2, 8] | {"weight": [8, 128], "bias": [8]} |
