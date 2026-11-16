# EANN-Text 真实代码框架图与张量维度

训练源文件hash：`6cd2899567ab780fb4d3534790ab5999babaf87077403879cf00ded55827456f`。图对应当前实现；不会把论文理想结构替代真实代码。

配置维度：`{"h": 768, "num_domains": 8, "max_length": 128, "batch_size": 32}`；下游参数量：**1,282,505**，不含冻结encoder。

B 为逻辑batch；L 为实际padding后的Token长度（DG配置128，reference170）；h=768。Ds为源域数：Weibo21留一域8，En-3留一域2；MDFEND已知域D=9，M3FEND已知域D=3。B/L在代码中可变，不能把CPU核验B=2、L=17写成正式实验参数。

图中蓝色=输入/冻结编码器，绿色=计算模块，橙色及虚线=训练专用路径，紫色=参考模型必需输入，灰色=持久状态。共享编码器和CNN细节见根目录docs/architecture/shared。

“训练专用”表示该分支用于训练目标。当前DEAR forward仍计算e，MERMAID forward仍计算domain_logits；图没有声称代码已自动裁剪这些分支。预测概率通过sigmoid或概率混合得到，ModelOutput接口保存的是logit。

本次只用CPU合成张量做shape核验，不进行新训练、不读取真实目标域模型分数。前向hook原始记录见根目录docs/architecture/SHAPE_AUDIT.json。

## EANN-Text / Shared CNN and adversarial domain head

GRL is identity in the forward pass and negates the feature gradient. Domain-classifier gradients are not reversed.

![EANN-Text / Shared CNN and adversarial domain head](diagrams/eann_text.svg)

[PNG预览](diagrams/eann_text.png) · [可编辑SVG](diagrams/eann_text.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Frozen text encoder / shared | texts[B] -> ids,a [B,L] | H [B,L,768]; a [B,L] | DG L=128; reference L=170；FP32 compute; FP16 cache -> FP32 | [common/data.py:52](../../common/data.py) |
| TextCNN feature extractor | H [B,L,768]; a [B,L] | z [B,320] | 5 kernels x 64 channels; ReLU | [EANN-Text/model.py:10](../model.py) |
| Authenticity MLP | z [B,320] | logits [B] | 320->384; ReLU; 384->1; squeeze | [EANN-Text/model.py:10](../model.py) |
| GRL + domain MLP | z [B,320] | domain logits [B,Ds] | GRL(z); 320->384; ReLU; 384->Ds | [common/losses.py:16](../../common/losses.py) |
| Authenticity loss / inference | logits [B]; training y [B] | BCE []; inference p_fake [B] | sigmoid only for probability output | [common/losses.py:16](../../common/losses.py) |
| Domain cross-entropy | domain logits [B,Ds]; d [B] | CE_domain [] | d=source domain only | [common/losses.py:16](../../common/losses.py) |
| Total objective | BCE []; CE_domain []; scale [] | L [] | BCE + 0.1 * scale * CE_domain | [common/losses.py:16](../../common/losses.py) |

## 实际叶子模块前向核验

输入使用H=[2,17,768]、mask=[2,17]，第二条有效长度11。下表记录真实Python模块hook（同模块多次调用只展示第一次）；非模块算子详见上方张量流图。

| Python模块路径 | 类型 | 观测输入 | 观测输出 | 参数维度 |
|---|---|---|---|---|
| features.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| features.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| features.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| features.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| features.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| classifier.0 | Linear | [[2, 320]] | [2, 384] | {"weight": [384, 320], "bias": [384]} |
| classifier.1 | ReLU | [[2, 384]] | [2, 384] | {} |
| classifier.2 | Linear | [[2, 384]] | [2, 1] | {"weight": [1, 384], "bias": [1]} |
| domain_head.0 | Linear | [[2, 320]] | [2, 384] | {"weight": [384, 320], "bias": [384]} |
| domain_head.1 | ReLU | [[2, 384]] | [2, 384] | {} |
| domain_head.2 | Linear | [[2, 384]] | [2, 8] | {"weight": [8, 384], "bias": [8]} |
