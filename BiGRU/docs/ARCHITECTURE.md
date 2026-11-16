# BiGRU 真实代码框架图与张量维度

训练源文件hash：`6cd2899567ab780fb4d3534790ab5999babaf87077403879cf00ded55827456f`。图对应当前实现；不会把论文理想结构替代真实代码。

配置维度：`{"h": 768, "num_domains": 8, "max_length": 128, "batch_size": 32}`；下游参数量：**1,576,449**，不含冻结encoder。

B 为逻辑batch；L 为实际padding后的Token长度（DG配置128，reference170）；h=768。Ds为源域数：Weibo21留一域8，En-3留一域2；MDFEND已知域D=9，M3FEND已知域D=3。B/L在代码中可变，不能把CPU核验B=2、L=17写成正式实验参数。

图中蓝色=输入/冻结编码器，绿色=计算模块，橙色及虚线=训练专用路径，紫色=参考模型必需输入，灰色=持久状态。共享编码器和CNN细节见根目录docs/architecture/shared。

“训练专用”表示该分支用于训练目标。当前DEAR forward仍计算e，MERMAID forward仍计算domain_logits；图没有声称代码已自动裁剪这些分支。预测概率通过sigmoid或概率混合得到，ModelOutput接口保存的是logit。

本次只用CPU合成张量做shape核验，不进行新训练、不读取真实目标域模型分数。前向hook原始记录见根目录docs/architecture/SHAPE_AUDIT.json。

## BiGRU / Network and objective

Labels are only consumed by the training loss; inference uses text alone.

![BiGRU / Network and objective](diagrams/bigru.svg)

[PNG预览](diagrams/bigru.png) · [可编辑SVG](diagrams/bigru.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Frozen text encoder / shared | texts[B] -> ids,a [B,L] | H [B,L,768]; a [B,L] | DG L=128; reference L=170；FP32 compute; FP16 cache -> FP32 | [common/data.py:52](../../common/data.py) |
| Pack valid sequences + bidirectional GRU | H [B,L,768]; lengths [B] | packed.data [sum(ell),512] | GRU input=768; hidden=256 per dir；1 layer; h_n [2,B,256] | [BiGRU/model.py:11](../model.py) |
| Unpack + masked mean | sequence [B,L,512]; a [B,L] | z [B,512] | total_length=L; ignore padded tokens | [BiGRU/model.py:11](../model.py) |
| Linear classifier / 512 -> 1 | z [B,512] | s [B,1] | weight [1,512]; bias [1] | [BiGRU/model.py:11](../model.py) |
| Binary output / inference | classifier logits [B,1] | logits [B]; p_fake [B] | squeeze / sigmoid; threshold 0.5；y=0 real; y=1 fake | [common/modules.py:1](../../common/modules.py) |
| Source supervision | y [B] int64; domain d [B] | per-sample BCE [B] | No target labels during training | [common/training.py:137](../../common/training.py) |
| Binary classification loss | BCE [B] | scalar mean BCE [] | BCEWithLogits; no auxiliary terms | [common/losses.py:16](../../common/losses.py) |

## 实际叶子模块前向核验

输入使用H=[2,17,768]、mask=[2,17]，第二条有效长度11。下表记录真实Python模块hook（同模块多次调用只展示第一次）；非模块算子详见上方张量流图。

| Python模块路径 | 类型 | 观测输入 | 观测输出 | 参数维度 |
|---|---|---|---|---|
| gru | GRU | [{"packed_data": [28, 768], "batch_sizes": [17]}] | [{"packed_data": [28, 512], "batch_sizes": [17]}, [2, 2, 256]] | {"weight_ih_l0": [768, 768], "weight_hh_l0": [768, 256], "bias_ih_l0": [768], "bias_hh_l0": [768], "weight_ih_l0_reverse": [768, 768], "weight_hh_l0_reverse": [768, 256], "bias_ih_l0_reverse": [768], "bias_hh_l0_reverse": [768]} |
| classifier | Linear | [[2, 512]] | [2, 1] | {"weight": [1, 512], "bias": [1]} |
