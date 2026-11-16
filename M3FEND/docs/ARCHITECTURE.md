# M3FEND 真实代码框架图与张量维度

训练源文件hash：`6cd2899567ab780fb4d3534790ab5999babaf87077403879cf00ded55827456f`。图对应当前实现；不会把论文理想结构替代真实代码。

配置维度：`{"h": 768, "num_domains": 3, "max_length": 170, "batch_size": 32}`；下游参数量：**11,035,228**，不含冻结encoder。

B 为逻辑batch；L 为实际padding后的Token长度（DG配置128，reference170）；h=768。Ds为源域数：Weibo21留一域8，En-3留一域2；MDFEND已知域D=9，M3FEND已知域D=3。B/L在代码中可变，不能把CPU核验B=2、L=17写成正式实验参数。

图中蓝色=输入/冻结编码器，绿色=计算模块，橙色及虚线=训练专用路径，紫色=参考模型必需输入，灰色=持久状态。共享编码器和CNN细节见根目录docs/architecture/shared。

“训练专用”表示该分支用于训练目标。当前DEAR forward仍计算e，MERMAID forward仍计算domain_logits；图没有声称代码已自动裁剪这些分支。预测概率通过sigmoid或概率混合得到，ModelOutput接口保存的是logit。

本次只用CPU合成张量做shape核验，不进行新训练、不读取真实目标域模型分数。前向hook原始记录见根目录docs/architecture/SHAPE_AUDIT.json。

## M3FEND / Multi-view experts and log-domain fusion

Required at inference: known domain and real 222-dimensional auxiliary features. Memory routing is expanded in M3FEND / Memory. No zero-filled auxiliary substitute.

![M3FEND / Multi-view experts and log-domain fusion](diagrams/m3fend.svg)

[PNG预览](diagrams/m3fend.png) · [可编辑SVG](diagrams/m3fend.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Frozen text encoder / shared | texts[B] -> ids,a [B,L] | H [B,L,768]; a [B,L] | DG L=128; reference L=170；FP32 compute; FP16 cache -> FP32 | [common/data.py:52](../../common/data.py) |
| Real auxiliary feature vector | content38+comments76+gap76+style32 | auxiliary [B,222] | emotion=[content,comments,gap] [B,190]；style [B,32]; sample_id aligned | [common/reference.py:5](../../common/reference.py) |
| Memory routing / next sheet | H,a; auxiliary [B,222]; domain [B] | gates [B,50] | Memory [3,10,990]; known domain；Router 1536->384(ReLU)->50 | [M3FEND/model.py:62](../model.py) |
| Seven semantic experts | H [B,L,768]; a [B,L] | 7 x [B,320] | Each: TextCNN relu=False；5 kernels x64 channels | [M3FEND/model.py:26](../model.py) |
| Seven emotion + two style MLPs | emotion [B,190]; style [B,32] | 7+2 vectors [B,320] | 190/32->256; BN/ReLU/Dropout .2；256->320; BN/ReLU/Dropout .2 | [M3FEND/model.py:13](../model.py) |
| Stack all sixteen experts | 7 semantic + 7 emotion + 2 style | E [B,16,320] | Expert count 16 is not gate count 50 | [M3FEND/model.py:62](../model.py) |
| Log-domain neural fusion (LNN) | E [B,16,320]; W [1,50,16] | F [B,50,320] | expm1(W @ log1p(abs(E)+1e-7))；W is trainable, not a fixed tensor | [M3FEND/model.py:62](../model.py) |
| Memory-guided fusion | F [B,50,320]; gates [B,50] | z [B,320] | sum(gates[:,:,None] * F, dim=1) | [M3FEND/model.py:62](../model.py) |
| Classifier + BCE | z [B,320] | logits [B]; p_fake [B] | 320->384; BN/ReLU/Dropout .2；384->1; squeeze; training BCE [] | [M3FEND/model.py:26](../model.py) |

## M3FEND / Memory read, initialization and write

Memory is a checkpointed buffer. KMeans and writes use only the training split. Read path remains available in eval; memory writes are disabled in eval.

![M3FEND / Memory read, initialization and write](diagrams/m3_memory.svg)

[PNG预览](diagrams/m3_memory.png) · [可编辑SVG](diagrams/m3_memory.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Semantic attention pooling | H [B,L,768]; a [B,L] | text [B,768] | Linear 768->1; masked softmax [B,L]；weighted sum over tokens | [M3FEND/model.py:51](../model.py) |
| Concatenate + L2 normalization | text [B,768]; auxiliary [B,222] | f [B,990] | F.normalize(..., dim=-1, eps=1e-8) | [M3FEND/model.py:51](../model.py) |
| Domain prototype memory | KMeans on train f [N_d,990] | memory [D,10,990] | 10 centers/domain; seed2021,n_init10；Registered buffer; serialized | [M3FEND/model.py:110](../model.py) |
| Within-domain prototype attention | topic_fc(f) [B,990]; memory | topic weights [B,D,10] | bias-free Linear 990->990；softmax(32*einsum bf,dmf->bdm) | [M3FEND/model.py:62](../model.py) |
| Read domain-specific prototypes | topic [B,D,10]; memory [D,10,990] | sep [B,D,990] | einsum bdm,dmf->bdf | [M3FEND/model.py:62](../model.py) |
| Across-domain attention | sep [B,D,990]; domain_fc(f) [B,990] | att [B,D] | bias-free 990->990；softmax(32*einsum bdf,bf->bd) | [M3FEND/model.py:62](../model.py) |
| Known and general domain embeddings | domain [B]; embedding table [D,768] | known [B,768]; general [B,768] | general = att @ embedding.weight；concat known+general -> [B,1536] | [M3FEND/model.py:62](../model.py) |
| Fifty-way fusion gate | concat [B,1536] | gates [B,50] | MLP 1536->384(ReLU)->50; softmax | [M3FEND/model.py:26](../model.py) |
| Post-optimizer memory update | sg(f_d) [B_d,990]; domain labels | memory[d] [10,990] updated | A=softmax(32*topic_fc(f_d)*M_d.T)；M_d*(1-.05*mean A)+.05*A.T*f_d/B_d | [M3FEND/model.py:98](../model.py) |

## 实际叶子模块前向核验

输入使用H=[2,17,768]、mask=[2,17]，第二条有效长度11。下表记录真实Python模块hook（同模块多次调用只展示第一次）；非模块算子详见上方张量流图。

| Python模块路径 | 类型 | 观测输入 | 观测输出 | 参数维度 |
|---|---|---|---|---|
| attention | Linear | [[2, 17, 768]] | [2, 17, 1] | {"weight": [1, 768], "bias": [1]} |
| topic_fc | Linear | [[2, 990]] | [2, 990] | {"weight": [990, 990]} |
| domain_fc | Linear | [[2, 990]] | [2, 990] | {"weight": [990, 990]} |
| domain_embedder | Embedding | [[2]] | [2, 768] | {"weight": [3, 768]} |
| router.0 | Linear | [[2, 1536]] | [2, 384] | {"weight": [384, 1536], "bias": [384]} |
| router.1 | ReLU | [[2, 384]] | [2, 384] | {} |
| router.2 | Linear | [[2, 384]] | [2, 50] | {"weight": [50, 384], "bias": [50]} |
| content_experts.0.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| content_experts.0.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| content_experts.0.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| content_experts.0.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| content_experts.0.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| content_experts.1.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| content_experts.1.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| content_experts.1.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| content_experts.1.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| content_experts.1.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| content_experts.2.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| content_experts.2.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| content_experts.2.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| content_experts.2.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| content_experts.2.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| content_experts.3.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| content_experts.3.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| content_experts.3.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| content_experts.3.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| content_experts.3.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| content_experts.4.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| content_experts.4.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| content_experts.4.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| content_experts.4.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| content_experts.4.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| content_experts.5.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| content_experts.5.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| content_experts.5.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| content_experts.5.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| content_experts.5.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| content_experts.6.convs.0 | Conv1d | [[2, 768, 17]] | [2, 64, 17] | {"weight": [64, 768, 1], "bias": [64]} |
| content_experts.6.convs.1 | Conv1d | [[2, 768, 17]] | [2, 64, 16] | {"weight": [64, 768, 2], "bias": [64]} |
| content_experts.6.convs.2 | Conv1d | [[2, 768, 17]] | [2, 64, 15] | {"weight": [64, 768, 3], "bias": [64]} |
| content_experts.6.convs.3 | Conv1d | [[2, 768, 17]] | [2, 64, 13] | {"weight": [64, 768, 5], "bias": [64]} |
| content_experts.6.convs.4 | Conv1d | [[2, 768, 17]] | [2, 64, 8] | {"weight": [64, 768, 10], "bias": [64]} |
| emotion_experts.0.0 | Linear | [[2, 190]] | [2, 256] | {"weight": [256, 190], "bias": [256]} |
| emotion_experts.0.1 | BatchNorm1d | [[2, 256]] | [2, 256] | {"weight": [256], "bias": [256]} |
| emotion_experts.0.2 | ReLU | [[2, 256]] | [2, 256] | {} |
| emotion_experts.0.3 | Dropout | [[2, 256]] | [2, 256] | {} |
| emotion_experts.0.4 | Linear | [[2, 256]] | [2, 320] | {"weight": [320, 256], "bias": [320]} |
| emotion_experts.0.5 | BatchNorm1d | [[2, 320]] | [2, 320] | {"weight": [320], "bias": [320]} |
| emotion_experts.0.6 | ReLU | [[2, 320]] | [2, 320] | {} |
| emotion_experts.0.7 | Dropout | [[2, 320]] | [2, 320] | {} |
| emotion_experts.1.0 | Linear | [[2, 190]] | [2, 256] | {"weight": [256, 190], "bias": [256]} |
| emotion_experts.1.1 | BatchNorm1d | [[2, 256]] | [2, 256] | {"weight": [256], "bias": [256]} |
| emotion_experts.1.2 | ReLU | [[2, 256]] | [2, 256] | {} |
| emotion_experts.1.3 | Dropout | [[2, 256]] | [2, 256] | {} |
| emotion_experts.1.4 | Linear | [[2, 256]] | [2, 320] | {"weight": [320, 256], "bias": [320]} |
| emotion_experts.1.5 | BatchNorm1d | [[2, 320]] | [2, 320] | {"weight": [320], "bias": [320]} |
| emotion_experts.1.6 | ReLU | [[2, 320]] | [2, 320] | {} |
| emotion_experts.1.7 | Dropout | [[2, 320]] | [2, 320] | {} |
| emotion_experts.2.0 | Linear | [[2, 190]] | [2, 256] | {"weight": [256, 190], "bias": [256]} |
| emotion_experts.2.1 | BatchNorm1d | [[2, 256]] | [2, 256] | {"weight": [256], "bias": [256]} |
| emotion_experts.2.2 | ReLU | [[2, 256]] | [2, 256] | {} |
| emotion_experts.2.3 | Dropout | [[2, 256]] | [2, 256] | {} |
| emotion_experts.2.4 | Linear | [[2, 256]] | [2, 320] | {"weight": [320, 256], "bias": [320]} |
| emotion_experts.2.5 | BatchNorm1d | [[2, 320]] | [2, 320] | {"weight": [320], "bias": [320]} |
| emotion_experts.2.6 | ReLU | [[2, 320]] | [2, 320] | {} |
| emotion_experts.2.7 | Dropout | [[2, 320]] | [2, 320] | {} |
| emotion_experts.3.0 | Linear | [[2, 190]] | [2, 256] | {"weight": [256, 190], "bias": [256]} |
| emotion_experts.3.1 | BatchNorm1d | [[2, 256]] | [2, 256] | {"weight": [256], "bias": [256]} |
| emotion_experts.3.2 | ReLU | [[2, 256]] | [2, 256] | {} |
| emotion_experts.3.3 | Dropout | [[2, 256]] | [2, 256] | {} |
| emotion_experts.3.4 | Linear | [[2, 256]] | [2, 320] | {"weight": [320, 256], "bias": [320]} |
| emotion_experts.3.5 | BatchNorm1d | [[2, 320]] | [2, 320] | {"weight": [320], "bias": [320]} |
| emotion_experts.3.6 | ReLU | [[2, 320]] | [2, 320] | {} |
| emotion_experts.3.7 | Dropout | [[2, 320]] | [2, 320] | {} |
| emotion_experts.4.0 | Linear | [[2, 190]] | [2, 256] | {"weight": [256, 190], "bias": [256]} |
| emotion_experts.4.1 | BatchNorm1d | [[2, 256]] | [2, 256] | {"weight": [256], "bias": [256]} |
| emotion_experts.4.2 | ReLU | [[2, 256]] | [2, 256] | {} |
| emotion_experts.4.3 | Dropout | [[2, 256]] | [2, 256] | {} |
| emotion_experts.4.4 | Linear | [[2, 256]] | [2, 320] | {"weight": [320, 256], "bias": [320]} |
| emotion_experts.4.5 | BatchNorm1d | [[2, 320]] | [2, 320] | {"weight": [320], "bias": [320]} |
| emotion_experts.4.6 | ReLU | [[2, 320]] | [2, 320] | {} |
| emotion_experts.4.7 | Dropout | [[2, 320]] | [2, 320] | {} |
| emotion_experts.5.0 | Linear | [[2, 190]] | [2, 256] | {"weight": [256, 190], "bias": [256]} |
| emotion_experts.5.1 | BatchNorm1d | [[2, 256]] | [2, 256] | {"weight": [256], "bias": [256]} |
| emotion_experts.5.2 | ReLU | [[2, 256]] | [2, 256] | {} |
| emotion_experts.5.3 | Dropout | [[2, 256]] | [2, 256] | {} |
| emotion_experts.5.4 | Linear | [[2, 256]] | [2, 320] | {"weight": [320, 256], "bias": [320]} |
| emotion_experts.5.5 | BatchNorm1d | [[2, 320]] | [2, 320] | {"weight": [320], "bias": [320]} |
| emotion_experts.5.6 | ReLU | [[2, 320]] | [2, 320] | {} |
| emotion_experts.5.7 | Dropout | [[2, 320]] | [2, 320] | {} |
| emotion_experts.6.0 | Linear | [[2, 190]] | [2, 256] | {"weight": [256, 190], "bias": [256]} |
| emotion_experts.6.1 | BatchNorm1d | [[2, 256]] | [2, 256] | {"weight": [256], "bias": [256]} |
| emotion_experts.6.2 | ReLU | [[2, 256]] | [2, 256] | {} |
| emotion_experts.6.3 | Dropout | [[2, 256]] | [2, 256] | {} |
| emotion_experts.6.4 | Linear | [[2, 256]] | [2, 320] | {"weight": [320, 256], "bias": [320]} |
| emotion_experts.6.5 | BatchNorm1d | [[2, 320]] | [2, 320] | {"weight": [320], "bias": [320]} |
| emotion_experts.6.6 | ReLU | [[2, 320]] | [2, 320] | {} |
| emotion_experts.6.7 | Dropout | [[2, 320]] | [2, 320] | {} |
| style_experts.0.0 | Linear | [[2, 32]] | [2, 256] | {"weight": [256, 32], "bias": [256]} |
| style_experts.0.1 | BatchNorm1d | [[2, 256]] | [2, 256] | {"weight": [256], "bias": [256]} |
| style_experts.0.2 | ReLU | [[2, 256]] | [2, 256] | {} |
| style_experts.0.3 | Dropout | [[2, 256]] | [2, 256] | {} |
| style_experts.0.4 | Linear | [[2, 256]] | [2, 320] | {"weight": [320, 256], "bias": [320]} |
| style_experts.0.5 | BatchNorm1d | [[2, 320]] | [2, 320] | {"weight": [320], "bias": [320]} |
| style_experts.0.6 | ReLU | [[2, 320]] | [2, 320] | {} |
| style_experts.0.7 | Dropout | [[2, 320]] | [2, 320] | {} |
| style_experts.1.0 | Linear | [[2, 32]] | [2, 256] | {"weight": [256, 32], "bias": [256]} |
| style_experts.1.1 | BatchNorm1d | [[2, 256]] | [2, 256] | {"weight": [256], "bias": [256]} |
| style_experts.1.2 | ReLU | [[2, 256]] | [2, 256] | {} |
| style_experts.1.3 | Dropout | [[2, 256]] | [2, 256] | {} |
| style_experts.1.4 | Linear | [[2, 256]] | [2, 320] | {"weight": [320, 256], "bias": [320]} |
| style_experts.1.5 | BatchNorm1d | [[2, 320]] | [2, 320] | {"weight": [320], "bias": [320]} |
| style_experts.1.6 | ReLU | [[2, 320]] | [2, 320] | {} |
| style_experts.1.7 | Dropout | [[2, 320]] | [2, 320] | {} |
| classifier.0 | Linear | [[2, 320]] | [2, 384] | {"weight": [384, 320], "bias": [384]} |
| classifier.1 | BatchNorm1d | [[2, 384]] | [2, 384] | {"weight": [384], "bias": [384]} |
| classifier.2 | ReLU | [[2, 384]] | [2, 384] | {} |
| classifier.3 | Dropout | [[2, 384]] | [2, 384] | {} |
| classifier.4 | Linear | [[2, 384]] | [2, 1] | {"weight": [1, 384], "bias": [1]} |
