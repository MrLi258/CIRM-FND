# DEAR 真实代码框架图与张量维度

训练源文件hash：`6cd2899567ab780fb4d3534790ab5999babaf87077403879cf00ded55827456f`。图对应当前实现；不会把论文理想结构替代真实代码。

配置维度：`{"h": 768, "num_domains": 8, "max_length": 128, "batch_size": 32}`；下游参数量：**263,562**，不含冻结encoder。

B 为逻辑batch；L 为实际padding后的Token长度（DG配置128，reference170）；h=768。Ds为源域数：Weibo21留一域8，En-3留一域2；MDFEND已知域D=9，M3FEND已知域D=3。B/L在代码中可变，不能把CPU核验B=2、L=17写成正式实验参数。

图中蓝色=输入/冻结编码器，绿色=计算模块，橙色及虚线=训练专用路径，紫色=参考模型必需输入，灰色=持久状态。共享编码器和CNN细节见根目录docs/architecture/shared。

“训练专用”表示该分支用于训练目标。当前DEAR forward仍计算e，MERMAID forward仍计算domain_logits；图没有声称代码已自动裁剪这些分支。预测概率通过sigmoid或概率混合得到，ModelOutput接口保存的是logit。

本次只用CPU合成张量做shape核验，不进行新训练、不读取真实目标域模型分数。前向hook原始记录见根目录docs/architecture/SHAPE_AUDIT.json。

## DEAR / Dual representations and authenticity inference

The local pooler is a trainable 768->128 layer on the frozen CLS vector, not the pretrained model's pooler. Event ID at training is the source domain ID in this adaptation.

![DEAR / Dual representations and authenticity inference](diagrams/dear.svg)

[PNG预览](diagrams/dear.png) · [可编辑SVG](diagrams/dear.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Frozen text encoder / shared | texts[B] -> ids,a [B,L] | H [B,L,768]; a [B,L] | DG L=128; reference L=170；FP32 compute; FP16 cache -> FP32 | [common/data.py:52](../../common/data.py) |
| CLS global perspective | H[:,0] [B,768] | v_global [B,128] | pooler 768->128; tanh；global_projection 128->128 | [DEAR/model.py:29](../model.py) |
| Token-local projection | H [B,L,768]; a [B,L] | local [B,L,128] | Linear 768->128; zero padding | [DEAR/model.py:29](../model.py) |
| Three-perspective attention / next sheet | v_global [B,128]; local [B,L,128] | representation r [B,128] | Global, global-local, local-local；V [B,3,128]; weights [B,3] | [DEAR/model.py:29](../model.py) |
| Content generator | r [B,128] | c [B,128] | Linear 128->128; ReLU | [DEAR/model.py:13](../model.py) |
| Event generator | r [B,128] | e [B,128] | Linear 128->128; ReLU；Training branch; not needed for p | [DEAR/model.py:13](../model.py) |
| Content discriminator | c [B,128] | two logits [B,2] | 128->64; ReLU; Dropout .2; 64->2；Binary logit = logit1-logit0 | [DEAR/model.py:13](../model.py) |
| Event discriminator / training | e [B,128] | domain logits [B,Ds] | 128->64; ReLU; Dropout .2; 64->Ds | [DEAR/model.py:13](../model.py) |
| Binary output / inference | classifier logits [B,2] (difference) | logits [B]; p_fake [B] | squeeze / sigmoid; threshold 0.5；y=0 real; y=1 fake | [common/modules.py:1](../../common/modules.py) |

## DEAR / Exact multi-granularity tensor operations

This implementation sums valid query contributions. It is not standard average-pooled attention: GL is multiplied by ell; LL is summed over valid queries.

![DEAR / Exact multi-granularity tensor operations](diagrams/dear_attention.svg)

[PNG预览](diagrams/dear_attention.png) · [可编辑SVG](diagrams/dear_attention.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Global query | v_global [B,128] | Q [B,1,128] | From CLS pooler and projection | [DEAR/model.py:29](../model.py) |
| Projected local tokens | H [B,L,768] | T [B,L,128] | local(H) * a[:,:,None] | [DEAR/model.py:29](../model.py) |
| Global-to-local attention | Q [B,1,128]; T.T [B,128,L] | A_gl [B,1,L] | softmax(Q*T.T/sqrt(128))；Mask invalid key tokens | [DEAR/model.py:29](../model.py) |
| Local-to-local attention | T [B,L,128]; T.T [B,128,L] | A_ll [B,L,L] | softmax(T*T.T/sqrt(128))；Mask invalid key tokens | [DEAR/model.py:29](../model.py) |
| Global-local summary | A_gl*T [B,1,128] | v_gl [B,128] | squeeze(1) * ell [B,1] | [DEAR/model.py:29](../model.py) |
| Local-local summary | A_ll*T [B,L,128] | v_ll [B,128] | Mask invalid queries; sum over L | [DEAR/model.py:29](../model.py) |
| Perspective weights | V=stack(global,gl,ll) [B,3,128] | w [B,3]; r [B,128] | w=softmax(mean(V,dim=-1))；r=sum(w[:,:,None]*V,dim=1) | [DEAR/model.py:29](../model.py) |

## DEAR / Two complete training stages

Training stages use only source_train. Per-stage optimizer resets and RNG state are checkpointed. Formal phases use up to 20 epochs with source validation; encoder remains frozen.

![DEAR / Two complete training stages](diagrams/dear_training.svg)

[PNG预览](diagrams/dear_training.png) · [可编辑SVG](diagrams/dear_training.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Shared feature extractor + generators | H,a -> representation r [B,128] | c,e [B,128] | Stage 1: all downstream parameters train；Pretrained encoder remains frozen | [DEAR/trainer.py:20](../trainer.py) |
| Stage 1 / AdaIN cross perturbation | c,e [B,128]; permutation j [B] | cp,ep [B,128] | cp=alpha*c+(1-alpha)*AdaIN(e_j,c)；ep=beta*e+(1-beta)*AdaIN(c_j,e) | [DEAR/model.py:58](../model.py) |
| Cross-path supervised objectives | Dc(cp),Dc(ep) [B,2] | L_rep = L_auth + .4 L_event [] | auth: CE(cp,y)+CE(ep,y_j)；event: CE(De(ep),d)+CE(De(cp),d_j) | [DEAR/trainer.py:30](../trainer.py) |
| Stage 2 / freeze projections + heads | New clean c,e [B,128] | Only two generators train | Discriminators fixed and eval；Disable their dropout during refinement | [DEAR/trainer.py:20](../trainer.py) |
| Retention + cross-branch confusion | Dc(c/e) [B,2]; De(e/c) [B,Ds] | L_ref=.6 L_keep+.4 L_confuse [] | keep: CE(Dc(c),y)+CE(De(e),d)；confuse: CE(Dc(e),yr)+CE(De(c),dr) | [DEAR/trainer.py:30](../trainer.py) |
| Final-stage source selection | source validation predictions [N_val] | best checkpoint -> text inference | yr [B] uniform {0,1}；dr [B] uniform {0,...,Ds-1} | [common/multistage.py:34](../../common/multistage.py) |

## 实际叶子模块前向核验

输入使用H=[2,17,768]、mask=[2,17]，第二条有效长度11。下表记录真实Python模块hook（同模块多次调用只展示第一次）；非模块算子详见上方张量流图。

| Python模块路径 | 类型 | 观测输入 | 观测输出 | 参数维度 |
|---|---|---|---|---|
| pooler | Linear | [[2, 768]] | [2, 128] | {"weight": [128, 768], "bias": [128]} |
| global_projection | Linear | [[2, 128]] | [2, 128] | {"weight": [128, 128], "bias": [128]} |
| local | Linear | [[2, 17, 768]] | [2, 17, 128] | {"weight": [128, 768], "bias": [128]} |
| content_generator | Linear | [[2, 128]] | [2, 128] | {"weight": [128, 128], "bias": [128]} |
| event_generator | Linear | [[2, 128]] | [2, 128] | {"weight": [128, 128], "bias": [128]} |
| content_discriminator.0 | Linear | [[2, 128]] | [2, 64] | {"weight": [64, 128], "bias": [64]} |
| content_discriminator.1 | ReLU | [[2, 64]] | [2, 64] | {} |
| content_discriminator.2 | Dropout | [[2, 64]] | [2, 64] | {} |
| content_discriminator.3 | Linear | [[2, 64]] | [2, 2] | {"weight": [2, 64], "bias": [2]} |
| event_discriminator.0 | Linear | [[2, 128]] | [2, 64] | {"weight": [64, 128], "bias": [64]} |
| event_discriminator.1 | ReLU | [[2, 64]] | [2, 64] | {} |
| event_discriminator.2 | Dropout | [[2, 64]] | [2, 64] | {} |
| event_discriminator.3 | Linear | [[2, 64]] | [2, 8] | {"weight": [8, 64], "bias": [8]} |

## 实测阶段/可训练参数集合

```json
{
  "representation_cp": [
    "pooler.weight",
    "pooler.bias",
    "local.weight",
    "local.bias",
    "global_projection.weight",
    "global_projection.bias",
    "content_generator.weight",
    "content_generator.bias",
    "event_generator.weight",
    "event_generator.bias",
    "content_discriminator.0.weight",
    "content_discriminator.0.bias",
    "content_discriminator.3.weight",
    "content_discriminator.3.bias",
    "event_discriminator.0.weight",
    "event_discriminator.0.bias",
    "event_discriminator.3.weight",
    "event_discriminator.3.bias"
  ],
  "refinement": [
    "content_generator.weight",
    "content_generator.bias",
    "event_generator.weight",
    "event_generator.bias"
  ]
}
```

备选 `dear_perturbation=gaussian` 是单列公开代码扰动对照，不是本图默认AdaIN：cp=c+noise[B,128]*std_B(e)[128]，ep=e+noise[B,128]*std_B(c)[128]。图示默认分支中alpha/beta为[B,1]，AdaIN逐样本在128特征轴上取均值和标准差，统计量为[B,1]，eps=1e-5。
