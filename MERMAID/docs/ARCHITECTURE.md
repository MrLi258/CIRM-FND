# MERMAID 真实代码框架图与张量维度

训练源文件hash：`6cd2899567ab780fb4d3534790ab5999babaf87077403879cf00ded55827456f`。图对应当前实现；不会把论文理想结构替代真实代码。

配置维度：`{"h": 768, "num_domains": 8, "max_length": 128, "batch_size": 32}`；下游参数量：**3,742,808**，不含冻结encoder。

B 为逻辑batch；L 为实际padding后的Token长度（DG配置128，reference170）；h=768。Ds为源域数：Weibo21留一域8，En-3留一域2；MDFEND已知域D=9，M3FEND已知域D=3。B/L在代码中可变，不能把CPU核验B=2、L=17写成正式实验参数。

图中蓝色=输入/冻结编码器，绿色=计算模块，橙色及虚线=训练专用路径，紫色=参考模型必需输入，灰色=持久状态。共享编码器和CNN细节见根目录docs/architecture/shared。

“训练专用”表示该分支用于训练目标。当前DEAR forward仍计算e，MERMAID forward仍计算domain_logits；图没有声称代码已自动裁剪这些分支。预测概率通过sigmoid或概率混合得到，ModelOutput接口保存的是logit。

本次只用CPU合成张量做shape核验，不进行新训练、不读取真实目标域模型分数。前向hook原始记录见根目录docs/architecture/SHAPE_AUDIT.json。

## MERMAID / Merged experts and probability mixture

The domain detector is an auxiliary training output, not a required domain-ID inference input. Frozen merged experts stay in eval mode; their dropout is disabled.

![MERMAID / Merged experts and probability mixture](diagrams/mermaid.svg)

[PNG预览](diagrams/mermaid.png) · [可编辑SVG](diagrams/mermaid.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Frozen text encoder / shared | texts[B] -> ids,a [B,L] | H [B,L,768]; a [B,L] | DG L=128; reference L=170；FP32 compute; FP16 cache -> FP32 | [common/data.py:52](../../common/data.py) |
| Valid-token mean pooling | H [B,L,768]; a [B,L] | x [B,768] | Frozen controlled encoder features | [MERMAID/model.py:52](../model.py) |
| Ds independent merged experts | x [B,768] | expert probabilities P [B,Ds] | 768->256/ReLU/Dropout .2；256->128/ReLU->1; sigmoid | [MERMAID/model.py:12](../model.py) |
| Shared pre-gate network | x [B,768] | v [B,64] | 768->1024/ReLU->1024/ReLU；1024->64/ReLU | [MERMAID/model.py:28](../model.py) |
| Dense expert gate | v [B,64] | g [B,Ds] | Linear 64->Ds; softmax | [MERMAID/model.py:28](../model.py) |
| Auxiliary domain detector | v [B,64] | domain_logits [B,Ds] | Linear 64->Ds; domain CE in trainer | [MERMAID/model.py:28](../model.py) |
| Probability mixture | g [B,Ds]; P [B,Ds] | p [B]; binary logit [B] | p=sum(g*P); clamp[1e-7,1-1e-7]；logit(p) for shared evaluation API | [MERMAID/model.py:52](../model.py) |

## MERMAID / Full expert-adapt-merge-gate lifecycle

En-3 Ds=2: 2 base + 2 adapt + 2 gate = 6 trained stages, plus merge. All lineage is source-only. No target-trained expert is merged.

![MERMAID / Full expert-adapt-merge-gate lifecycle](diagrams/mermaid_training.svg)

[PNG预览](diagrams/mermaid_training.png) · [可编辑SVG](diagrams/mermaid_training.svg)

| 模块 | 输入 | 输出 | 实际计算 | 代码 |
|---|---|---|---|---|
| Partition each source domain | source_train IDs and y,d | base_d / adapt_d disjoint subsets | Within domain x label, ~50/50；Split seed=2021; no source_val reuse | [MERMAID/trainer.py:1](../trainer.py) |
| Phase A / Ds base experts | x [16,768] from base_i | base_i state; logits [16] | Only expert i trains；weighted BCE + 1e-5*L1 | [MERMAID/trainer.py:85](../trainer.py) |
| Phase B / ordered i -> j adaptation | restore base_i; x [16,768] adapt_j | adapt_i_j state; i != j | Ds*(Ds-1) independent adaptations；Reset from base_i for every j | [MERMAID/trainer.py:55](../trainer.py) |
| Phase C / TIES parameter merge | base_j; {adapt_i_j}_{i!=j} | merged_j state; j=0..Ds-1 | Task vectors relative to destination base_j；K=35%; dis-mean; lambda=1 | [MERMAID/trainer.py:134](../trainer.py) |
| Phase D / domain pretraining | x [B,768]; domain d [B] | pre_gate and detector updated | CE(domain_logits,d) - .1*penalty；Experts frozen/eval; gate frozen | [MERMAID/trainer.py:85](../trainer.py) |
| Phase E / joint gate optimization | p [B]; g,expert_prob [B,Ds] | pre_gate,detector,gate updated | BCE+1e-5*L1+.5*L_select+.1*CE_d；Merged experts remain frozen/eval | [MERMAID/trainer.py:85](../trainer.py) |
| Final checkpoint and text inference | Source validation -> best gate state | p_fake [B] on unseen domain text | L_select=mean(error*g； +(1-error)*(1-g)); error=abs(y-P) | [common/multistage.py:34](../../common/multistage.py) |

## 实际叶子模块前向核验

输入使用H=[2,17,768]、mask=[2,17]，第二条有效长度11。下表记录真实Python模块hook（同模块多次调用只展示第一次）；非模块算子详见上方张量流图。

| Python模块路径 | 类型 | 观测输入 | 观测输出 | 参数维度 |
|---|---|---|---|---|
| pre_gate.0 | Linear | [[2, 768]] | [2, 1024] | {"weight": [1024, 768], "bias": [1024]} |
| pre_gate.1 | ReLU | [[2, 1024]] | [2, 1024] | {} |
| pre_gate.2 | Linear | [[2, 1024]] | [2, 1024] | {"weight": [1024, 1024], "bias": [1024]} |
| pre_gate.3 | ReLU | [[2, 1024]] | [2, 1024] | {} |
| pre_gate.4 | Linear | [[2, 1024]] | [2, 64] | {"weight": [64, 1024], "bias": [64]} |
| pre_gate.5 | ReLU | [[2, 64]] | [2, 64] | {} |
| domain_detector | Linear | [[2, 64]] | [2, 8] | {"weight": [8, 64], "bias": [8]} |
| gate | Linear | [[2, 64]] | [2, 8] | {"weight": [8, 64], "bias": [8]} |
| experts.0.net.0 | Linear | [[2, 768]] | [2, 256] | {"weight": [256, 768], "bias": [256]} |
| experts.0.net.1 | ReLU | [[2, 256]] | [2, 256] | {} |
| experts.0.net.2 | Dropout | [[2, 256]] | [2, 256] | {} |
| experts.0.net.3 | Linear | [[2, 256]] | [2, 128] | {"weight": [128, 256], "bias": [128]} |
| experts.0.net.4 | ReLU | [[2, 128]] | [2, 128] | {} |
| experts.0.net.5 | Linear | [[2, 128]] | [2, 1] | {"weight": [1, 128], "bias": [1]} |
| experts.1.net.0 | Linear | [[2, 768]] | [2, 256] | {"weight": [256, 768], "bias": [256]} |
| experts.1.net.1 | ReLU | [[2, 256]] | [2, 256] | {} |
| experts.1.net.2 | Dropout | [[2, 256]] | [2, 256] | {} |
| experts.1.net.3 | Linear | [[2, 256]] | [2, 128] | {"weight": [128, 256], "bias": [128]} |
| experts.1.net.4 | ReLU | [[2, 128]] | [2, 128] | {} |
| experts.1.net.5 | Linear | [[2, 128]] | [2, 1] | {"weight": [1, 128], "bias": [1]} |
| experts.2.net.0 | Linear | [[2, 768]] | [2, 256] | {"weight": [256, 768], "bias": [256]} |
| experts.2.net.1 | ReLU | [[2, 256]] | [2, 256] | {} |
| experts.2.net.2 | Dropout | [[2, 256]] | [2, 256] | {} |
| experts.2.net.3 | Linear | [[2, 256]] | [2, 128] | {"weight": [128, 256], "bias": [128]} |
| experts.2.net.4 | ReLU | [[2, 128]] | [2, 128] | {} |
| experts.2.net.5 | Linear | [[2, 128]] | [2, 1] | {"weight": [1, 128], "bias": [1]} |
| experts.3.net.0 | Linear | [[2, 768]] | [2, 256] | {"weight": [256, 768], "bias": [256]} |
| experts.3.net.1 | ReLU | [[2, 256]] | [2, 256] | {} |
| experts.3.net.2 | Dropout | [[2, 256]] | [2, 256] | {} |
| experts.3.net.3 | Linear | [[2, 256]] | [2, 128] | {"weight": [128, 256], "bias": [128]} |
| experts.3.net.4 | ReLU | [[2, 128]] | [2, 128] | {} |
| experts.3.net.5 | Linear | [[2, 128]] | [2, 1] | {"weight": [1, 128], "bias": [1]} |
| experts.4.net.0 | Linear | [[2, 768]] | [2, 256] | {"weight": [256, 768], "bias": [256]} |
| experts.4.net.1 | ReLU | [[2, 256]] | [2, 256] | {} |
| experts.4.net.2 | Dropout | [[2, 256]] | [2, 256] | {} |
| experts.4.net.3 | Linear | [[2, 256]] | [2, 128] | {"weight": [128, 256], "bias": [128]} |
| experts.4.net.4 | ReLU | [[2, 128]] | [2, 128] | {} |
| experts.4.net.5 | Linear | [[2, 128]] | [2, 1] | {"weight": [1, 128], "bias": [1]} |
| experts.5.net.0 | Linear | [[2, 768]] | [2, 256] | {"weight": [256, 768], "bias": [256]} |
| experts.5.net.1 | ReLU | [[2, 256]] | [2, 256] | {} |
| experts.5.net.2 | Dropout | [[2, 256]] | [2, 256] | {} |
| experts.5.net.3 | Linear | [[2, 256]] | [2, 128] | {"weight": [128, 256], "bias": [128]} |
| experts.5.net.4 | ReLU | [[2, 128]] | [2, 128] | {} |
| experts.5.net.5 | Linear | [[2, 128]] | [2, 1] | {"weight": [1, 128], "bias": [1]} |
| experts.6.net.0 | Linear | [[2, 768]] | [2, 256] | {"weight": [256, 768], "bias": [256]} |
| experts.6.net.1 | ReLU | [[2, 256]] | [2, 256] | {} |
| experts.6.net.2 | Dropout | [[2, 256]] | [2, 256] | {} |
| experts.6.net.3 | Linear | [[2, 256]] | [2, 128] | {"weight": [128, 256], "bias": [128]} |
| experts.6.net.4 | ReLU | [[2, 128]] | [2, 128] | {} |
| experts.6.net.5 | Linear | [[2, 128]] | [2, 1] | {"weight": [1, 128], "bias": [1]} |
| experts.7.net.0 | Linear | [[2, 768]] | [2, 256] | {"weight": [256, 768], "bias": [256]} |
| experts.7.net.1 | ReLU | [[2, 256]] | [2, 256] | {} |
| experts.7.net.2 | Dropout | [[2, 256]] | [2, 256] | {} |
| experts.7.net.3 | Linear | [[2, 256]] | [2, 128] | {"weight": [128, 256], "bias": [128]} |
| experts.7.net.4 | ReLU | [[2, 128]] | [2, 128] | {} |
| experts.7.net.5 | Linear | [[2, 128]] | [2, 1] | {"weight": [1, 128], "bias": [1]} |

## 实测阶段/可训练参数集合

```json
{
  "ordered_stages": [
    [
      "base",
      [
        0,
        0
      ]
    ],
    [
      "base",
      [
        1,
        1
      ]
    ],
    [
      "base",
      [
        2,
        2
      ]
    ],
    [
      "base",
      [
        3,
        3
      ]
    ],
    [
      "base",
      [
        4,
        4
      ]
    ],
    [
      "base",
      [
        5,
        5
      ]
    ],
    [
      "base",
      [
        6,
        6
      ]
    ],
    [
      "base",
      [
        7,
        7
      ]
    ],
    [
      "adapt",
      [
        0,
        1
      ]
    ],
    [
      "adapt",
      [
        0,
        2
      ]
    ],
    [
      "adapt",
      [
        0,
        3
      ]
    ],
    [
      "adapt",
      [
        0,
        4
      ]
    ],
    [
      "adapt",
      [
        0,
        5
      ]
    ],
    [
      "adapt",
      [
        0,
        6
      ]
    ],
    [
      "adapt",
      [
        0,
        7
      ]
    ],
    [
      "adapt",
      [
        1,
        0
      ]
    ],
    [
      "adapt",
      [
        1,
        2
      ]
    ],
    [
      "adapt",
      [
        1,
        3
      ]
    ],
    [
      "adapt",
      [
        1,
        4
      ]
    ],
    [
      "adapt",
      [
        1,
        5
      ]
    ],
    [
      "adapt",
      [
        1,
        6
      ]
    ],
    [
      "adapt",
      [
        1,
        7
      ]
    ],
    [
      "adapt",
      [
        2,
        0
      ]
    ],
    [
      "adapt",
      [
        2,
        1
      ]
    ],
    [
      "adapt",
      [
        2,
        3
      ]
    ],
    [
      "adapt",
      [
        2,
        4
      ]
    ],
    [
      "adapt",
      [
        2,
        5
      ]
    ],
    [
      "adapt",
      [
        2,
        6
      ]
    ],
    [
      "adapt",
      [
        2,
        7
      ]
    ],
    [
      "adapt",
      [
        3,
        0
      ]
    ],
    [
      "adapt",
      [
        3,
        1
      ]
    ],
    [
      "adapt",
      [
        3,
        2
      ]
    ],
    [
      "adapt",
      [
        3,
        4
      ]
    ],
    [
      "adapt",
      [
        3,
        5
      ]
    ],
    [
      "adapt",
      [
        3,
        6
      ]
    ],
    [
      "adapt",
      [
        3,
        7
      ]
    ],
    [
      "adapt",
      [
        4,
        0
      ]
    ],
    [
      "adapt",
      [
        4,
        1
      ]
    ],
    [
      "adapt",
      [
        4,
        2
      ]
    ],
    [
      "adapt",
      [
        4,
        3
      ]
    ],
    [
      "adapt",
      [
        4,
        5
      ]
    ],
    [
      "adapt",
      [
        4,
        6
      ]
    ],
    [
      "adapt",
      [
        4,
        7
      ]
    ],
    [
      "adapt",
      [
        5,
        0
      ]
    ],
    [
      "adapt",
      [
        5,
        1
      ]
    ],
    [
      "adapt",
      [
        5,
        2
      ]
    ],
    [
      "adapt",
      [
        5,
        3
      ]
    ],
    [
      "adapt",
      [
        5,
        4
      ]
    ],
    [
      "adapt",
      [
        5,
        6
      ]
    ],
    [
      "adapt",
      [
        5,
        7
      ]
    ],
    [
      "adapt",
      [
        6,
        0
      ]
    ],
    [
      "adapt",
      [
        6,
        1
      ]
    ],
    [
      "adapt",
      [
        6,
        2
      ]
    ],
    [
      "adapt",
      [
        6,
        3
      ]
    ],
    [
      "adapt",
      [
        6,
        4
      ]
    ],
    [
      "adapt",
      [
        6,
        5
      ]
    ],
    [
      "adapt",
      [
        6,
        7
      ]
    ],
    [
      "adapt",
      [
        7,
        0
      ]
    ],
    [
      "adapt",
      [
        7,
        1
      ]
    ],
    [
      "adapt",
      [
        7,
        2
      ]
    ],
    [
      "adapt",
      [
        7,
        3
      ]
    ],
    [
      "adapt",
      [
        7,
        4
      ]
    ],
    [
      "adapt",
      [
        7,
        5
      ]
    ],
    [
      "adapt",
      [
        7,
        6
      ]
    ],
    [
      "merge",
      null
    ],
    [
      "gate_domain",
      null
    ],
    [
      "gate_joint",
      null
    ]
  ],
  "expert_parameter_count": 229889,
  "gate_domain": [
    "pre_gate.0.weight",
    "pre_gate.0.bias",
    "pre_gate.2.weight",
    "pre_gate.2.bias",
    "pre_gate.4.weight",
    "pre_gate.4.bias",
    "domain_detector.weight",
    "domain_detector.bias"
  ],
  "gate_joint": [
    "pre_gate.0.weight",
    "pre_gate.0.bias",
    "pre_gate.2.weight",
    "pre_gate.2.bias",
    "pre_gate.4.weight",
    "pre_gate.4.bias",
    "domain_detector.weight",
    "domain_detector.bias",
    "gate.weight",
    "gate.bias"
  ]
}
```
