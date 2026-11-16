# 十二模型真实代码框架图

CIRM-FND 新版交互图册已实现：在项目根目录运行 `START_MODEL_ATLAS.cmd`，打开 <http://127.0.0.1:8876>。支持损失/模块交互、源码定位、自动追踪和语义变更提示。详见 [交互图册使用与维护说明](INTERACTIVE_GUIDE.md)。以下十二模型旧版图册继续保留。

共19张矢量图。入口：[离线图册](index.html)；[PDF总册](../../output/pdf/model_architecture_atlas.pdf)。

每个模型有独立ARCHITECTURE.md、SVG和PNG。复杂结构分总图、训练图、内部运算图。图上每个模块注明输入/输出维度和源码定位；文档附真实叶子模块hook表。

当前冻结训练代码保持不变；没有占用CUDA、修改模型、实验YAML或正在运行的campaign。CPU形状检查不是新smoke或原论文结果复现。

| 模型 | 实现与输入边界 | 维度/图文说明 |
|---|---|---|
| ERM | source_only_text_adaptation / article_text_only | [ARCHITECTURE.md](../../ERM/docs/ARCHITECTURE.md) |
| TextCNN | source_only_text_adaptation / article_text_only | [ARCHITECTURE.md](../../TextCNN/docs/ARCHITECTURE.md) |
| BiGRU | source_only_text_adaptation / article_text_only | [ARCHITECTURE.md](../../BiGRU/docs/ARCHITECTURE.md) |
| PlainMoE | domain_blind_adaptation / article_text_only | [ARCHITECTURE.md](../../PlainMoE/docs/ARCHITECTURE.md) |
| EANN-Text | source_only_text_adaptation / article_text_only | [ARCHITECTURE.md](../../EANN-Text/docs/ARCHITECTURE.md) |
| VREx | source_only_text_adaptation / article_text_only | [ARCHITECTURE.md](../../VREx/docs/ARCHITECTURE.md) |
| GroupDRO | source_only_text_adaptation / article_text_only | [ARCHITECTURE.md](../../GroupDRO/docs/ARCHITECTURE.md) |
| CIRM-FND | proposed_v1 / article_text_only | [ARCHITECTURE.md](../../CIRM-FND/docs/ARCHITECTURE.md) |
| MDFEND | author_core_compat_v1 / text_known_domain | [ARCHITECTURE.md](../../MDFEND/docs/ARCHITECTURE.md) |
| M3FEND | author_core_compat_v1 / text_auxiliary | [ARCHITECTURE.md](../../M3FEND/docs/ARCHITECTURE.md) |
| DEAR | DEAR-paper-reimplementation / article_text_only | [ARCHITECTURE.md](../../DEAR/docs/ARCHITECTURE.md) |
| MERMAID | MERMAID-encoder-controlled / article_text_only | [ARCHITECTURE.md](../../MERMAID/docs/ARCHITECTURE.md) |

复核：SHAPE_AUDIT.json（CPU前向）、RENDER_QA.json（图页与边线路径）、SOURCE_MANIFEST.json（源码/配置身份）；重建脚本scripts/build_architecture_atlas.py。

特别区别：CIRM混合专家特征；MERMAID混合专家概率；M3FEND是16专家产生50个LNN融合槽位，不是50独立CNN；DEAR使用768→128的本地可训练pooler且保留两阶段；MDFEND/M3FEND推理必须有已知域信息。
