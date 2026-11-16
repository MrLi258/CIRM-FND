# 模型框架与损失图：工具调研和重绘建议

调研日期：2026-11-10。依据官方项目、产品文档及本项目实际代码；此次未安装候选软件，也未声称已验证所有工具与12个模型兼容。原有图册与实验产物保留。

## 推荐选择

优先用 draw.io Desktop 制作可编辑、分面的科研图；用 torchview/现有shape hook核对结构与维度，单独核对loss梯度。若要支持长期学习，采用 React Flow + ELK 重做本地图册。Figma适合视觉精修；PlotNeuralNet适合CNN局部张量示意。工具选择不能替代语义分层与正确布局。

| 工具 | 类别与能力 | 本项目用途 | 局限与来源 |
|---|---|---|---|
| draw.io / diagrams.net Desktop | 免费开源桌面编辑器，可离线；支持可编辑图形、数学排版和SVG/PDF输出 | 论文/讲解图首选：二维模块、分支、损失卡片、多页组织 | 不会自动读懂PyTorch。保留.drawio作为源，导出图用于展示。[离线](https://www.drawio.com/docs/manual/editor/offline/)、[公式](https://www.drawio.com/docs/manual/text/math-typesetting/)、[桌面项目](https://github.com/jgraph/drawio-desktop) |
| React Flow + ELK | React Flow开源MIT交互图组件；ELK支持分层布局、端口与正交连线 | 点击模块看shape、公式与源码；按loss高亮路径；切换训练/推理视图 | 属于开发框架，需自行开发语义/界面；自动布局需调优，不能保证零交叉。[React Flow](https://github.com/xyflow/xyflow)、[自定义节点](https://reactflow.dev/learn/customization/custom-nodes)、[ELK](https://eclipse.dev/elk/reference/algorithms/org-eclipse-elk-layered.html) |
| Figma Design | 商用设计产品，组件/Auto Layout、SVG/PDF导出 | 统一12模型视觉组件、精修论文版式 | 不负责追踪模型或loss；公式可导入矢量内容；完整离线能力受限。[Auto Layout](https://help.figma.com/hc/en-us/articles/5731482952599-Toggle-on-auto-layout-in-designs)、[导出](https://help.figma.com/hc/en-us/articles/13402894554519-Export-formats-and-settings-for-static-designs)、[离线限制](https://help.figma.com/hc/en-us/articles/360040328553-What-can-I-do-offline-in-Figma) |
| torchview | MIT开源；实际前向模块/操作及张量shape，层级折叠与Graphviz输出 | 代码核验底稿、局部模块结构 | 自定义forward_from_hidden/ModelOutput需包装；训练loss需另执行目标包装，不能自动解释机制。[官方项目](https://github.com/mert-kurttutan/torchview) |
| Netron | MIT开源；查看受支持模型格式的结构与参数 | 查看导出的推理图、算子和权重 | 本项目best.pt为训练checkpoint，不等于完整可执行图；不能承诺直接还原forward、loss或训练阶段。[项目](https://github.com/lutzroeder/netron)、[PyTorch state_dict说明](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html#what-is-a-state-dict) |
| PlotNeuralNet | MIT开源，Python辅助生成LaTeX/TikZ神经网络图 | TextCNN多卷积核、特征维度变化等局部示意 | 官方示例偏CNN；不适合把所有GRL/配对/损失都画成立体块。[项目与示例](https://github.com/HarisIqbal88/PlotNeuralNet) |
| TorchVista | 交互式PyTorch前向探索，折叠层级、属性查看、图导出 | 可先试验的自动交互探索备选 | PyPI标Alpha，需先验证CIRM兼容性；仍不自动解释外部loss或训练阶段。[官方演示](https://sachinhosmani.github.io/torchvista/)、[发布信息](https://pypi.org/project/torchvista/) |

补充工具：TensorBoard适合把loss、mask、门控和梯度统计联系到训练时间轴，结构图也需提供实际输入；torchviz适合针对单个loss核对autograd连接，但其底层图容易复杂，不宜直接作为教学总图。[PyTorch TensorBoard](https://docs.pytorch.org/docs/stable/tensorboard)、[torchviz](https://github.com/szagoruyko/pytorchviz)。

Excalidraw适合讨论草图、手绘风说明，不作为此次正式论文图首选。[官方项目](https://github.com/excalidraw/excalidraw)。

## 当前图为什么难读

同一画面混合抽象模块、源码行号、长公式、输入输出清单和训练规则，缺少视觉层次；等大的大卡片和过长跨区连线使读者频繁跳读。文字虽然完整，缩到可看见全图时已不易读。推理、训练目标、梯度方向和参数共享也没有充分分开。

因此新版应保留信息，但把它安排到不同视图，而不是继续加大画布或缩小字号。主要标题使用中文，英文符号/代码名作辅助；复杂说明移到可展开区域或图旁表格。

## 画法一：论文用三联图（建议先做）

以CIRM为样板，使用平面模块与少量张量矩阵符号。每个模块主图只显示名称和关键维度。

- A：推理结构。正文→冻结encoder→H[B,L,768]→mask分解；Hc分别送入Pool→router得到g[B,5]，以及五个并行专家得到E[B,5,320]；加权融合z[B,320]→分类logit[B]。先让读者看清一次预测怎样产生。
- B：clean/perturbed双泳道。上方clean、下方perturbed，位置对应；在扰动构造端明确sg，两个forward标同一参数标识。把donor限定“同源训练batch、同标签、不同源域”；一致性连接只在两条泳道的对应输出附近出现。
- C：训练目标与梯度。六项loss分别列清输入、公式、权重、优化目标与作用参数；总目标放底部，不让六条长线穿越A/B。

冻结encoder使用锁标记；共享参数使用相同参数符号及明确说明；GRL与stop-gradient使用各自专用符号和图例，不只靠颜色表达。展示版公式应正式排版，避免将Python表达式直接塞进节点。

## 画法二：可展开的学习图册（最适合深入理解）

基于React Flow + ELK制作本地页面：首屏只展示模块总览，选择模块后侧栏显示公式、输入输出张量、真实层配置和源码。放大时逐级显示更多细节；官方有[按缩放显示信息示例](https://reactflow.dev/examples/interaction/contextual-zoom)。

新增“推理/训练/损失路径”视图。点击L_route时，仅突出g、g_tilde、有效配对mask、sg边界和参与更新的模块；其余连接淡化。点击GRL显示“前向恒等、反向变号”，而不是画成又一个不明作用的网络层。

诊断结果可作为独立开关叠加到相应模块，例如源验证mask均值、领域识别准确率、专家门控分布；必须标出数据集、checkpoint和统计范围，避免把跨run均值误当单样本结果。不把名为invariant的分支直接标成“已经得到不变表示”。

交互图与论文输出应共享一份经过代码核验的模块/shape/loss数据描述，但分别布局。React Flow的[下载示例](https://reactflow.dev/examples/misc/download-image)使用html-to-image；不能据此保证自动产出适合投稿的原生矢量PDF，需要独立导出与检查。

## 画法三：损失卡片＋参数作用表

每个loss固定六项内容：作用目的、计算输入及shape、数学公式、标量输出/权重/调度、梯度更新模块、停止梯度/冻结边界。

例如路由一致性：L_route = mean_valid JS(sg(g), g_tilde)，两侧g形状均[B,5]，输出为标量；仅有效donor anchors参与。梯度从perturbed侧更新共享mask/router，clean gate是停止梯度参照；整个扰动输入构造也停止梯度，但共享网络参数仍可更新。

下表是依据当前代码应呈现的直接目标依赖，重绘时仍应配合实际梯度核查。假设相应loss权重/调度已开启，不包含优化器weight decay等效应。

| loss | 输入/目的 | 直接作用的可训练模块 |
|---|---|---|
| L_cls | logits[B]、真假标签[B]；BCE | mask、router、专家、分类头 |
| L_s | u[B,768]、源域标签[B]；领域CE | mask、specific领域头 |
| L_a | GRL(c)[B,768]、源域标签[B]；领域CE | mask经反向梯度、invariant领域头正常梯度 |
| L_route | sg(g)、g_tilde[B,5]；JS | perturbed侧共享mask、router |
| L_pred | sg(P)、P_tilde[B,2]；JS | perturbed侧共享mask、router、专家、分类头 |
| L_sp | g[B,5]；样本熵均值减平均门控熵 | mask、router |

所有项均不更新当前冻结encoder。专门化目标允许负值；不要用“必须大于零”的通用loss图例误导。所有域标签和donor均属于训练辅助输入，纯正文推理图不引入目标域信息。

## 画法四：按模型机制选择图形，而非全部套一个模板

- ERM/TextCNN/BiGRU：紧凑横向结构图；TextCNN局部用并行卷积核，BiGRU明确双向序列与聚合。
- EANN/VREx/GroupDRO：共享编码分类主干，重点展开各自领域对抗、跨域风险方差、域权重更新；避免让相同网络被画成三种不同架构。
- PlainMoE/CIRM/MDFEND/M3FEND：专家、路由及融合对齐排布，醒目标明纯正文、已知域、额外特征输入的协议边界。M3FEND必须保留memory与LNN融合的实际含义。
- DEAR/MERMAID：结构图之外增加阶段时间轴，注明每阶段训练/冻结模块、checkpoint传递和对应loss。完整核心阶段不可因简化版式而省略。

比较模型时复用公共主干的视觉组件，新增模块/不同loss用强调色；消融视图显示关闭了哪个连接或目标，不重复展示几十张几乎相同的图。

## 交付与验收建议

先完成CIRM一套样板：三联图、六张loss卡片、一个可展开局部页面，再复用设计到其他模型。无需先购买商用软件。

保留可编辑源、SVG/PDF展示版、模块shape和loss元数据、代码hash对应关系。draw.io公式由MathJax排版，导出SVG/PDF不等于保留原生可编辑数学对象；.drawio才是编辑源。SVG富文本可能存在foreignObject兼容问题，Figma/Office使用前应核验。[draw.io导出](https://www.drawio.com/docs/manual/export/export-diagram/)、[SVG文字兼容](https://www.drawio.com/docs/manual/export/svg-export-text-problems/)。Figma也应保留.fig，图形转轮廓的展示文件不代替编辑源。

验收重点：常用屏幕宽度下总览可读；线条不穿节点或公式；符号/颜色/阶段图例一致；点击loss能看清完整有效路径；原始尺寸与打印缩放均检查；公式、shape、参数共享、sg/GRL及训练/推理边界与真实代码对应。自动排版和视觉漂亮均不替代这些检查。
