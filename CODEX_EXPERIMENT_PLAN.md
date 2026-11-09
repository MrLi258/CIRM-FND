# ThinkThesisModelFrame：基线与 CIRM-FND 实验工程实施计划

版本：1.1（本机硬件适配版）　｜　修订日期：2026-11-08　｜　执行对象：本地项目中的 Codex

本版按用户提供的截图补充：RTX 5060 Ti 16 GB、Ryzen 5 9600X（6 核 12 线程）、32 GB RAM、Windows 64 位、NVMe SSD，D 盘约 100.8 GiB 可用。主要更新第 3 节的环境／资源策略及对应配置、命令和验收；12 个模型范围与 CIRM 核心公式保持不变。下列 batch 与预算是本机的保守启动方案，仍须通过实际 CUDA 与完整训练步骤校准，不代表已经在用户电脑上测过显存或速度。

## 0. 任务说明与交付边界

### 0.1 项目位置

用户已经创建的项目根目录为：

```text
D:\course_files\mentor_group\graduate_paper\experiments
```

已存在的文件为：

```text
CIRM-FND/CIRM-FND_Method_学术论文初稿.pdf
```

本文件是**待执行的实施计划**，不是已经完成训练的报告。文中的脚本、配置与命令，是执行本计划时需要创建并验证的接口；不能假定它们现在已经存在。

### 0.2 总目标

在上述根目录中，按照“一种模型一个文件夹”的方式，搭建统一、可复用的假新闻检测实验工程。完成以下闭环：

1. 从已核实的作者公开来源获取至少一份真实文本数据；主选 Weibo21。
2. 实现本计划列出的基线及 CIRM-FND，而不是只下载仓库、创建空目录或编写伪代码。
3. 每个具备条件的模型在真实数据和真实预训练权重上完成短训练、源域验证、checkpoint 保存与恢复。
4. 实现严格区分已知领域检测与未知领域泛化的实验协议、正式训练配置及汇总脚本。
5. 对尚缺原论文资产的模型，交付明确命名的适配实现与差异说明；无法完成的部分如实列为阻塞项。

默认本次执行到**全部可执行模型的真实数据 smoke、CIRM 关键消融 smoke、一个源域 pilot，以及完整正式实验入口可用**。不默认启动全部领域 × 全部随机种子 × 全部超参数的长时间训练。

### 0.3 必须保护的现有内容

- 先读取项目内现有 `AGENTS.md`、README 和已有代码；遵守现有有效项目约定，不覆盖它们。
- 保留现有 `CIRM-FND` 文件夹与 Method PDF，记录 PDF 的 SHA-256；不得移动、重命名、替换或自动改写。
- 先提取并阅读该 PDF 的公式、变量定义和训练流程。本文将这些内容转为工程契约，并明确补充数值稳定性、padding 等细节。
- 如果 PDF 与本文出现实质性架构差异，先写入 `CIRM-FND/docs/METHOD_ALIGNMENT.md`，说明页码、原式、实现选择和影响；不能静默换成更容易写的网络。未能确定的组件标记 `assumption_pending`，继续完成不受影响的工作。
- 不把真实数据、预训练权重、训练产物上传到公开仓库。下载失败或运行受阻时记录真实原因，不编造数据、指标或成功日志。
- 不替用户开通付费计算、发送邮件、提交数据申请或改变系统级 Python/CUDA；可在项目内创建独立环境与缓存。

### 0.4 四个不同的完成层级

| 状态 | 所需证据 | 能说明什么 |
|---|---|---|
| `implemented` | 网络、损失、训练入口、配置齐全，无占位实现 | 工程代码完整 |
| `synthetic_unit_passed` | 关键公式、形状、梯度测试通过 | 局部机制正确 |
| `real_data_smoke_passed` | 真实数据、真实权重、优化更新、验证、保存恢复全部完成 | 模型可以实际运行 |
| `full_run_completed` | 完成预定正式划分、训练预算与种子 | 具有正式实验结果 |

另设独立字段 `paper_result_reproduced`，默认 `false`。只有原数据、实现和协议均对齐并实测核对后，才可以声称复现原论文结果。不得用 smoke 的高低 F1 判断代码是否合格，也不得承诺 CIRM 必然优于基线。

## 1. 模型范围：12 个目录，按任务属性分组

本轮“所有基线”限定为下面有明确来源、与本项目有关且可在已得数据上建立运行闭环的清单，不无限扩展到综述中提到的每篇论文。

### 1.1 第一组：纯新闻正文 DG 主比较，优先完成

| 文件夹 | 注册名 | 实现性质与目的 | 初次数据 | 必须交付 |
|---|---|---|---|---|
| `ERM/` | `erm` | 预训练编码器＋有效 Token 均值池化＋线性分类器 | Weibo21 | 真实数据 smoke |
| `TextCNN/` | `textcnn` | 与 MoE 中单个专家同结构的文本 CNN 对照 | Weibo21 | 真实数据 smoke |
| `BiGRU/` | `bigru` | 参考 M3FEND 作者仓库中的文本 BiGRU，按公共接口适配 | Weibo21 | 真实数据 smoke |
| `PlainMoE/` | `plain_moe` | 参考 MDFEND 的专家结构，使用不依赖领域 ID 的内容路由 | Weibo21 | 真实数据 smoke |
| `EANN-Text/` | `eann_text` | 参考 M3FEND 仓库的 EANN 文本实现，仅在源领域间做 GRL | Weibo21 | 真实数据 smoke |
| `VREx/` | `vrex` | VREx 风险方差目标的文本适配 | Weibo21 | 真实数据 smoke |
| `GroupDRO/` | `groupdro` | GroupDRO 源域风险重加权的文本适配 | Weibo21 | 真实数据 smoke |
| `CIRM-FND/` | `cirm_fnd` | 按用户 Method 实现的新模型及消融 | Weibo21 | 完整模型＋消融 smoke |

上述模型在测试时只接收新闻文本及其 tokenizer 输出，不能要求目标域标签、评论、图片或传播图。领域标签可用于源域训练监督。

`VREx` 与 `GroupDRO` 默认使用 ERM 的同一网络作为基础，以区分训练目标的影响；另外提供 `backbone=plain_moe` 控制配置。结果必须写成 `ERM+VREx`、`PlainMoE+VREx` 等实际组合，不能把不同网络混成同一行。

`EANN-Text` 已承担源领域对抗基线的作用，不再把完全相同的一套网络另命名为 DANN 来重复计数。原始 EANN 的多模态任务和原始 DANN 的目标域适应设定，不等同于本项目的纯文本 source-only 适配。[S2][S7]

### 1.2 第二组：原版已知领域运行检查

| 文件夹 | 注册名 | 保留的原始机制 | 数据与协议 | 结果位置 |
|---|---|---|---|---|
| `MDFEND/` | `mdfend` | 领域 embedding＋内容门控＋多个 CNN 专家 | Weibo21 作者原始 split | `seen_domain_reference` |
| `M3FEND/` | `m3fend` | 多视图、领域记忆及作者要求的完整辅助特征 | M3FEND En-3 作者完整特征包及原始 split | `auxiliary_input_reference` |

MDFEND 的门控使用已知领域信息，不能给从未训练的目标域分配随机 embedding 后宣称完成了原版 DG 评估。M3FEND 还使用预计算情绪、风格和评论相关特征，不能通过填零替代这些特征后仍称为原版模型。[S1][S2]

这两个目录都属于计划交付范围，但结果与纯正文 DG 主表分开。M3FEND 的附加字段、领域记忆初始化若存在真实缺项，记录该模型的阻塞项，不阻塞第一组。

### 1.3 第三组：2025 年近期比较，补全工程后运行

| 文件夹 | 注册名 | 必须保留的机制 | 默认实现口径 |
|---|---|---|---|
| `DEAR/` | `dear` | 多粒度编码、双表示、交叉扰动、refinement 两阶段训练 | `DEAR-paper-reimplementation` |
| `MERMAID/` | `mermaid` | 单域专家、源域间适配、专家参数合并、MoE 门控 | `MERMAID-encoder-controlled`，zero-shot |

这两项需要认真补齐，并在统一数据上进行真实 smoke；它们不属于“克隆后原命令即可稳定复现”的承诺。DEAR 公开仓库只提供有限模型代码，MERMAID 缺少本项目可以直接复用的完整特征生成链。[S3][S4][S5][S6]

对于这些模型，可复用同一数据规范和评估代码，但必须保留专属多阶段训练器。不能为了统一 `train_step` 而删掉核心训练阶段。

### 1.4 暂不要求搭建的项目

在 `reports/DEFERRED_MODELS.md` 记录，而不是创建假的可运行模型：

- MEDAG：当前没有核实到可直接使用的完整作者实现；不能用名字相似的仓库冒充。
- DHEM-FND：此前核查时核心模型文件缺失；执行时可复查，只有资产补齐才扩展范围。
- EDDFN、MMoE、MoSE 原版：测试时依赖已知领域专属模块，不作为本轮 DG 必建项。
- DualEmotion、StyleLSTM 以及图／多模态方法：输入假设不同，当前不另外扩展目录。
- PHEME 与 DEAR 论文中英文 COVID 版本的精确复现：任务标签或版本尚需核对，不阻塞 Weibo21 主线。

## 2. 项目组织与公共接口

### 2.1 根目录组织

| 路径 | 用途 |
|---|---|
| `README.md` | 安装、数据准备、模型分组、运行入口 |
| `CODEX_EXPERIMENT_PLAN.md` | 本计划，保持可追踪版本 |
| `STATUS.md` | 实施进度、完成证据、下一步、阻塞项 |
| `pyproject.toml` | 项目公共依赖与包配置 |
| `requirements-lock.txt` | 实际验证环境的依赖锁定 |
| `common/` | 公共数据、编码器、模块、采样器、训练框架、指标与日志 |
| `configs/` | 数据源、模型注册表、实验 suite、共享训练 profile |
| `scripts/` | 环境检查、下载、规范化、划分、批量运行与汇总入口 |
| `tests/` | 防泄漏及关键机制测试 |
| `data/raw/` | 只读保存的作者原始数据文件 |
| `data/processed/` | 分开的 DG／原版参考数据视图，以及按 sample_id 对齐的辅助特征 sidecar |
| `data/splits/` | 不同协议的不可变划分清单 |
| `pretrained/` | 共享 tokenizer、模型权重及版本说明 |
| `cache/` | 可重建的 tokenization／冻结特征缓存 |
| `third_party/` | 固定版本作者代码、许可、引用；不直接在此修改实现 |
| `reports/` | 数据审计、来源审计、状态矩阵、指标汇总 |
| 第 1 节的 12 个目录 | 各模型代码、配置、说明、运行产物 |

### 2.2 每个模型目录的最小内容

每个模型建立 `README.md`、`PROVENANCE.md`、`model.py`、`loss.py`、`train.py`、`evaluate.py`、`configs/`、`docs/`、`outputs/`。多阶段方法增加 `trainer.py`。简单模型的 `loss.py` 可以显式调用公共损失，不必重复抄写。

目录名允许连字符，Python 注册名使用下划线；不要通过 `import CIRM-FND` 导入。采用注册表按文件路径加载，或在模型目录下设置合法的 `src/cirm_fnd/` 子包。选择其中一种后全项目统一。

每个 `train.py` 和 `evaluate.py` 是调用公共能力的薄入口。数据转换、划分、评价与设备管理不能在 12 个目录中各复制一份。

每次运行写入：

```text
<模型目录>/outputs/<dataset>/<protocol>/<target-or-seen>/<profile>/<run_stage>/<seed>/<run_id>/
```

### 2.3 模型与训练器契约

纯正文 DG 模型的推理接口统一为：

```python
forward(input_ids, attention_mask, return_aux=False) -> ModelOutput
```

- `input_ids`：形状 `[B,L]` 的整数 Token ID。
- `attention_mask`：同形状的有效位置标记。
- `ModelOutput.logits`：形状 `[B]` 的未经过 Sigmoid 的二分类 logit。
- `ModelOutput.aux`：可选中间量；没有某种中间量的基线无需伪造它。
- 标签和源领域 ID 属于训练 batch 的监督信息，不能成为主 DG 推理必须的输入。
- `predict_texts(texts)` 必须能只根据字符串列表给出预测。

MDFEND、M3FEND 参考轨道可使用独立 `ReferenceBatch`，明确包含领域 ID 和所需辅助特征；注册表必须拒绝把它们误放入 `dg_main` suite。

训练器至少分为 `SingleStageTrainer`、`DEARTrainer`、`MERMAIDTrainer`。它们共享日志、checkpoint 与评估接口，不强制共享全部优化步骤。

### 2.4 来源与运行身份

每个模型的 `PROVENANCE.md` 和机器可读注册项至少记录：

```yaml
model_id: plain_moe
paper_model_name: MDFEND
implementation_variant: domain_blind_adaptation
source_kind: author_code_adapted
upstream_repository: https://github.com/kennqiang/MDFEND-Weibo21
upstream_commit: a4da063132ef47c8d66de679e425e6f8833fdf65
protocol: weibo21_lodo_v1
input_scope: article_text_only
requires_domain_at_inference: false
uses_target_data_during_training: false
publication_reproduction_status: not_claimed
```

实际运行另记录当前项目代码版本或相关源文件 hash、完整配置 hash、数据与划分 hash、编码器 revision、随机种子和设备。不能只记录“使用最新代码”。

## 3. 环境与预训练模型

### 3.1 环境建立

1. 检查 Windows/WSL/Linux、Python 版本、可用内存、磁盘、GPU 和驱动；写 `reports/ENVIRONMENT.json` 及对应可读说明 `reports/ENVIRONMENT.md`。
2. 优先复用项目已有且兼容的环境；否则在项目内创建 `.venv`。Python 3.11 可作为候选起点，但以实际依赖验证结果为准。
3. 根据当前设备与 PyTorch 官方安装说明选择 CPU 或 CUDA wheel，不猜测 CUDA 版本，不执行系统级驱动安装。[S10]
4. 公共依赖控制在 PyTorch、transformers、huggingface-hub、numpy、pandas、scikit-learn、PyYAML、tqdm、pytest、pypdf；Parquet 功能启用时增加 pyarrow。
5. 不直接安装旧仓库中整份过时依赖。必要的第三方算法依赖逐项核查，保留算法等价的兼容性修复记录。
6. 验证后锁定真实可用的版本，保存安装命令与 `pip freeze`。不能预先把未经测试的一组版本称为稳定环境。

本机已确认使用 RTX 5060 Ti；环境选择同时执行第 3.5 节的 Blackwell 兼容检查，不能仅按旧论文 requirements 安装。

### 3.2 默认编码器

| 数据语言 | 统一 DG 编码器 | 说明 |
|---|---|---|
| 中文 | `hfl/chinese-roberta-wwm-ext` | 通过 `AutoTokenizer`、`AutoModel` 加载；其配置属于 BERT 架构，不按名字强制调用 RoBERTa 类 |
| 英文 | `FacebookAI/roberta-base` | 英文统一控制配置；不因此声称恢复了 DEAR 或 MERMAID 原始编码器 |

这两个模型都有公开模型页面。[S8][S9] 首次成功获取时记录实际 revision，后续使用固定快照。已有匹配的完整本地权重可直接复用。

作者仓库中只有配置和词表时，不能认定已经有预训练权重。不得在权重下载失败后悄悄随机初始化并报告真实模型通过。

### 3.3 设备与缓存

- 使用 `torch.device` 和 `.to(device)`；不写死 `.cuda()` 或 `cuda:0`。
- Windows 默认 `num_workers=0`，保留 `if __name__ == '__main__':`；路径使用 `pathlib`，配置相对项目根解析。
- matched 轨道首轮冻结编码器，且在整个模型进入 `train()` 后仍保持编码器 `eval()`。`requires_grad=False` 本身不会关闭 dropout。`upstream_compat_v1` 另显式记录是否保留作者的冻结 encoder dropout 行为；保留随机 dropout 时不能复用确定性 hidden-state 缓存。
- 冻结缓存保存 Token 级 `H` 与 attention mask；CIRM 不能只使用句向量缓存。MERMAID 可在相同编码结果上确定性池化为文档向量。
- 缓存键包含文本 hash、清洗版本、tokenizer 与 encoder revision、最大长度、特殊 Token 规则和 dtype。
- 一旦编码器微调，禁用冻结 hidden-state 缓存。单 GPU 上顺序训练模型，避免同时启动多个大模型进程。

### 3.4 已确认的本机配置与适用范围

以下来自用户截图，启动时仍由 doctor 读取实时状态；报告不要抄录无关的设备 ID、产品 ID 或主机标识。

| 项目 | 已确认配置 | 本项目的实施决定 |
|---|---|---|
| 独立 GPU | NVIDIA GeForce RTX 5060 Ti，16.0 GB 专用显存 | 单张 NVIDIA GPU 训练；按设备名称和 CUDA 查询结果定位设备 |
| 其他 GPU | AMD Radeon 集成显卡 | 不作为第二张 CUDA 训练卡，不与 NVIDIA 组成混合多卡训练 |
| CPU | AMD Ryzen 5 9600X，6 核 12 线程 | 数据预处理与分词可本地完成，训练进程保持串行 |
| RAM | 32 GB，系统显示约 31.1 GB 可用总量 | 分块转换和按需读取特征；不将所有模型及所有缓存同时常驻内存 |
| 存储 | NVMe SSD，C/D 是同一物理磁盘上的分区 | 数据、权重、缓存优先放项目所在 D 盘，避免另外在系统默认缓存重复下载 |
| D 盘剩余 | 108,206,477,312 字节，约 100.8 GiB，界面显示 100 GB | 本轮项目占用软预算 60 GiB，并至少保留 25 GiB 空闲；运行时重新检测 |
| 系统 | Windows 64 位 | 优先原生 Windows＋项目虚拟环境；不把迁移 WSL 作为前置任务 |

截图中 GPU 的 31.6 GB 总显示值包含约 15.6 GB 共享系统内存；训练容量按 **16 GB 专用显存**规划。截图时已用约 1.8 GB 专用显存、11.9 GB RAM 是瞬时状态，不能当作永久可用额度。

基于模型结构的可行性判断：这套设备适合搭建全部已列工程、执行真实 smoke，并开展冻结编码器的本地正式实验；短序列的编码器微调可进入实测阶段。具体 batch、耗时和全部多折 campaign 的完成时间需实测后确定。无需因这套配置而删减 CIRM 的五个专家、扰动路径或核心损失。

### 3.5 RTX 5060 Ti 的环境兼容与验收

NVIDIA 官方表将 RTX 5060 Ti 列为 compute capability 12.0（通常写作 sm_120）；PyTorch 2.7 开始引入 Blackwell 支持及 CUDA 12.8 构建。[S20][S21] 因此，旧仓库的 PyTorch 1.8 或任意旧 CUDA wheel 不能直接作为本机 GPU 环境。

环境选择规则：

1. 优先检查已有环境是否能通过下述真实 CUDA 测试；满足要求即可复用。
2. 新建环境时，以 Python 3.11 为候选起点，选执行时官方稳定版中明确支持该 GPU 的 **Windows CUDA 构建**，优先 CUDA 12.8 或更新且与驱动兼容的发行包。记录完整 torch 版本及 CUDA 构建，不能只检查版本号 `>=2.7`。
3. 官方 Previous Versions 页面提供 PyTorch 2.7.1 的 Windows CUDA 12.8 安装方式。这是已核实存在的兼容备用起点，不代表当前最优版本或已经在本机测试通过。[S22]
4. 本项目按需安装纯文本依赖；没有实际依赖时不额外安装 torchvision、torchaudio、第三方 FlashAttention 或编译扩展。首轮使用 eager，不要求 torch.compile。
5. `nvidia-smi` 的 CUDA 数字表示驱动可支持的 CUDA 版本信息，不能代替 `torch.version.cuda`，也不要求它与 wheel 的运行时版本字符串完全相同。[S23]
6. 不自动升级系统显卡驱动或安装整套 CUDA Toolkit。若当前驱动与可选官方 wheel 不兼容，报告精确原因；CPU 可继续独立开发检查，但不把 GPU 验收记为通过。

`doctor.py --verify-cuda` 至少执行：

- 记录 GPU 名称、compute capability、torch/CUDA/cuDNN/驱动版本、总专用显存、当前可用显存和 BF16 支持检测。
- 实际执行 CUDA FP32 矩阵乘法、Conv1d 前向／反向，以及至少两次 AdamW 更新，检查有限梯度与参数变化；测试后 synchronize，使异步错误暴露。
- 首次 optimizer.step 必须包含在测试内，不能仅看 forward 峰值。
- BF16／FP16 路径在使用前各按需要执行实际算子验证。
- `torch.cuda.is_available()`、设备枚举、架构列表只作为诊断信息，不能代替算子运行通过；随后仍需真实 encoder 与完整 CIRM smoke。

选设备时枚举 CUDA 设备并匹配名称，不根据 Windows“GPU 0/GPU 1”直接推断 PyTorch 编号。保存 `reports/HARDWARE_CHECK.json` 和 `reports/HARDWARE_CHECK.md`。

本机硬件配置下，GPU suite 的 `device=auto` 应解析到已验证的 RTX 5060 Ti。CUDA 不可用时输出 GPU 阶段阻塞，不能悄悄改用 CPU 后仍按 GPU 预算和状态报告；CPU 开发测试使用明确的 `device=cpu` 与独立记录。

### 3.6 本机 batch、长度与精度起始表

保持最大长度 128、五个专家和原定义的 CNN 窗口。以下都是待实测的起始值，原作者参考轨道的长度仍按其配置保留。

| 阶段 | 编码器／输入 | Weibo21：8 源域 | En-3：2 源域 | 精度与用途 |
|---|---|---:|---:|---|
| 冻结 encoder 特征提取 | 在线编码、分批写缓存 | 提取 batch 16，稳定后可试 32 | 同左 | 首轮 FP32 编码、FP16 存储；与训练逻辑 batch 独立 |
| 核心模型 smoke | 冻结在线或已验收缓存 | 每域 m=2，总 B=16 | 每域 m=8，总 B=16 | 下游 FP32，先查公式与梯度 |
| 冻结 encoder pilot／正式起点 | 验收后的 Token 缓存 | 每域 m=4，总 B=32 | 每域 m=16，总 B=32 | FP32 起步，验证后可单列统一 AMP 配置 |
| 端到端微调起点 | 在线编码，禁用冻结缓存 | 每域 m=1，总 B=8 | 每域 m=4，总 B=8 | 优先验证 BF16 AMP，稳定后可试总 B=16 |
| MDFEND／M3FEND 参考 smoke | 各自作者输入与长度 | 按参考数据与配置 | 按参考数据与配置 | 训练 batch 16 起步；必要时降至 8，保存适配记录 |
| DEAR／MERMAID | 各阶段自身输入契约 | 逐阶段测量 | 逐阶段测量 | 不把核心单阶段 batch 机械套给单域专家等阶段 |

核心单阶段 DG 模型必须先按各自完整路径测量，再在同一个比较 suite 内采用共同可行的 batch。预算允许时可以调大；不能只给 CIRM 改逻辑 batch 后仍声称与其结构对照完全一致。

精度实现要求：

- FP16 缓存是存储格式，不能直接让 FP32 Conv1d 与半精度输入发生 dtype 冲突；加载 batch 后转为本次计算 dtype。
- 微调 AMP 优先在 `is_bf16_supported()` 与实际算子测试均通过后使用 BF16；不支持时选择经验证的 FP16＋GradScaler，或 FP32。[S24]
- BCE／CE、JS、熵和风险聚合使用稳定的 FP32 计算；FP16 的梯度先 unscale 再裁剪。保存与恢复 scaler 状态。[S24]
- 不把非零 dropout、专家数或序列长度的改变当成硬件优化悄悄加入。降低正式最大长度属于另一个实验条件，应为整个对应比较组单列配置。
- Windows smoke 使用 `num_workers=0`；若数据供给确实成为瓶颈，先测 2 个 worker 再决定，不能直接为 12 线程 CPU 开 12 个 worker。开启 CUDA 数据传输时可试 pin_memory，并检查系统内存。
- CPU 数值线程起始限制为 6；该值为本项目初值，按实际 CPU 占用和数据吞吐再调整。

### 3.7 显存校准与逻辑 batch 的正确缩放

新增 `scripts/calibrate_resources.py`。它仅使用当前 fold 的 source_train 工程子集，不读取正式 target 分数。

每个候选 batch 必须完成至少 3 个完整训练 step，包括全部开启的损失、CIRM clean／perturbed 两路及 optimizer 更新。DEAR 逐阶段、MERMAID 各阶段分别校准；校准使用临时模型状态，正式 smoke／训练从声明的 seed 和初始化重新开始。

记录 `max_memory_allocated`、`max_memory_reserved`、当前全设备可用显存、RAM、数据传输与训练耗时；计时同步 CUDA。allocator 统计与全设备可用量是不同信息，不能只看一种数值。[S25]

本机起始资源规则为：本训练进程峰值 reserved 软上限 12 GiB，尽量保留至少 2 GiB 的全设备可用余量，以容纳 Windows 桌面及其他应用波动。这是调度阈值，不是保证不会 OOM 的精确显存预测。

不足时按顺序处理：

1. 确认只有一个模型训练进程，释放上一次运行已经结束的对象；不擅自结束用户其他程序。
2. 冻结 profile 优先分离 encoder 预提取与下游训练，避免不必要地让整份预训练模型一直占 GPU。
3. 核心 DG 保持所有源域在同一逻辑 batch，按整数减少每域 m，例如 Weibo21 的 m=4→2→1；同一 matched suite 采用共同调整后的值。
4. 微调可启用经过验证的 AMP；如果启用 encoder gradient checkpointing，单列配置并测试开启前后梯度路径，不改变损失定义。
5. 仍无法容纳最小合法 batch 时，明确报告该 profile 的资源阻塞；保留可运行的 frozen 轨道。

**普通梯度累积不等价于把任意小 batch 拼成原先的大逻辑 batch。** VREx 的跨域风险方差、GroupDRO 的域权重更新、CIRM 的 batch 路由熵与 donor 配对都有 batch 语义。默认 `gradient_accumulation_steps=1`；以后若启用，累积单位必须是完整的多源域逻辑 batch，各项非线性聚合按第 6.3 节定义，并保存实际配置，不能虚报恢复了原始 B。

### 3.8 32 GB RAM 与约 100 GiB 可用磁盘的管理

资源预算是本项目的调度上限而非实测占用：

| 项目 | 本轮策略 |
|---|---|
| 系统 RAM | 训练进程及其 worker 合计先以 12 GiB 为软预算，尽量保留至少 6 GiB 系统可用内存；触及阈值时停止新并行工作并改为分块读取 |
| 项目磁盘 | 整体软预算 60 GiB；启动下载、缓存或新 run 前检查预计增量，D 盘至少保留 25 GiB 空闲 |
| Token 特征缓存 | 软预算 12 GiB，按分块文件／memmap 读取，不为每个模型、fold、seed 复制同一冻结表示 |
| 活跃训练产物 | 初始软预算 25 GiB；单 GPU、单 fold 顺序执行，记录每阶段资产大小 |
| 模型权重与环境 | 共享的固定 encoder/tokenizer 各保存一套；安装和下载也计入总预算 |

冻结特征缓存的复用前提是 encoder 权重、eval 模式、预处理、tokenizer、长度、隐藏层选择和 dtype 全部一致。可复用同一条样本的确定性表示，但读取始终按当前 fold 的 train/val/test 权限进行；target 表示只在最终评估阶段生成或读取，不参与训练统计。

每个模型声明 `encoder_cache_contract`。ERM、TextCNN、BiGRU、PlainMoE、CIRM 等在接口匹配时可复用所需 Token H；DEAR 默认保留在线编码，只有证明完整输出契约与梯度关系仍正确的受控版本才启用缓存，不能仅凭“多粒度”名称猜测其需要哪些隐藏层。原版 profile 若保留随机 encoder dropout，同样不使用固定 H 缓存。

缓存前后在源验证小子集对比输出；FP16 存储引入的舍入差异采用明确容差并记录。不同缓存路径必须在结果身份中可查。冻结缓存阶段使用 no_grad，重新训练时保留 mask、Router、专家及其他可训练模块的正常反向。

checkpoint 采用以下保存策略：

- frozen 轨道：共享 encoder 快照存一份；每个 run 的 best/last 保存全部下游参数、需要的 optimizer／随机状态、专属 memory 和 encoder 精确引用及 hash。恢复时重新加载该共享 encoder，严格核对身份与下游 key 完整性。按实际参数来源与更新范围决定保存集合，不按 `bert.*` 等名字一概排除；DEAR 等方法新建／训练的 pooler 即使位于 encoder 对象内部也必须保存。
- finetune 轨道：encoder 已更新，必须保存对应的完整已训练权重及续训所需状态，不能套用 frozen 的“只存头部”策略。
- MERMAID 的专家资产按 fold 和 lineage 管理；本轮不并行训练并常驻所有源域专家。
- 不为每个 epoch 额外保留一份完整 encoder；保留计划要求的 best/last 和必要阶段资产。
- 如果所有正式微调运行都长期保留完整 checkpoint，100 GiB 可能不足。逐 run 估算后再启动队列，达到预算就报告；不自动删除既有最佳模型或用户数据来腾空间。

### 3.9 本机硬件配置文件与新增产物

Codex 创建 `configs/hardware/local_rtx5060ti_16gb.yaml`，独立于算法 profile。起始语义如下，实际探测值另存 resolved 配置：

```yaml
hardware_profile: local_rtx5060ti_16gb
expected_gpu_name: NVIDIA GeForce RTX 5060 Ti
device_selection: cuda_by_name
expected_dedicated_vram_gib: 16
max_concurrent_trainers: 1
gpu_peak_reserved_soft_limit_gib: 12
gpu_free_headroom_gib: 2
cpu_num_threads: 6
num_workers_smoke: 0
num_workers_after_benchmark: 2
host_process_memory_soft_limit_gib: 12
host_available_headroom_gib: 6
project_disk_soft_limit_gib: 60
disk_free_floor_gib: 25
feature_cache_soft_limit_gib: 12
active_checkpoints_soft_limit_gib: 25
encoder_extract_batch_start: 16
frozen_smoke_logical_batch_target: 16
frozen_formal_logical_batch_target: 32
finetune_logical_batch_target: 8
gradient_accumulation_steps: 1
frozen_compute_dtype: float32
encoder_cache_storage_dtype: float16
finetune_amp_preference: bf16_after_probe
```

输出 `HARDWARE_CHECK`、`RESOURCE_CALIBRATION`、`RUNTIME_ESTIMATE` 三类报告，包含实测环境、每个模型／阶段实际 batch、dtype、缓存模式、耗时与内存峰值。预算不符合时给出具体阻塞阶段，不给出未经实测的“几个小时跑完”承诺。

正式耗时估计分别计算编码／缓存准备、实际优化步数×实测每步时间、验证、checkpoint 与多阶段额外开销；不能用一个 CIRM smoke 的耗时直接乘全部模型数量。

## 4. 数据获取与规范化

### 4.1 主数据：Weibo21 作者公开处理版

固定来源：[MDFEND-Weibo21](https://github.com/kennqiang/MDFEND-Weibo21)，commit：

```text
a4da063132ef47c8d66de679e425e6f8833fdf65
```

下载以下固定版本文件：

```text
https://raw.githubusercontent.com/kennqiang/MDFEND-Weibo21/a4da063132ef47c8d66de679e425e6f8833fdf65/data/train.pkl
https://raw.githubusercontent.com/kennqiang/MDFEND-Weibo21/a4da063132ef47c8d66de679e425e6f8833fdf65/data/val.pkl
https://raw.githubusercontent.com/kennqiang/MDFEND-Weibo21/a4da063132ef47c8d66de679e425e6f8833fdf65/data/test.pkl
```

此前可用性审计已读取到的锁定信息如下；执行时必须重新校验：

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| train.pkl | 2,047,281 | `abdf5d89b3481798f602c1943ae674b007aabdac5f9db70c36d1463624844cd3` |
| val.pkl | 676,018 | `16f8b4c3b492cd592720f69ba3a3afdddc1765a3c5d8331386fed9ef82eb2b4a` |
| test.pkl | 665,319 | `41f3b3f23e783ed89bd09d25af5388cc0e26848a02f0f8f2eb8684d2eed98cab` |

作者仓库区分公开处理 splits 与需要申请的原始数据。[S1] 本工程先使用这些已公开处理文件，不把原始数据申请作为前置步骤。

`content`、`label`、`category` 是主字段。包含“无法确定”等记录，需要记录过滤结果；不能把文件总行数直接当成九领域有效样本数。

固定领域映射及本快照的计数如下，后续在每折内另做源域连续编号。这里的计数是仅去除“无法确定”后、尚未执行本项目额外 DG 去重的计数：

| 原始类别 | 规范名称 | raw label=0 | raw label=1 |
|---|---|---:|---:|
| 科技 | science | 143 | 93 |
| 军事 | military | 121 | 222 |
| 教育考试 | education | 243 | 248 |
| 灾难事故 | disasters | 185 | 591 |
| 政治 | politics | 306 | 546 |
| 医药健康 | health | 485 | 515 |
| 财经商业 | finance | 959 | 362 |
| 文体娱乐 | entertainment | 1000 | 440 |
| 社会生活 | society | 1198 | 1471 |
| 合计 | 九个有效领域 | 4640 | 4488 |

本轮对固定文件的静态数据解析得到上述逐域计数，与 MDFEND 论文 Table 1 的 real／fake 列逐项吻合，因此这份快照的映射可设为 `raw 0→real 0`、`raw 1→fake 1`，证据类型为 `paper_table_exact_per_domain_match`。[S18] 三份原文件合计 9592 条，其中“无法确定”464 条，过滤后为 9128 条。执行时复核 hash 与该表后即可确认映射，不需要凭文本内容猜测。

### 4.2 补充数据：M3FEND released En-3 processed snapshot

固定来源：[M3FEND](https://github.com/ICTMCG/M3FEND)，commit：

```text
f16b29d43fda59092aa1ff677a81442dda4512f8
```

固定地址：

```text
https://raw.githubusercontent.com/ICTMCG/M3FEND/f16b29d43fda59092aa1ff677a81442dda4512f8/data/en/en.zip
```

此前审计读取的压缩包大小为 `97681591` 字节，内部包含 `train.pkl`、`val.pkl`、`test.pkl`。未在此预填 ZIP SHA-256；执行时计算真实值并写入清单，不能编造。领域为 `gossipcop`、`politifact`、`COVID`，统一规范化为小写名称。

- 纯正文 DG 仅使用 `content`、`label`、`category`。
- M3FEND 参考运行所需情绪、风格、评论相关预计算字段单独保存 sidecar，不能丢弃后再补零。
- 保留作者原始 split。它用于英文补充实验，不等于 DEAR 的精确原数据版本；不要与 M3FEND 的中文 Ch-9 快照混淆。
- 压缩包只提取已预期的数据成员，转换后训练统一读取 JSONL／Parquet。

### 4.3 下载与转换约定

`scripts/download_data.py` 需要幂等：已存在且 hash 匹配则跳过；中断可重新下载到临时文件，校验后再替换完成文件。保存 URL、commit、字节数、hash、时间及数据说明。

Hash 不匹配时检查错误页面、截断文件与版本，不擅自改变预期 hash。只对锁定来源的 pickle 做一次独立转换，不在训练循环中反复加载 pickle。若旧 pandas 格式确需兼容环境，建立单独转换环境，不降级全部训练环境。

规范记录至少包含：

```text
sample_id, text, label_raw, class_id, label_fake, domain_raw, domain,
original_split, text_sha256, group_id, dataset_version
```

`sample_id` 由数据版本、原始 split 和原始行号确定；不能依赖每次随机重排后的位置。

转换后建立两个明确的数据视图，不能用一份已去重表恢复作者原始 split：

- `reference_records`：保留原始正文字符串、原始 split 和作者规定的过滤逻辑，保存完整辅助字段的 sidecar；不自动套用 DG 的全局去重与跨域隔离。
- `dg_records`：使用本计划的规范文本、去重和 quarantine 规则。

每个视图具有独立版本与 hash，manifest 明确写 `data_view`。sidecar 必须按 `sample_id` 对齐，不能在过滤或排序之后继续按旧行号拼接。

### 4.4 标签语义验证

本项目目标约定为 `real=0, fake=1`，但**不能假定上游 pickle 已经使用这个映射**。

逐数据源查找作者说明、预处理代码、带语义的指标命名，结合正式论文计数核对，将证据与映射写入 `label_mapping.json`。计数应注明过滤条件；仅因一篇新闻“看起来像假新闻”不能作为映射依据。

当前两条数据路线已有可用证据：Weibo21 使用第 4.1 节固定快照与论文九域计数对应；M3FEND 论文第 3.1 节明确 1 表示 fake、0 表示 real，其作者 loader 直接读取整数 label，没有反转。[S17][S19] 对锁定版本先据此核验并写入 `raw 0→real 0, raw 1→fake 1`，下述未定语义分支仅是输入版本或核验结果不一致时的兜底。

字段契约如下：`class_id` 始终是可训练的整数 0/1 类别编码，映射自 `label_raw`；`label_fake` 只有在真假语义验证后才赋为 real=0、fake=1，否则为 null。加载器必须显式选择 `label_mode=verified_fake` 或 `numeric_debug`；前者令训练标签 y 取 `label_fake`，后者令 y 取 `class_id`，不能把 null 传给 BCE。所有 `domain×label` 分层和同标签配对使用当前运行统一选择的 y。

如果语义暂未确认，允许 `numeric_debug` 做工程 smoke，预测列只能叫 `p_class1`，状态为 `label_semantics_unresolved`；不得标成假新闻概率、正式 FND 语义实验或论文复现完成。映射确认后重新冻结对应 manifest，正式运行必须使用 `verified_fake`。工程 suite 可自动选择已验证语义或显式记录 numeric_debug，正式 suite 不允许自动降级。

### 4.5 清洗与去重

- 默认只做 Unicode NFC、统一换行和首尾空白处理；保留数字、实体、否定词、标点和大小写信息。
- 不把领域、标签、原始文件名拼接进模型输入。
- 空文本、缺标签、未知领域记录到 quarantine，保留原因与原始 ID。
- 相同规范文本、同域同标签：DG 数据保留确定性代表，保存合并的来源 ID。
- 相同规范文本存在冲突标签：整组隔离，不投票改标签。
- 相同规范文本跨多个域：DG 主数据中整组隔离，避免同文跨域泄漏。
- 近重复先生成审计候选；如启用自动清理，规则与阈值必须在正式结果产生前固定，并重新生成全部模型共用的 manifest。
- 原版参考轨道保留作者 split 及其过滤逻辑；不悄悄套用 DG 去重后仍宣称数据原样一致，重复情况单独报告。

必须输出 `data_audit.json`、`domain_label_counts.csv`、`dedup_report.jsonl`、`quarantine.jsonl`、`label_mapping.json`。数据集整理阶段可按固定规则检查重复和标签质量；训练与模型选择程序不得据此接触目标样本进行优化。

## 5. 实验协议：先确定划分，再训练

### 5.1 三个协议标识

| 标识 | 用途 | 可用信息 |
|---|---|---|
| `upstream_seen_domain` | 原 MDFEND／M3FEND 参考检查 | 官方 split、已知领域，必要时完整辅助特征 |
| `weibo21_lodo_v1` | 九个主题领域留一泛化 | 训练源域；目标域仅最终测试 |
| `en3_m3fend_lodo_v1` | 英文三领域留一泛化 | 两个源域训练，剩余领域测试 |

DG 数据池由规范化的公开处理样本构成，保留原始 split 来源，但另生成 DG manifests。九领域主题泛化与事件泛化不是同一概念；没有事件 ID 时不能声称已保证事件完全隔离。

### 5.2 每个 DG fold 的规则

指定一个领域为目标域后：

1. 该域有效样本全部组成 `target_test`，不参加任何训练或验证选择。
2. 其余领域组成源域池，在每个 `domain × label` 层内按 group 分约 80% `source_train`、20% `source_val`。
3. 固定 `split_seed=2021`。模型训练种子改变时不重新划分数据。
4. 本折源域映射为 `0..D_s-1`；`D_s` 为源领域数。目标域辅助训练 ID 为 `-1`，不能输入源域 embedding 或领域交叉熵。
5. 分类训练、GRL、donor、领域记忆、标准化、数据驱动特征变换和专家合并都只使用 `source_train`。
6. `source_val` 用于早停与模型选择；不用于 CF donor，也不能回流到优化器更新。
7. `target_test` 只由独立最终评估命令读取，不出现在每个 epoch 的验证循环中。

样本不足导致无法分层时，不应静默改用可能泄漏的划分。记录具体层计数，采用事先定义的最小样本规则并标记；如某域最终只有单类，AUROC 输出 null 并解释，不强造另一类。

### 5.3 划分文件

每折目录保存：

```text
manifest.json
source_train.ids
source_val.ids
target_test.ids
source_domain_mapping.json
```

`manifest.json` 记录数据版本、数据视图及其 hash、清洗版本、规则、split seed、源／目标域、三份 ID 文件 hash、group 规则和标签映射 hash。所有模型必须复用同一份对应清单。

默认 smoke/pilot 固定 Weibo21 的 `politics` 为外层保留域，但 smoke/pilot **只访问其余源域的 train/val**。正式训练之前没有必要反复读取该目标域的模型分数。

### 5.4 源域验证和调参

默认以源验证集的逐域 Macro-F1 平均值选择 checkpoint。平局先选验证 BCE 更低者，再选较早 epoch。阈值默认 0.5；如研究阈值优化，只能在源验证集选择并冻结。

可选的 `source_dev_holdout` 必须从外层源域再留一个域，不使用真正目标域。只有外层至少有三个源域时才启用；En-3 外层仅有两个源域，默认不使用这种嵌套留域，以免只剩一个训练域使跨域 donor 失效。

正式 campaign 开始前锁定数据版本、搜索空间、搜索预算和选择规则。可以做预注册的多折评估，但不能观察某个目标域分数后针对它调参再把同一结果称为未见测试。

## 6. 统一训练 profile 与公平对照

### 6.1 三类 profile

| Profile | 编码器 | 网络／训练约定 | 结果用途 |
|---|---|---|---|
| `matched_frozen_v1` | 冻结且 eval | 相同编码器、最大长度、清洗与选择协议；单阶段模型统一采样 | 首轮 DG 主比较 |
| `matched_finetune_v1` | 统一允许微调 | 相同解冻方式与编码器学习率预算 | 后续 DG 补充比较 |
| `upstream_compat_v1` | 按作者实现记录 | 尽量保留作者结构与原 split，修复工程兼容问题 | 原版运行检查 |

不同 profile 分表。不能只微调 CIRM、让所有基线使用固定特征后宣称结构改进；不能用不同 tokenizer、文本长度或数据清洗带来的收益解释新模块。

`profile` 表示模型与训练控制条件；另用 `run_stage=smoke|pilot|formal` 表示预算和用途。smoke/pilot 不是新的架构 profile。日志、输出路径和汇总同时记录两者，正式表只接收 `run_stage=formal`。

模型注册表声明 `supported_profiles`。当前 MERMAID 受控适配使用冻结文档特征，只进入 matched_frozen_v1；不能把同一固定特征版本自动列为端到端微调。若以后设计它的微调变体，应单独说明阶段、资产和对照。DEAR 的统一微调配置也需验证各阶段参数更新集合后再启用。

### 6.2 主比较的起始配置

这些值是明确、可执行的初始默认值，不是已经调优的结果：

| 项目 | 默认值 |
|---|---|
| 最大长度 | 128，包含有效特殊 Token |
| 专家数 | 5，dense MoE，全部专家执行 |
| CNN 窗口 | `[1,2,3,5,10]` |
| 每窗口通道 | 64，单专家输出 320 维 |
| 匹配 CNN 激活 | ReLU，遵循 CIRM Method；作者原版配置另保留 |
| 匹配 CNN／MoE 分类头 | 线性输出 1 个 logit，默认 dropout=0.0 |
| mask／router 隐藏维度 | 各 128 |
| 优化器 | AdamW |
| 冻结编码器时头部学习率 | `3e-4` |
| 微调轨道编码器学习率 | `2e-5`，头部 `3e-4` |
| weight decay | `0.01`，记录 bias／归一化参数豁免规则 |
| 梯度裁剪 | 全局范数 1.0 |
| 初始正式最大 epochs | 20，源验证 patience 5 |
| 训练随机种子 | `[2021,2022,2023]` |
| 固定划分种子 | `2021` |

对多阶段模型，不把“20 epochs”机械理解为完全相同成本；单独记录每阶段 epochs、更新步数与总计算量。

### 6.3 域平衡采样

单阶段 DG 主比较默认每个逻辑 batch 包含所有 `D_s` 个源域，每域抽取相同的 `m` 个样本。因此 `B=D_s×m`。本机按第 3.6 节为不同数据与 run_stage 设置 m：例如 Weibo21 frozen smoke 为 m=2，frozen pilot／正式起点为 m=4，微调起点为 m=1；En-3 对应 m=8、16、4，使总 B 分别为 16、32、8。CPU 备用 smoke 可 m=1。资源探测后锁定各比较组配置，OOM 的处理遵循第 3.7 节。

- 域内保持自然类别采样，除非某个 suite 事先统一声明类别平衡。
- 小域循环重采样时记录策略；每 epoch 步数定义为 `ceil(N_train/B)`，其中 `N_train` 为源训练样本数。
- 单阶段 matched 模型使用同一采样协议。VREx 和 GroupDRO 每次都能得到各源域风险。
- 多阶段模型遵循其阶段定义：MERMAID 单域专家预训练只取该源域，源域对适配只取算法规定的域集合；不能为了统一 batch 把单域专家训练成混域专家。记录 `phase_domain_subset`、阶段 sampler 与预算，所有子集仍限定在当前 fold 的 source_train。需要联合源域训练的阶段再采用相应域平衡采样。
- 梯度累积由若干完整逻辑 batch 组成；熵和风险方差在每个逻辑 batch 内计算，不能误称它们是在拼接后的大 batch 上计算。
- 若显存限制导致改变采样语义，另建 profile，不悄悄改变单个模型的对照条件。

### 6.4 作者实现与匹配结构的差异

MDFEND 作者 CNN 的实际激活、分类 MLP、长度和冻结 encoder dropout 行为，与我们统一匹配配置可能不同。逐项记录，原版轨道保留；PlainMoE、TextCNN 与 CIRM 使用同一个共享 CNN 实现和分类头约定。

BiGRU、DEAR、MERMAID 保留自身有意义的结构差异，但编码器、数据和评估尽量受控；报告参数量和训练预算，不伪称所有模型完全等参数。

## 7. CIRM-FND：必须实现的计算与梯度契约

### 7.1 变量从哪里来

对当前源域 batch，`B` 为样本数，`L` 为 padding 后长度，`h` 为编码器隐藏维度，`K=5` 为专家数，`h_e=320` 为单专家输出维度。`D_s` 是本折源领域数。

样本 `i` 的文本为 `x_i`，真假标签为 `y_i`，源域编号为 `d_i`。tokenizer 产生 `input_ids_i` 和有效位置向量 `a_i∈{0,1}^L`；有效长度为 `ℓ_i=Σ_t a_it`，清洗后必须大于零。

这里 y_i 来自第 4.4 节加载器确定的监督字段：正式实验为 label_fake，numeric_debug 仅用于语义未定的工程检查。其余公式在二类编码下相同，报告名称随模式变化。

编码器 `E_θ` 输出 Token 表示，先将 padding 归零：

\[
H_i=E_\theta(x_i)\odot a_i[:,\mathrm{None}]
\in\mathbb R^{L\times h}.
\]

符号 `⊙` 表示逐元素乘法，单列 mask 在隐藏维度上广播。`sg(·)` 在后文表示停止梯度。以下所有线性层的权重和偏置均为模型注册参数，由优化器更新；编码器是否更新由 profile 决定。

### 7.2 Token 软掩码与互补分支

掩码网络参数为 `W_m1∈R^(128×h)`、`b_m1∈R^128`、`w_m2∈R^128` 和标量 `b_m2`：

\[
m_{it}=a_{it}\,\sigma\left(w_{m2}^{\top}\tanh(W_{m1}H_{it}+b_{m1})+b_{m2}\right).
\]

将各 `m_it` 堆成 `M_i∈R^(L×1)`，定义：

\[
H_i^c=M_i\odot H_i,\qquad H_i^s=(1-M_i)\odot H_i,
\]
\[
c_i=\frac1{\ell_i}\sum_tH_{it}^c,\qquad
u_i=\frac1{\ell_i}\sum_tH_{it}^s.
\]

`c_i` 是候选不变表示，`u_i` 是候选领域相关表示；二者形状都是 `[h]`。池化分母使用有效 Token 数，而不是 mask 权重之和。

不在被标量 mask 缩放后的 Token 上随手追加 LayerNorm，因为按向量重新归一化可能抵消 mask 缩放。所有额外模块都要有 Method 对应或显式适配说明。

### 7.3 源领域监督

定义两个领域分类器 `Q_s`、`Q_c`，输入维度 `h`，输出 `D_s` 个 logits。初始均可用 `h→128→D_s` 的 MLP，中间 ReLU。

\[
r_i^s=Q_s(u_i),\qquad r_i^c=Q_c(\operatorname{GRL}(c_i)).
\]

\[
\mathcal L_{\mathrm{dom},s}=\frac1B\sum_i\operatorname{CE}(r_i^s,d_i),\qquad
\mathcal L_{\mathrm{dom},c}=\frac1B\sum_i\operatorname{CE}(r_i^c,d_i).
\]

GRL 前向为恒等，向其输入反传时乘 `-1`；领域分类器自身仍最小化交叉熵。损失中两项都用正权重。GRL 系数固定 1，通过外部 `lambda_adv` 调度强度，避免重复反转或重复缩放。

### 7.4 不依赖领域 ID 的路由和专家

Router 是 `h→128→K` 的 MLP，得到：

\[
g_i=\operatorname{softmax}(W_{g2}\operatorname{ReLU}(W_{g1}c_i+b_{g1})+b_{g2})
\in\mathbb R^K.
\]

其中 `W_g1,b_g1,W_g2,b_g2` 是 Router 的可训练参数。`g_ik` 表示样本 `i` 对专家 `k` 的权重。

每个专家 `T_k` 使用同结构、独立参数的 TextCNN：窗口 `[1,2,3,5,10]` 各 64 个卷积核，ReLU 后做有效窗口最大池化，再拼接得到：

\[
e_{ik}=T_k(H_i^c,a_i)\in\mathbb R^{h_e},\qquad
z_i=\sum_{k=1}^{K}g_{ik}e_{ik}.
\]

分类头使用线性层，输出标量 `s_i`，预测概率与二类向量为：

\[
s_i=w_o^{\top}z_i+b_o,\qquad
p_i=\sigma(s_i),\qquad P_i=(1-p_i,p_i).
\]

`w_o∈R^h_e`、`b_o` 为分类参数；工程中直接向 `BCEWithLogitsLoss` 传 `s_i`：

\[
\mathcal L_{\mathrm{cls}}=\frac1B\sum_i\operatorname{BCEWithLogits}(s_i,y_i).
\]

这里执行所有专家，是 dense MoE；不加入 top-k 稀疏路由，也不把专家数解释为已验证的语义分工。

matched 轨道的共享 CNN、mask、Router 和分类头默认均不加 dropout，使两路 JS 主要测量本计划的表示扰动。若以后启用下游 dropout，应对同一 anchor 的 clean／perturbed 路径显式共享随机 mask，并另记配置；独立 dropout 会在 α=0 时也制造预测差异。微调 encoder 时两路复用同一次编码输出 H，不重复采样 encoder dropout。

### 7.5 Padding 与短文本的统一处理

卷积窗口只允许有效 Token 进入正常最大池化。对有效长度不足某一窗口宽度 `w` 的文本，保留一个“有效文本＋右侧零填充至 w”的窗口作为明确的短文本策略；不让纯 padding 窗口或全 `-inf` 池化产生错误。

共享 CNN 实现至少保证：输入总长度不小于最大窗口 10；追加 padding 不改变 eval 模式下的输出；每个样本的有效长度与窗口有效性独立计算。TextCNN、PlainMoE、CIRM 使用同一策略。

tokenizer 固定 `padding_side=right`，断言 attention mask 是有效前缀加零后缀。对窗口 w，长度 ℓ_i≥w 时有 ℓ_i−w＋1 个有效窗口；长度 ℓ_i<w 时只保留从索引 0 开始的一个补零窗口，不按整批最大长度误计。

### 7.6 同标签跨源域 donor

对 anchor `i`，合法 donor `j(i)` 满足：

\[
d_{j(i)}\ne d_i,\qquad y_{j(i)}=y_i,\qquad j(i)\in\mathrm{source\_train}.
\]

初始实现优先从当前逻辑 batch 中选择，并复用其已计算表示。配对使用独立、可保存的随机生成器，固定 seed 可重现。

当前 batch 没有 donor 时，可跳过该 anchor 的一致性损失并记录；不要自动改成异标签、source_val 或目标域 donor。可选增强方案是从本折训练索引池取同标签跨域样本实时编码，必须单独记录额外编码成本。

定义有效配对集合 `V={i:存在合法 donor}`。`V` 为空时一致性损失为设备一致的零标量，主分类仍继续训练。不能因缺 donor 返回 NaN 或跳过整个 batch。

### 7.7 反事实扰动与停止梯度

对有效 anchor，独立采样 `α_i∼Uniform(0,α_max)`，起始 `α_max=0.2`。将 donor 的 `u_j(i)` 复制到所有位置，得到 `1_L u_j(i)^T∈R^(L×h)`，其中 `1_L` 是长度 L 的全一列向量。

\[
\widetilde H_i=a_i[:,\mathrm{None}]\odot\operatorname{sg}\left[
H_i^c+(1-\alpha_i)H_i^s+
\alpha_i(1-M_i)\odot(\mathbf1_Lu_{j(i)}^\top)
\right].
\]

最后乘 attention mask 是明确的实现修正：否则在原先为零的 padding 位置也会注入 donor 向量。将此修正写入 `METHOD_ALIGNMENT.md`。

`sg` 只截断扰动构造对 clean／donor 表示的梯度。随后调用同一套掩码、Router、专家和分类器：

```python
clean = model.forward_from_hidden(H, attention_mask, return_aux=True)
perturbed = model.forward_from_hidden(H_tilde, attention_mask, return_aux=True)
```

两路共享参数。扰动分支不再调用预训练编码器，也不能整体包在 `torch.no_grad()` 中。得到与 clean 分支同义的 `M_tilde,H_c_tilde,c_tilde,g_tilde,e_tilde,z_tilde,P_tilde`。

在这个停止梯度约定下，CF 项直接训练共享的下游网络，不通过扰动构造更新编码器；微调轨道的编码器仍由主任务和领域损失更新。

### 7.8 一致性与专家分工损失

对两个概率向量 `v,w`，定义 `b=(v+w)/2`，以及：

\[
\operatorname{KL}(v\|b)=\sum_jv_j\log(v_j/b_j),\qquad
\operatorname{JS}(v,w)=\tfrac12\operatorname{KL}(v\|b)+\tfrac12\operatorname{KL}(w\|b).
\]

一致性采用 clean 分支停止梯度的参照：

\[
\mathcal L_{\mathrm{route}}=\frac1{|V|}\sum_{i\in V}\operatorname{JS}(\operatorname{sg}(g_i),\widetilde g_i),
\]
\[
\mathcal L_{\mathrm{pred}}=\frac1{|V|}\sum_{i\in V}\operatorname{JS}(\operatorname{sg}(P_i),\widetilde P_i).
\]

概率熵定义为 `H(v)=-Σ_j v_j log(v_j)`，batch 平均门控为 `g_bar=(1/B)Σ_i g_i`，专家分工正则为：

\[
\mathcal L_{\mathrm{sp}}=\frac1B\sum_i H(g_i)-H(\bar g).
\]

该正则可以为负，不应在测试中要求所有损失非负。所有 KL／JS／熵在 float32 中计算，使用统一 `eps=1e-8` 防止 log(0)，必要时 clamp 后重新归一化。

### 7.9 总目标与起始调度

\[
\mathcal L=\mathcal L_{\mathrm{cls}}
+\lambda_s\mathcal L_{\mathrm{dom},s}
+\lambda_a\mathcal L_{\mathrm{dom},c}
+\lambda_{\mathrm{cf}}(w_r\mathcal L_{\mathrm{route}}+w_p\mathcal L_{\mathrm{pred}})
+\lambda_{\mathrm{sp}}\mathcal L_{\mathrm{sp}}.
\]

启动值设 `lambda_specific=0.1`、`lambda_adv=0.1`、`lambda_cf=1.0`、`route_weight=1.0`、`prediction_weight=1.0`、`lambda_specialization=0.01`，均为未调优初值。

- 正式配置：第 1 个 epoch 只做分类预热；第 2—3 个 epoch 线性增加辅助损失系数至设定值，之后固定。调度保存至 checkpoint。
- 完整模型 smoke：关闭预热，立即开启全部损失，确保少量步骤确实覆盖机制。
- 每个日志同时保存各项原始值、权重和加权贡献，避免“开关为开但整个 smoke 权重仍为零”。

### 7.10 方法解释与诊断

标量 mask 将同一 Token 向量分成两个互补缩放结果；它本身不能证明识别了独立因果因素。因此报告应称为候选不变／领域相关表示，并用实验验证。当前 Method 的因果动机通过表示处理和扰动实现，不能把它描述为已经学习并识别了真实因果图。

每个训练阶段至少记录：mask 均值和分位数、每个专家平均权重、样本路由熵、平均路由熵、合法 donor 比例、扰动相对范数、两项 JS、clean／perturbed 预测差异、各损失与梯度范数。

小 JS 可能来自常量门控、mask 接近全 1 或扰动过弱，不能单独作为有效性证据。后续 probe 应在冻结的 `c/u` 上另训练简单领域／标签分类器，只用源 train/val，辅助检查信息泄漏与退化。

## 8. 各基线的具体搭建任务

### 8.1 ERM、TextCNN、BiGRU

- ERM：同一编码器，按 attention mask 均值池化后线性输出，matched 配置默认 dropout=0.0，训练目标为 BCE。
- TextCNN：使用第 7 节公共 CNN，单专家输出 320 维，分类头与 PlainMoE、CIRM 一致。
- BiGRU：参考 M3FEND 作者基线；使用有效长度 packing 或等价 mask，双向 GRU 后有效位置池化。可将每方向 hidden size=256 作为适配初值；记录与参考代码的维度、池化差异，不称为原论文精确复现。
- 三者均使用公共 tokenizer、源域划分和指标；不引入正文以外的信息。

### 8.2 PlainMoE

这是最重要的结构控制：K 个公共 TextCNN 专家输入未解耦 `H`；Router 输入有效均值池化的原始 `H`，经 `h→128→K` 的 MLP、softmax 得权重。融合与分类头同 CIRM。

保留 K=5，不使用领域 embedding、CF、领域辅助头和分工正则。说明这不仅是“运行原 MDFEND”，而是采用其 MoE 思路的 domain-blind 匹配适配；内容池化也明确采用本计划定义。

另提供 `PlainMoE+GRL(z)` 配置，将源域对抗作用于可训练专家融合后的 z，作为容量较匹配的控制；测试该领域损失对专家及 Router 确有梯度，并记录其作用位置与 CIRM 的差异。冻结 encoder 时若直接对原始 mean(H) 做 GRL，其上游没有可训练模块，无法形成有效对抗更新；必须避免这种实现。它属于同目录变体，不另计一个论文模型。

### 8.3 EANN-Text

参考 M3FEND 的 `models/eann.py` 文本分类和领域判别路径，按本折 `D_s` 设置领域头。分类损失＋正权重领域 CE＋GRL，域监督只来自源域。

GRL 必须接在可训练的文本特征模块之后，单独回传领域损失时验证特征模块实际收到梯度；不能误接冻结 encoder 的直接输出。

标记 `text_only_source_domain_adaptation`，测试移除领域判别路径；不使用未标注目标文本。保留作者基线代码中的有意义结构，记录与原 EANN 的多模态完整版本的区别。

### 8.4 VREx

令 `R_d` 为当前逻辑 batch 内第 d 个源域的平均 BCE，`R_bar=(1/D_s)Σ_d R_d`，实现：[S11][S15]

\[
\mathcal L_{\mathrm{VREx}}=\bar R+
\lambda_{\mathrm{rex}}\frac1{D_s}\sum_d(R_d-\bar R)^2.
\]

采用总体方差即 `unbiased=False`，不让大域按样本数量隐式占优。起始 penalty 系数 1.0；可预热后启用，调度明确写入配置。

默认直接按此公式实现，不复制 DomainBed 的视觉数据管线。若沿用其 penalty 切换时重置优化器等额外行为，必须配置化并记录，否则不宣称实现细节完全一致。

### 8.5 GroupDRO

维护源域权重向量 `q∈R^D_s`，初始化 `q_d=1/D_s`。每步根据停止梯度的域风险更新：[S11][S16]

\[
q_d\leftarrow q_d\exp(\eta\,\operatorname{sg}(R_d)),\qquad
q_d\leftarrow q_d/\sum_jq_j,\qquad
\mathcal L_{\mathrm{DRO}}=\sum_dq_dR_d.
\]

起始 `eta=0.01`。使用 log 权重或等价稳定形式避免溢出，保存并恢复 q。所有源域每步均有样本；目标域不进入 q 的索引。

### 8.6 MDFEND 原版参考

固定官方 commit；保留领域 embedding、作者门控、CNN 和分类 MLP，使用公开原 split。逐项修复绝对路径、设备写死、保存目录创建返回值被误当路径等工程问题，保持算法说明可追踪。

确认本地 encoder 权重齐全、未知类别过滤正确。第一轮只用官方 train/val 的分层子集进行 smoke；保持所有已配置域都有训练样本。完整原 split 性能是另一个运行阶段，不将原论文分数直接拷入结果。

### 8.7 M3FEND 完整输入参考

使用第 4.2 节 En-3 的完整特征包。先断言各记录实际字段、向量长度与有限值；当前作者代码的英文情绪拼接维度预期为 190，风格维度 32，编码维度 768，相应记忆输入 990。以实际文件和源码核对为准，不能只凭字段名假定形状。[S2][S14]

保持作者 `memory_num=10` 时，每个配置域至少需要 10 条可用于初始化的训练样本。推荐 smoke 抽取每域 64 条，共约 192 条训练；每域 16 条官方 val，共约 48 条验证，覆盖类别，batch 16。数量不足时明确调整样本量，不偷偷把记忆原型数降为 1。

当前源码需重点修复并在 provenance 中记录：

1. `dataset` 从入口到 Trainer、Model 的显式传参，消除未定义变量与构造参数不匹配。
2. LNN 权重在 reshape／device 操作后仍然是注册的 `nn.Parameter`，出现在 optimizer 与 state_dict 中。
3. 普通 Python dict 存储的领域 memory 显式保存与恢复，或按正确生命周期注册 buffer；不能仅保存常规 state_dict 后丢失 memory。
4. `.cuda()` 写死、无条件 `squeeze()` 对 batch=1 的形状问题。
5. KMeans／领域原型初始化只使用官方训练子集，固定随机种子，不使用 val/test。

验收必须包含**新进程加载模型与 memory 后评估**。不能只在原训练进程里验证，因为那会掩盖 memory 未保存的问题。

最佳权重与 memory 必须来自同一次源验证改进时刻，保存 memory 的独立深拷贝，验证／测试阶段禁用 memory 写入。LNN 权重除注册正确外，还要获得有限梯度并发生实际更新。特征归一化增加零范数保护；KMeans 显式设置并记录 `random_state` 与 `n_init`（初始可取 10）。含 BatchNorm 的训练分支避免单样本尾批，eval 仍需支持 batch=1。

### 8.8 DEAR：论文实现与公开代码变体分开

先读取论文全文及作者 `model.py`，建立 `DEAR/docs/EQUATION_CODE_MAP.md`：逐项对应多粒度编码、两个表示生成器、判别器、交叉扰动、refinement、各阶段参数冻结／更新集合。[S3][S4][S13]

必须交付：

- `configs/dear_paper_adain.yaml`：按论文的 AdaIN 交叉扰动与两阶段训练实现，使用统一数据，显示名为 `DEAR-paper-reimplementation`。
- `configs/dear_public_gaussian.yaml`：保留当前公开模型文件实际启用的 Gaussian 扰动，用于源码核对；显示名为 `DEAR-public-code-variant`，不默认占主表另一行。
- `DEARTrainer`：显式管理各阶段优化器与参数更新，保存阶段状态，保证恢复后能继续。

已知注意点包括本地预训练路径、固定设备、固定类别／领域维度、未声明依赖及部分维度常量。按本折源域数参数化，不能只修改最后分类器就假定整网兼容。

不能以 CIRM 的软 mask＋GRL 代替 DEAR 的 refinement 学习，也不能删除难写的阶段而继续使用完整模型名称。细节确实无法由论文与代码确定时，工程可采用显式默认并标记 `assumption_pending`；主表纳入条件是机制核对通过。

Smoke 必须分别触发初始表示学习、交叉扰动和 refinement，记录每阶段实际更新的参数；仅第一阶段能训练不算完整 DEAR 跑通。

### 8.9 MERMAID：编码器受控的 zero-shot 实现

读取论文与作者实现，建立 `MERMAID/docs/STAGE_MAP.md`，对应：单域专家训练→已知源域间适配→相关专家合并→门控训练→未知域预测。[S5][S6]

本项目优先运行 `MERMAID-encoder-controlled`：用统一 encoder 的有效 Token 均值向量作为输入，记录替换了作者预计算 DeBERTa 特征；输入维度从实际 encoder config 读取，不固定为 1024。完整原环境复现待确切 checkpoint、池化方式和数据版本核实后再增加配置。

保留原文专家网络、源域适配、参数合并与门控学习的核心流程，将代码中固定五域／A—E 编号改为从 manifest 读取。实际专家数由算法与源域数决定，不强行设成 CIRM 的 K=5。

- 每个外层 fold 独立生成专家资产，checkpoint 写明训练域、适配域、数据 ID hash、父模型 lineage、合并系数和阶段。
- 所有专家及其祖先训练数据都必须是当前 fold 的 source_train；加载时检查元数据，不能只看文件名有没有目标域字母。
- 门控只用源域训练数据；使用源验证选 checkpoint。零样本主实验不启用 few-shot 目标域样本。
- 如果专家合并需要权重选择，在源域内部完成；不以目标分数选择合并方式。
- 取消硬编码每类抽取 150 条等不适合小域的划分方式，按统一源域 manifest 取样并记录适配。
- 修复实际配置名与 README 命令不一致、未显式声明环境变量、领域数断言等工程问题。

Smoke 允许每个阶段只执行少量更新，但必须实际产生单域专家、适配专家、合并资产、门控 checkpoint，并验证 lineage 无目标域。删掉适配或合并后只剩普通 MoE 的版本不能称为完整 MERMAID。

## 9. CIRM 消融与研究问题

消融写在 `CIRM-FND/configs/ablations/`，复用同一模型实现，以配置开关控制，不复制多个 trainer。

### 9.1 必需的递进对照

| 配置名 | Token 分解与两个域损失 | 预测一致性 | 路由一致性 | 专家分工正则 |
|---|---|---|---|---|
| `disentangled_moe` | 开 | 关 | 关 | 关 |
| `prediction_consistency` | 开 | 开 | 关 | 关 |
| `routing_consistency` | 开 | 开 | 开 | 关 |
| `full` | 开 | 开 | 开 | 开 |

PlainMoE 是外部起点。必须将“加入路由一致性”与“加入分工正则”拆成两个独立增量，否则无法把差异归因于 Router 约束。

### 9.2 其他需要提供配置的控制

- `no_domain_adversary`：仅 `lambda_adv=0`，保留其余机制。
- `no_domain_supervision`：两个领域损失均为零，其余不变。
- `route_only_consistency`：仅路由 JS，关闭预测 JS。
- `no_specialization`：完整模型去掉分工正则，等价关系应与递进配置核对。
- `unmasked_expert_input`：Router 仍看 c，专家改看 H；检验专家输入处理。
- `unmasked_router_input`：专家仍看 Hc，Router 改看原始 H 的有效均值；检验路由输入处理。
- `alpha_zero_diagnostic`：仅用于机制诊断；在确定性 eval 条件下扰动应退化为原表示，不作为有效增强方法。

首轮对四个递进配置执行真实 smoke。其他配置完成构建与机制检查，后续正式 ablation suite 再全部运行。

### 9.3 正式实验要回答的问题

1. CIRM 相对 PlainMoE 的未知域收益是否跨种子、跨领域稳定？
2. 解耦、预测一致性、路由一致性、分工正则分别贡献多少？
3. Router 是否只是退化为近似常量？mask 是否塌缩？
4. 有效 donor 数量与扰动幅度是否足以训练该机制？
5. 收益在统一冻结和统一微调编码器条件下是否都存在？
6. 相同源域信息下，是否优于简单 GRL、VREx、GroupDRO？
7. 英文三域实验是否支持迁移结论，还是主要受到数据来源差异影响？

工程完成后，这些问题仍需要实验回答，不能预先写结论。

## 10. 必须实施的验证

### 10.1 公共与协议测试

测试用于消除具体风险，不为每个简单层堆砌重复用例：

1. DG 的 train/val/test sample ID、group ID 不相交，目标域不在源训练集合。reference 轨道检查与作者 split 一致并报告原有重复，不能为满足 DG 测试而暗改作者 split。
2. 一份 manifest 被所有比较模型使用；修改训练 seed 不改变划分。
3. 标签映射是显式数据文件，不是不同 loader 中各自猜测。
4. 主 DG 模型推理不需要领域 ID；reference 模型误入主 suite 时明确拒绝。
5. loss、梯度、预测均有限；概率范围合法；batch=1 的 eval 可用。
6. checkpoint 在新进程中恢复后对同一验证样本输出一致，容差按 dtype 指定。
7. 冻结 encoder 参数保持不变且处于 eval；至少一个预期可训练参数发生实际更新。
8. GroupDRO 的 q、M3FEND 的 memory、DEAR 的阶段、MERMAID 的 lineage 等专属状态均保存恢复。

另用固定 CPU 小样本对公共单阶段训练器做一次短续训核对：连续若干步，与中途保存、加载后继续到同样步数相比较；检查下一 batch ID、donor／alpha、loss 调度和参数在容差内一致。DEAR／MERMAID 额外核对恢复后的阶段和依赖资产。不要求正式 GPU 运行逐位一致，也不为所有简单基线重复昂贵测试。

### 10.2 CIRM 关键测试

| 测试 | 通过条件 |
|---|---|
| 互补分解 | 有效位置上 Hc＋Hs 与 H 数值相等 |
| padding | 原表示和扰动表示的无效位置均为零；追加 padding 不改变 eval 输出 |
| α=0 | 关闭全部 dropout 后 H_tilde=H，两路门控和预测相等 |
| GRL | 输入梯度反向，领域头参数梯度方向保持正常 CE；系数不重复作用 |
| CF 梯度 | 单独回传 CF，不经构造更新 clean/donor hidden；共享下游网络收到预期梯度 |
| donor | 每个配对均同标签、跨源域，且来自当前 fold 的 train |
| 无 donor | 一致性返回有限零值，主任务正常更新 |
| 形状 | logits `[B]`，gates `[B,5]`，专家 `[B,5,320]` |
| 路由归一化 | 每行 gate 非负且和约为 1；JS 相同分布为零 |
| 消融开关 | 禁用项无有效损失贡献；打开项在 smoke 中确实被计算与加权 |

CF 梯度测试用非退化扰动和固定输入；不要求一个数学上恰好为零的损失仍产生非零梯度。α=0 等价测试必须关闭分类头等全部 dropout，否则随机性会造成假失败。

### 10.3 真实数据 smoke 的统一定义

第一组模型采用固定 source_train 子集最多 256 条、source_val 子集最多 64 条，分域抽取并尽量覆盖两类；不动外层目标测试集。样本少时记录实际数量。

推荐每个单阶段模型完成 20 个 optimizer step，使用真实 tokenizer 和预训练权重。CPU 可以缩小每域 batch，不以随机小 encoder 代替真实 encoder。

验收必须同时具备：

- 正常退出码和无 NaN 的真实训练日志；
- 梯度与参数更新的证据；
- 源验证指标及逐样本预测；
- 完整 checkpoint，独立进程 reload 后预测一致；
- 数据、encoder、代码、配置、划分的身份信息；
- CIRM 全部损失生效且存在合法配对，记录实际比例；
- 多阶段模型的所有必要阶段均实际触发。

若某次只能做随机张量测试，状态就是 `synthetic_unit_passed`。如果真实数据可得但权重下载失败，状态为 `blocked_encoder_download`，不报告 smoke 成功。

### 10.4 小样本过拟合诊断

如出现梯度有值但主任务完全不学习的具体风险，可在 32 条真实源训练样本上关闭增强和辅助损失，检查 ERM 与 CIRM 分类路径是否能明显降低训练 BCE。该诊断不写入正式结果，也不设置任意高 F1 为所有模型必须达到的门槛。

## 11. Codex 的执行顺序与阶段验收

不要只把下面内容再复述成一份计划；执行时应逐阶段创建文件、运行命令并保存证据。一个模型受阻时继续独立任务，最后给出准确状态矩阵。

### P0：项目与资产审计

- 阅读现有项目约定，记录 Method PDF hash，提取并核对模型公式。
- 检查环境与硬件，建立项目环境；加载 `local_rtx5060ti_16gb` 硬件配置，完成真实 CUDA 算子与 AdamW 更新检查，记录 Blackwell 支持证据。
- 获取固定版本作者代码，记录 commit、许可原文或许可缺项。
- 生成 `reports/SOURCE_AUDIT.md` 与 `CIRM-FND/docs/METHOD_ALIGNMENT.md`。

通过标准：用户原文件未改动，模型范围和实现身份明确，环境可以 import 主要依赖；本机 NVIDIA GPU 验收须有真实 CUDA 前向／反向和更新证据，单纯 import 或 is_available 不足以通过。

### P1：数据、权重与划分

- 下载并校验 Weibo21，完成规范化和标签映射核查。
- 下载统一中文 encoder，验证真实权重加载。
- 生成全部九个 DG fold 和原 split 参考入口。
- 对 En-3 下载、转换、辅助特征 sidecar、英文 encoder 做相同准备。

通过标准：来源可追踪；至少 Weibo21 可喂给真实编码器；分组无泄漏；标签语义未确认时有准确状态而非猜测。

### P2：公共框架与简单基线

先实现 tokenizer／dataset／sampler／encoder／CNN／checkpoint／metrics，再依次完成 ERM、TextCNN、BiGRU、PlainMoE。每完成一个就做真实 smoke。

通过标准：四个模型都有可复现命令、checkpoint、源验证预测和 reload 证据。

### P3：泛化损失与 CIRM

实现 EANN-Text、VREx、GroupDRO；再按第 7 节实现 CIRM，完成第 10 节关键机制测试与完整模型 smoke。

通过标准：第一组八个模型均达到真实 smoke；如果存在真实外部阻塞，逐项列出，不把未运行模型计入通过数。

### P4：原版参考模型

实现 MDFEND 已知域入口；实现 M3FEND 的完整特征、记忆初始化与保存恢复，完成两者真实 smoke。

通过标准：独立 reference 报告，M3FEND 的 memory 和 LNN 权重可恢复，未使用 DG 目标反馈调试。

### P5：近期模型适配

完成 DEAR 的公式—代码映射、两种明确命名配置和多阶段训练；完成 MERMAID 的特征输入、源域专家适配／合并与门控流程。使用 Weibo21 运行真实阶段 smoke。

通过标准：所有核心阶段可执行，原论文差异可查。缺原始论文 split 本身不阻止在统一数据上实现适配版本；只有确切缺少必要资产或无法确定核心算法时才列阻塞。

### P6：消融、pilot 和正式实验入口

- 四个 CIRM 递进消融做真实 smoke，其余开关做机制测试。
- 对 ERM、PlainMoE、CIRM 运行一个固定外层 fold 的源域 pilot；只评估 source_val。
- Pilot 默认最多 100 个 optimizer step，CPU 可预先固定为 40 步并标明；CIRM 改用前 10 步分类预热、随后 20 步线性开启辅助项，确保预算内实际启用全部机制。
- 实现正式 campaign 队列、恢复、运行清单、指标聚合；生成完整 dry-run 队列，不默认执行全部长训练。
- 生成本机 `RESOURCE_CALIBRATION` 与 `RUNTIME_ESTIMATE`，包含实际 batch、精度、缓存模式、每模型／阶段的峰值资源和实测耗时。正式队列检查磁盘总预算及 checkpoint 保留量。

通过标准：源验证学习曲线、计算资源统计、正式队列及每个模型的最终状态齐全。

### P7：交付与续跑说明

生成 `reports/IMPLEMENTATION_REPORT.md`、`reports/SMOKE_RESULTS.csv`、`reports/REPRODUCIBILITY_MATRIX.csv`、`reports/BLOCKERS.md`，并更新根 README 和 STATUS。

写清每个模型：实现来源、实际执行命令、数据版本、状态、日志路径、checkpoint 路径、测试结果、未完成原因及下一条可执行命令。不得把“运行失败”“尚未运行”“外部资产缺失”混成一个状态。

若 Codex 上下文中断，下一次从 STATUS 和已有产物 hash 恢复，不重新下载所有数据或从头重建目录。

## 12. 脚本、配置与命令接口

以下是 Codex 应实现并验证的接口规范。示例在项目根目录、已激活相应虚拟环境的 PowerShell 中执行；目前这些命令不代表已存在代码。

### 12.1 必须创建的脚本

| 脚本 | 功能 |
|---|---|
| `scripts/doctor.py` | 环境、GPU、资产和公共依赖检查；不会自行安装系统驱动 |
| `scripts/calibrate_resources.py` | 使用真实源训练子集测完整训练步的显存／RAM／时间，生成本机硬件解析配置 |
| `scripts/fetch_sources.py` | 获取固定版本作者代码与来源说明 |
| `scripts/download_data.py` | 官方数据下载、校验与幂等复用 |
| `scripts/prepare_data.py` | 规范化、标签映射、去重审计、sidecar |
| `scripts/prepare_encoder.py` | 下载或核对 encoder/tokenizer，锁定 revision |
| `scripts/make_splits.py` | 原 split 入口与 DG manifests |
| `scripts/audit_protocol.py` | 划分、输入、donor、专家 lineage 等边界检查 |
| `scripts/run_suite.py` | 单模型／套件队列、资源顺序执行、恢复 |
| `scripts/evaluate_run.py` | 加载指定 run checkpoint，独立评估 |
| `scripts/collect_results.py` | 按协议、profile、实现身份分组汇总 |
| `scripts/build_acceptance_report.py` | 生成真实状态矩阵与交付报告 |

所有脚本提供 `--help`、清楚的错误信息和非零失败退出码。模型级薄入口同样接受 `--config`、`--device`、`--seed`、`--resume`。doctor、资源校准、run_suite 支持 `--hardware-profile`；未显式传入时使用项目配置中的 `local_rtx5060ti_16gb`。`--resume` 必须校验数据、配置和模型身份；不相容时拒绝续训而非部分静默加载。

资源校准必须形成实际配置闭环：`calibrate_resources.py` 写入 `reports/RESOURCE_CALIBRATION.json` 及有效配置，`run_suite.py` 与模型级 `train.py` 启动前读取并应用已确认的 batch／dtype／缓存模式，不能只生成报告后仍照原 YAML 启动值训练。依次解析公共配置、模型配置、硬件默认值与显式 CLI 请求，再做校准；保留请求配置、校准覆盖项和最终 resolved 配置。用户显式锁定的设置不静默修改，不可行时报告具体资源条件。

校准键至少包含模型变体、训练阶段、数据集及源域数、算法 profile、逻辑 batch、最大长度、dtype、缓存模式、核心结构配置和设备／软件版本。smoke B=16 的结果不能直接替代正式 B=32 或微调 B=8 的校准；没有匹配结果时先测对应完整路径。正式 campaign 在共同资源配置确定后再冻结；运行中若需改变 batch 语义，单列新配置／campaign，不把变更混入原比较组。

### 12.2 配置约定

根 `configs/suites.yaml` 明确列出套件成员，不依赖扫描全部目录自动决定实验。模型 YAML 支持可追踪的公共配置继承，执行时保存完全展开后的配置。

`CIRM-FND/configs/smoke.yaml` 至少包含下列语义字段；允许合理调整嵌套方式，但 README 和命令必须一致：

```yaml
model_id: cirm_fnd
implementation_variant: proposed_v1
dataset: weibo21
protocol: weibo21_lodo_v1
target_domain: politics
profile: matched_frozen_v1
run_stage: smoke
hardware_profile_ref: configs/hardware/local_rtx5060ti_16gb.yaml
split_seed: 2021
seed: 2021
device: auto
encoder:
  id: hfl/chinese-roberta-wwm-ext
  revision_from: pretrained/encoders.lock.json
  trainable: false
  eval_when_frozen: true
  max_length: 128
  padding_side: right
model:
  num_experts: 5
  mask_hidden: 128
  router_hidden: 128
  kernel_sizes: [1, 2, 3, 5, 10]
  channels_per_kernel: 64
  cnn_activation: relu
  dropout: 0.0
  expert_mode: dense
loss:
  lambda_specific: 0.1
  lambda_adv: 0.1
  lambda_cf: 1.0
  route_weight: 1.0
  prediction_weight: 1.0
  lambda_specialization: 0.01
counterfactual:
  donor_source: current_source_train_batch
  same_label: true
  different_domain: true
  missing_donor: skip_anchor_cf
  alpha_max: 0.2
  stop_gradient_construction: true
  stop_gradient_clean_reference: true
training:
  max_steps: 20
  warmup_steps: 0
  auxiliary_ramp_steps: 0
  max_train_samples: 256
  max_val_samples: 64
  per_domain_batch_gpu: 2
  per_domain_batch_cpu: 1
  gradient_accumulation_steps: 1
  compute_dtype: float32
  optimizer: adamw
  head_lr: 0.0003
  weight_decay: 0.01
  grad_clip_norm: 1.0
  num_workers: 0
evaluation:
  split: source_val
  allow_target_evaluation: false
  threshold: 0.5
```

### 12.3 套件定义

| Suite | 成员 | 默认数据／预算 |
|---|---|---|
| `smoke_core_weibo21` | 第一组 8 个模型 | 单 seed，各 20 步，源验证 |
| `smoke_reference` | MDFEND＋M3FEND | 各自官方数据／完整输入；按第 8 节样本要求 |
| `smoke_recent_weibo21` | DEAR＋MERMAID | 单 seed，每个必要训练阶段至少 2 次参数更新 |
| `smoke_cirm_ablations` | 四个递进配置 | 同一真实源数据子集 |
| `pilot_weibo21` | ERM＋PlainMoE＋CIRM | 固定 politics 外层 fold，只评估源验证 |
| `full_weibo21_dg` | 第一组 8 个＋核对通过的 DEAR／MERMAID | 九目标域，三个种子 |
| `full_en3_dg` | 上述合格 DG 模型 | 三目标域，三个种子 |
| `full_cirm_ablations` | 声明的 CIRM 消融及 PlainMoE 对照 | 同一固定正式协议 |

`smoke_reference` 由成员配置决定数据，不能强制统一为 Weibo21 后给 M3FEND 补零特征。近期模型未经机制核对时，正式 suite 报告阻塞和缺失，不静默忽略后宣称全部比较完成。

### 12.4 数据与环境命令

```powershell
Set-Location 'D:\course_files\mentor_group\graduate_paper\experiments'
python .\scripts\doctor.py --output .\reports\ENVIRONMENT.json --hardware-profile .\configs\hardware\local_rtx5060ti_16gb.yaml --verify-cuda
python .\scripts\fetch_sources.py --manifest .\configs\sources.yaml
python .\scripts\download_data.py --dataset weibo21
python .\scripts\prepare_data.py --dataset weibo21
python .\scripts\prepare_encoder.py --language zh
python .\scripts\make_splits.py --dataset weibo21 --protocol upstream_seen_domain
python .\scripts\make_splits.py --dataset weibo21 --protocol weibo21_lodo_v1 --all-targets --split-seed 2021
python .\scripts\download_data.py --dataset en3
python .\scripts\prepare_data.py --dataset en3 --keep-reference-features
python .\scripts\prepare_encoder.py --language en
python .\scripts\make_splits.py --dataset en3 --protocol upstream_seen_domain
python .\scripts\make_splits.py --dataset en3 --protocol en3_m3fend_lodo_v1 --all-targets --split-seed 2021
python .\scripts\audit_protocol.py --all
```

所有 manifests 都由 `make_splits.py` 创建；reference 协议使用 reference_records，DG 协议使用 dg_records。标签语义未解决时保留明确状态，禁止正式评估入口误通过语义验证。

### 12.5 本轮实际执行命令

```powershell
python -m pytest .\tests\test_protocol.py .\tests\test_cirm_mechanisms.py .\tests\test_checkpoint_contract.py
python .\scripts\calibrate_resources.py --suite smoke_core_weibo21 --hardware-profile .\configs\hardware\local_rtx5060ti_16gb.yaml
python .\scripts\run_suite.py --suite smoke_core_weibo21 --device auto
python .\scripts\run_suite.py --suite smoke_reference --device auto
python .\scripts\run_suite.py --suite smoke_recent_weibo21 --device auto
python .\scripts\run_suite.py --suite smoke_cirm_ablations --device auto
python .\scripts\run_suite.py --suite pilot_weibo21 --device auto
python .\scripts\build_acceptance_report.py
```

单独运行 CIRM 的入口也必须可用：

```powershell
python .\CIRM-FND\train.py --config .\CIRM-FND\configs\smoke.yaml --device auto
```

每次训练结束打印真实 `run_dir` 与完整评估命令。评估接口形式为 `python scripts/evaluate_run.py --run-dir <实际运行目录> --split source_val`；正式 target 评估需检查已冻结的 protocol/config manifest。

这些命令在相应脚本、模型及依赖创建后执行。`--verify-cuda` 若运行前尚未安装 torch，先报告缺项，完成第 3.5 节安装后重试；P0 的环境检测不依赖先实现 CIRM。每个新模型在首次 smoke 前自动做该模型的完整资源短测，多阶段模型逐阶段覆盖。专门的 suite 校准命令用于代码齐备后的汇总复查，可复用身份完全一致的已有校准结果。

### 12.6 正式实验入口：本轮先 dry-run

```powershell
python .\scripts\run_suite.py --suite full_weibo21_dg --device auto --dry-run
python .\scripts\run_suite.py --suite full_en3_dg --device auto --dry-run
python .\scripts\run_suite.py --suite full_cirm_ablations --device auto --dry-run
```

`--dry-run` 输出模型、目标域、seed、配置、依赖和预计运行数，不训练。正式长任务在之后明确启动相应 suite；同一入口的 `--execute` 执行已冻结 campaign，默认逐项训练、保存后再对对应 target 做最终评估。源码应实现这条路径并在独立工程测试中核对，而不为“测试脚本”反复查看正式 target 分数。

## 13. 结果、计算成本与科学结论

### 13.1 评价指标

主要指标为二分类 Macro-F1，固定 `labels=[0,1]` 并记录零除策略。另报告 Accuracy、两类 Precision/Recall/F1、BCE 和在两类均存在时的 AUROC。语义未确认时使用 class0/class1 名称。

正式 DG 按目标域先计算指标，再对领域等权平均；不要只拼接所有域预测做 micro 汇总，让大领域掩盖小领域。报告每个域、跨域均值、最差域及多随机种子波动。

对于三种子实验，先对每个 seed 的所有目标域取平均，再对这些 seed 均值计算平均与标准差；同时保存域×seed 的原始矩阵。不能把不同目标域当成独立随机种子来夸大显著性。

若做显著性分析，使用相同 fold、seed、测试样本的成对预测，并说明检验单位及 group 依赖；当前只需保存足够的逐样本预测，不强制在 smoke 阶段增加显著性检验。

### 13.2 每次运行必须保存的产物

| 文件／信息 | 内容 |
|---|---|
| `resolved_config.yaml` | 完整展开配置，包括实际 batch、所有 loss 权重与调度 |
| `run_manifest.json` | 模型身份、代码／数据／划分／encoder 版本、协议、seed、设备 |
| `train_log.jsonl` | 实际 step、阶段、损失、学习率、关键诊断和耗时 |
| `metrics.json` | 标明 split、选模规则、实际样本数的指标 |
| `predictions_<split>.jsonl` | sample_id、标签、logit、概率、预测、域元数据 |
| `best.pt`、`last.pt` | 参数、optimizer、scheduler、随机状态及模型专属状态 |
| `reload_check.json` | 保存前后预测差异、容差、独立进程退出状态 |
| `resource_usage.json` | 总时间、更新步数、参数量、GPU 峰值显存或 CPU 内存统计 |
| `failure.json`（如失败） | 阶段、错误栈、重现命令、已完成产物，不覆盖成成功 |

随机状态至少包含 Python、NumPy、PyTorch CPU/CUDA，以及独立 sampler／donor／alpha 生成器状态。单模型最佳 checkpoint 选择只依赖源验证，完整 resume 还需恢复当前训练阶段与步数。

### 13.3 分表规则

至少生成以下互不混淆的结果文件：

- `dg_main_weibo21.csv`：纯正文，统一 frozen profile，标签语义与协议已验证。
- `dg_main_en3.csv`：英文对应表；说明领域同时包含来源差异。
- `dg_finetune.csv`：后续统一微调 profile。
- `seen_domain_reference.csv`：MDFEND 的原版已知域配置。
- `auxiliary_input_reference.csv`：M3FEND 完整额外特征配置。
- `cirm_ablations.csv`：相同划分与预算的消融。
- `SMOKE_RESULTS.csv`：工程状态，不能混入论文正式性能排名。

DEAR／MERMAID 受控适配可进入 DG 主表，但名称必须带实现说明、相同数据协议已通过且核心机制已核实；保持 `paper_result_reproduced=false`。论文原表数字只能单独列为文献记录，不能混成自己实际运行的数值。

### 13.4 计算量管理

按当前 K=5、h=768、每窗口 64 通道计算，仅五个 CNN 专家约有 516 万参数，不含编码器、Router、mask 和各分类头。这是按卷积参数公式计算的结构估计，实际总量由代码统计。

冻结 Token 缓存的体积近似为 `N×L×h×每元素字节数`。例如 9,000 条、128 Token、768 维、float16，仅 hidden tensor 约为 1.65 GiB，尚不含索引等；不要为每个模型重复保存同一份缓存。CPU 使用缓存时转换到实际计算 dtype，避免半精度缓存与 float32 卷积权重直接混用。

首轮根据 smoke 测得每步时间、峰值内存与各阶段步数估算正式成本。未实测前不承诺具体小时数或显存一定足够。保留 best/last 与必要阶段资产，避免为每个 epoch 保存一份巨大 encoder。

本机采用第 3.8 节的 60 GiB 项目软预算和 25 GiB D 盘空闲底线。frozen best/last 使用共享 encoder 引用的完整可恢复保存方案；finetune 保存实际更新后的完整权重。两者不能仅凭 checkpoint 文件大小判断模型是否保存完整，必须经过独立 reload 验收。

如果 10 个 DG 模型全部合格，九域×三种子就是 270 次模型运行，且 DEAR／MERMAID 每次包含多个阶段；因此先完成工程和 pilot，再运行正式 campaign。最小八模型核心组对应 216 次，不含消融、英文和调参。

### 13.5 正式调参预算

工程 smoke 与 pilot 以固定启动值排错，不做目标域驱动搜索。正式研究时需要另在 `configs/search_space.yaml` 固定等价的选择预算，例如每个方法最多 8 个候选配置、同一源验证策略、相同最大训练预算。

可以预定义学习率候选 `[1e-4,3e-4,1e-3]`，以及 CIRM 的 `alpha_max`、loss 权重候选；使用固定随机种子抽取至预算上限，避免全笛卡尔积失控。不同模型只调其适用参数，同时记录复杂方法的额外阶段成本。

首次正式结果可以使用无搜索的冻结默认配置，但必须如实标注，不把未经充分调参的基线弱结果当作新方法强证据。

## 14. 最终验收矩阵与错误处理

### 14.1 每个模型的状态行

`reports/REPRODUCIBILITY_MATRIX.csv` 至少包含：

```text
model_id, implementation_variant, directory, source_commit,
input_scope, protocol, profile, run_stage, dataset, encoder_revision,
implemented, mechanism_tests_passed, real_data_smoke_passed,
independent_reload_passed, protocol_checked, label_semantics_verified,
full_run_completed, paper_result_reproduced,
run_dir, checkpoint, blocker, next_command
```

工程状态与原论文关系分开。`real_data_smoke_passed=true` 不自动意味着 `full_run_completed=true` 或 `paper_result_reproduced=true`。

### 14.2 本次交付勾选表

- [ ] 用户现有 Method PDF 与已有项目文件受到保护，原 PDF hash 未改变。
- [ ] 12 个模型目录具备对应实现与明确身份；没有把占位目录算作完成。
- [ ] Weibo21 官方数据校验通过；En-3 与辅助字段已核查并记录版本。
- [ ] 真实预训练编码器已加载，失败时没有静默随机初始化。
- [ ] RTX 5060 Ti 的实际 CUDA 算子与优化更新通过；GPU 身份、环境版本及本机资源配置已记录。
- [ ] 所有阶段实际 batch／dtype／缓存策略可查，空间预算与完整 checkpoint 恢复策略通过检查。
- [ ] 公共数据／划分／训练／评估代码可复用，主模型不复制整套数据。
- [ ] 八个核心模型完成真实训练、源验证和独立 checkpoint 加载。
- [ ] MDFEND 与 M3FEND 的参考入口完成真实 smoke；M3FEND 专属状态正确恢复。
- [ ] DEAR 与 MERMAID 完整机制适配后实际运行；确实受阻的项有证据和下一步。
- [ ] CIRM 四个递进消融通过 smoke，其余配置可构建且开关正确。
- [ ] CIRM padding、α=0、GRL、CF 停止梯度和 donor 边界测试通过。
- [ ] 不存在目标域训练／调参泄漏；正式 target 不参与反复 smoke。
- [ ] 源域 pilot、正式 suite dry-run、断点恢复与结果汇总可用。
- [ ] 各模型 README 给出已验证的安装、训练、评估命令。
- [ ] 状态、日志、指标与路径均来自真实执行；未完成项没有被隐藏。

### 14.3 遇到阻塞时如何继续

下载问题：记录请求地址、返回状态与缺少文件；可重试同一已验证来源或使用用户已有的相同版本本地资产。不可换成未知镜像／不同数据版本后仍沿用原 manifest。

版本问题：先修兼容层并添加针对该风险的验证；必要时隔离旧数据 converter 或某个模型的专用环境，公共规范化数据与评价格式不变。

显存问题：按第 3.7 节校准和调整完整的多源域逻辑 batch，启用已验证 AMP 或已声明的冻结缓存；不能通过去掉某个专家、CF 分支或核心训练阶段来谎报完整模型通过。原 batch 语义改变时明确记录，不用普通梯度累积冒充相同的跨域风险／路由熵计算。

算法歧义：查原文与作者代码，记录方程对应和显式假设；不把其他模型的同名模块拿来替代。继续完成无歧义部分，保留 `assumption_pending`，不声称原表复现。

任一条外部阻塞不应使 Codex 停止所有其他独立模型。交付报告必须同时写明已完成内容、具体阻塞范围及可直接接续的命令。

## 15. 参考来源与执行时的复核入口

以下为本计划的论文、作者代码和模型来源。仓库完整性是截至本计划核查时的观察；执行时记录实际 commit，不能只因论文写了“code available”就认定工程完整。本文新增的项目组织、起始超参数、测试和命令是本项目实施决策，不是作者论文原配置。

| 编号 | 来源 | 用途 |
|---|---|---|
| S1 | [MDFEND 官方仓库](https://github.com/kennqiang/MDFEND-Weibo21) | 原 MoE 来源、Weibo21 公开处理 splits、原版输入与运行方式 |
| S2 | [M3FEND 官方仓库](https://github.com/ICTMCG/M3FEND) | 英文完整特征快照、多个文本基线与 M3FEND 实现 |
| S3 | [DEAR，TACL 2025 论文](https://aclanthology.org/2025.tacl-1.16/) | 正式模型与训练方案；[PDF](https://aclanthology.org/2025.tacl-1.16.pdf) |
| S4 | [DEAR 作者仓库](https://github.com/PuXiao06/DEAR) | 当前公开模型代码，不能等同完整训练工程 |
| S5 | [MERMAID，Machine Learning 2025 论文](https://link.springer.com/article/10.1007/s10994-025-06827-9) | 专家适配、合并、zero-shot 与 few-shot 设置 |
| S6 | [MERMAID 作者代码](https://github.com/fsp22/mermaid) | 多阶段训练实现与预计算特征契约 |
| S7 | [DANN，JMLR 原文](https://jmlr.org/papers/v17/15-239.html) | GRL 的来源与原始域适应任务边界 |
| S8 | [HFL 中文预训练模型](https://huggingface.co/hfl/chinese-roberta-wwm-ext) | 中文统一 encoder，明确使用 BERT 架构加载 |
| S9 | [RoBERTa-base 模型发布页](https://huggingface.co/FacebookAI/roberta-base) | 英文受控 encoder 及权重来源 |
| S10 | [PyTorch 官方本地安装入口](https://pytorch.org/get-started/locally/) | 根据真实设备选择安装方式 |
| S11 | [DomainBed](https://github.com/facebookresearch/DomainBed) | VREx、GroupDRO 等算法实现参考；不直接沿用视觉管线 |
| S12 | [DHEM-FND 公开仓库](https://github.com/HongchenWuSdnu/DHEM-FND) | 执行时复查核心文件是否已经补齐 |
| S13 | [DEAR 公开 model.py](https://github.com/PuXiao06/DEAR/blob/main/model.py) | 核查 AdaIN／Gaussian 差异；执行时锁定真实 commit |
| S14 | [M3FEND 固定版本模型文件](https://github.com/ICTMCG/M3FEND/blob/f16b29d43fda59092aa1ff677a81442dda4512f8/models/m3fend.py) | 输入维度、memory 初始化、参数注册及工程修复依据 |
| S15 | [REx，ICML 2021 原文](https://proceedings.mlr.press/v139/krueger21a.html) | VREx 风险方差公式 |
| S16 | [GroupDRO 作者实现](https://github.com/kohpangwei/group_DRO) | 域风险权重更新及原论文链接 |
| S17 | [M3FEND 作者提供的论文 PDF](https://www.cs.emory.edu/~kshu5/files/TKDE_M3FEND.pdf) | 第 3.1 节的真假标签定义与第 3.5 节预测语义 |
| S18 | [MDFEND 论文 PDF](https://arxiv.org/pdf/2201.00987) | Table 1 的九领域 real／fake 计数，用于核对固定 Weibo21 快照 |
| S19 | [M3FEND 固定版本 loader](https://github.com/ICTMCG/M3FEND/blob/f16b29d43fda59092aa1ff677a81442dda4512f8/utils/dataloader.py) | label 读取方式和完整特征输入 |
| S20 | [NVIDIA CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus) | RTX 5060 Ti 的 compute capability 12.0 |
| S21 | [PyTorch 2.7 官方公告](https://pytorch.org/blog/pytorch-2-7/) | Blackwell 支持与 CUDA 12.8 构建的引入 |
| S22 | [PyTorch 官方历史版本安装入口](https://pytorch.org/get-started/previous-versions/) | v2.7.1 的 Linux and Windows cu128 安装选项；执行时结合当前稳定版选择 |
| S23 | [NVIDIA SMI 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html) | 驱动与 CUDA 支持版本信息的含义 |
| S24 | [PyTorch AMP 文档](https://docs.pytorch.org/docs/2.15/amp.html)；[BF16 支持检测](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.is_bf16_supported.html) | autocast、GradScaler 与精度验证；执行时查所安装版本对应文档 |
| S25 | [PyTorch 全设备可用显存查询](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.mem_get_info.html) | 配合 allocator 峰值统计进行资源探测 |

对没有明确许可文件的来源记录实际状态，保留引用，不自行替作者声明开源许可。本文不要求公开再分发作者数据或模型代码。

## 16. 可直接粘贴给 Codex 的启动提示

把本文件保存到项目根目录，在 Codex 中选择 `experiments` 为项目根，然后发送以下文字：

```text
请执行当前项目根目录的 CODEX_EXPERIMENT_PLAN.md。

先读取项目现有 AGENTS.md 和 CIRM-FND/CIRM-FND_Method_学术论文初稿.pdf，
保留现有文件，按计划核对公式并记录实施差异。

本次任务是实际搭建可运行工程，请不要只回复另一份计划或生成空目录。
按每模型一目录实现计划中的 12 个模型，共享数据、编码器、划分和评估基础设施。
依次完成 P0—P7：数据和权重准备、核心基线、CIRM、原版参考、近期模型适配、
真实数据 smoke、CIRM 消融 smoke、源域 pilot、正式实验入口与验收报告。

使用作者公开 Weibo21 作为主线；M3FEND 参考模型使用 En-3 完整特征。
所有 smoke 必须使用真实文本和真实预训练权重，完成反向更新、源验证、
checkpoint 保存以及独立进程重新加载。随机张量 forward 通过不能冒充真实跑通。

严格区分纯正文 DG、已知领域参考和额外输入参考。
目标域不参加训练、配对、模型选择或 smoke 调试。
DEAR 和 MERMAID 保留各自完整核心训练阶段，清楚标记适配版本。
CIRM 必须检查 padding、停止梯度、GRL、合法 donor 和独立的路由消融。

默认执行小规模验证和源域 pilot，完整多折多种子 campaign 本次只生成并检查队列。
根据真实设备选择 batch 和计算方式；不要开通付费服务。
本机为 RTX 5060 Ti 16GB、Ryzen 5 9600X、32GB RAM、D盘约100GiB空闲。
按第3.4—3.9节建立 local_rtx5060ti_16gb 硬件配置，先验证 Blackwell 的实际
CUDA训练支持，再用真实源数据测完整训练步。冻结smoke总batch从16起，
冻结正式候选32，微调从8起；保持多源域逻辑batch，记录实测调整。
复用冻结encoder与缓存，项目先控制在60GiB软预算内，D盘保留25GiB空闲。
遇到某个模型受阻，记录具体证据并继续其他可完成模型，不能编造成功或指标。

持续更新 STATUS.md。结束时提供逐模型状态矩阵、实际执行命令、日志与模型路径、
原文件保护检查、测试结果、阻塞项及下一条续跑命令。
```

本轮最终应交付一个能够继续开展论文实验的真实工程基础。完整未知域结果、统计可靠性与模型创新有效性，由后续冻结协议下的正式实验验证。

