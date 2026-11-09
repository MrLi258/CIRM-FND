# 科研代码阅读与完整入口

本项目现在按“模型方法归模型目录、实验基础设施归 common”组织。各模型目录里的 `Model` 是接受编码器输出的下游网络；完整纯正文模型是 `common.modules.TextModel`。这样共享真实 encoder、缓存、划分与评价口径，同时能在单个模型目录读到方法的网络和目标。

先读 [十二模型文档索引](EXPERIMENT_PARAMETERS.md)，再看模型目录的 `model.py → loss.py → docs/FORMULAS.md`。DEAR/MERMAID 还需阅读 `trainer.py`；它们有独立阶段，不能只读 `model.py` 判断方法是否完整。

## 文件职责

| 位置 | 职责 | 不承担的工作 |
|---|---|---|
| `<Model>/model.py` | 下游网络及 `forward_from_hidden(H,a)` | 不重新下载 encoder，不划分数据 |
| `<Model>/loss.py` | 当前方法的目标入口；CIRM/VREx/GroupDRO各有独立实现 | 不读取目标域，不选最佳checkpoint |
| `DEAR/trainer.py`、`MERMAID/trainer.py` | 阶段、冻结集、阶段采样与损失、专家合并/lineage | 不复制公共存储与评估框架 |
| `<Model>/train.py`、`evaluate.py` | 命令行薄入口 | 文件短是入口分工，不是缺少实现 |
| `common/modules.py` | encoder封装、masked pooling、TextCNN、GRL、JS/熵 | 不把多个方法硬写为同一个模型 |
| `common/registry.py` | 按目录加载model/loss/trainer；支持带连字符目录 | 不改变checkpoint参数名 |
| `common/data.py` | source权限、采样、真实encoder身份、按样本共享Token缓存 | 目标域默认拒绝访问 |
| `common/losses.py` | 稳定BCE、共享GRL辅助目标、日志标量化 | CIRM专属CF逻辑已移出 |
| `common/objectives.py` | 分发到对应模型的loss.py；保留旧donor/perturb兼容接口 | 不再集中堆放各研究方法分支 |
| `common/training.py` | 单阶段校准/优化/源验证/选模/保存/独立恢复 | 不支持未实现的finetune/AMP模式 |
| `common/multistage.py` | 阶段生命周期、资源校准、验证与阶段边界恢复 | 研究机制位于对应trainer.py |
| `common/checkpoint.py` | 参数、buffer、optimizer、RNG与调度元数据 | frozen时不复制一份巨大encoder到每个run |
| `common/evaluation.py` | 严格加载、在线/缓存输出比较、独立进程评价 | 不允许smoke/pilot访问target_test |
| `common/inference.py`、`scripts/predict.py` | 从实际checkpoint组装纯正文推理入口 | 不支持给reference伪造辅助特征 |

## 调用链

```mermaid
flowchart TD
    A[模型目录 train.py] --> B[common.training.run]
    B --> C[读取 source_train/source_val 与共享 Token H]
    C --> D{训练类型}
    D --> E[单阶段: 模型 loss.py]
    D --> F[多阶段: DEAR/MERMAID trainer.py]
    E --> G[完整源 batch / 参数更新]
    F --> G
    G --> H[只用 source_val 选 best]
    H --> I[保存参数/optimizer/RNG/专属状态]
    I --> J[新进程加载真实encoder与checkpoint检查]
    K[正文字符串] --> L[TextModel: tokenizer + encoder]
    L --> M[model.forward_from_hidden]
    M --> N[P fake]
```

CIRM 的训练前向再分为 clean 与 counterfactual 两路；两路共享 mask/router/五专家/classifier。donor仅在当前源训练batch中选取，完整构造detach，clean概率/路由作detach参照，perturbed路径继续对共享参数求导。逐式(1)–(23)及shape见 [CIRM公式说明](../CIRM-FND/docs/FORMULAS.md)。

## 环境与目录

在 VS Code 中打开整个 `D:\course_files\mentor_group\graduate_paper\experiments`，解释器选择 `.venv/Scripts/python.exe`。仅打开 `CIRM-FND` 子目录会让编辑器难以解析其兄弟目录 `common`。从根目录运行命令；薄入口也会把项目根加入 `sys.path`。

本机环境已可运行，不必重新安装。PyTorch 2.7.1+cu128 已在 RTX5060Ti 做实际前后向/AdamW检查；训练计算FP32，Token缓存FP16。`requirements-lock.txt` 是当前训练环境锁，包含本地官方torch wheel路径，搬到其他电脑时应先恢复该资产并核对hash。格式化工具Black固定25.1.0，列入pyproject的dev依赖。

```powershell
.venv/Scripts/python.exe scripts/doctor.py --verify-cuda --hardware-profile local_rtx5060ti_16gb
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe scripts/audit_protocol.py --all
.venv/Scripts/python.exe scripts/document_experiments.py --check
```

## 单模型训练、评价和续跑

以CIRM为例，其他模型只替换目录/配置：

```powershell
.venv/Scripts/python.exe CIRM-FND/train.py --help
.venv/Scripts/python.exe CIRM-FND/train.py --config CIRM-FND/configs/smoke.yaml --device auto
.venv/Scripts/python.exe CIRM-FND/train.py --config CIRM-FND/configs/pilot.yaml --device auto
.venv/Scripts/python.exe CIRM-FND/evaluate.py --run-dir "<命令打印的RUN_DIR>" --reload-check
.venv/Scripts/python.exe CIRM-FND/train.py --config "<RUN_DIR>/resolved_config.yaml" --resume "<RUN_DIR>/last.pt" --device auto
```

模型级CLI支持config/device/seed/resume/hardware-profile；只有device/seed/hardware-profile有对应CLI覆盖。其余超参数修改YAML后形成独立实验身份。已验收source pilot只有ERM/PlainMoE/CIRM各100步；其他模型有pilot配置不等于已经执行。DEAR/MERMAID非formal由 `stage_steps` 控制，`steps=100` 对它们不生效。

验证默认 `source_val`。checkpoint选择规则是“源域等权Macro-F1最大 → BCE最小 → 更早步数”。目标分数不能用于任何smoke调试或选择。每个run包含展开配置、encoder和数据身份、训练日志、参数更新、预测、best/last、独立reload与资源数据。

## 正文推理

命令行适用于10个纯正文模型：

```powershell
.venv/Scripts/python.exe scripts/predict.py --run-dir "<RUN_DIR>" --text "新闻正文" --allow-code-change
.venv/Scripts/python.exe scripts/predict.py --run-dir "<RUN_DIR>" --text-file "<UTF-8一行一篇正文.txt>" --allow-code-change
```

Python完整接口：

```python
from common.inference import load_text_detector

detector, cfg = load_text_detector(
    run_dir="<实际run目录>", device="auto", allow_code_change=True
)
probabilities = detector.predict_texts(["第一篇正文", "第二篇正文"])
# 返回 P(fake)。阈值固定 .5；无需 domain ID、标签或 donor。
```

`allow_code_change` 仅用于已确认兼容的旧checkpoint。它仍严格核对encoder hash、split manifest与state_dict keys，不会放宽训练resume校验。`TextModel.forward(input_ids,attention_mask)` 提供Tensor入口；`model.py` 的head不能直接拿Token IDs调用 `forward`。

MDFEND/M3FEND请用各自 `evaluate.py` 的reference入口。前者必须有已知领域，后者还需要真实190维情感＋32维风格。reference结果保持单独报告，不能与纯正文DG主表混为一类。

## 多阶段恢复与历史版本

```powershell
.venv/Scripts/python.exe DEAR/train.py --config DEAR/configs/smoke.yaml --stop-after-phases 1
.venv/Scripts/python.exe DEAR/train.py --config "<阶段run>/resolved_config.yaml" --resume "<阶段run>/last.pt"
```

MERMAID同理。阶段切换会清空所有梯度，按阶段重建optimizer；completed/assets/lineage/local RNG与公共RNG均保存。仅接受 `last.pt` 已完成阶段边界；中间 `best.pt` 是选模产物，可能处在未完成阶段，不能冒充边界续训。

本次重构保留state_dict结构，但源码hash会改变。历史checkpoint的兼容性检查：

```powershell
.venv/Scripts/python.exe scripts/recheck_saved_runs.py
.venv/Scripts/python.exe CIRM-FND/evaluate.py --run-dir "<旧run>" --reload-check --allow-code-change
```

`--resume` 仍要求源码身份完全匹配。旧实验若必须按旧代码继续，应在独立目录恢复对应 `reports/code/<code_hash>.zip`，并为其提供原来的data/pretrained/cache/配置及环境；不要覆盖当前已整理代码。重构前Git基线为 `5a341da6d24607a30b82e37e97daf623135e561f`，它包含交付时多版本源码存档；应按checkpoint中的hash选择确切存档，而不是假设所有旧checkpoint都由该commit的当前文件生成。

## 正式队列入口与资源

```powershell
.venv/Scripts/python.exe scripts/run_suite.py --suite full_weibo21_dg --dry-run
.venv/Scripts/python.exe scripts/run_suite.py --suite full_en3_dg --dry-run
.venv/Scripts/python.exe scripts/run_suite.py --suite full_cirm_ablations --shard-count 3 --shard-index 0 --dry-run
```

后续明确启动时将dry-run改为execute，可加resume跳过成功job。单模型formal train只完成源训练/选模；suite的正式执行路径才在源选模后写protocol_frozen并做一次对应target评价。`scripts/collect_results.py` 按每seed内目标域等权平均，再算seed均值/标准差；不能将source_val成绩填进正式target表。

本轮仅整理/小规模验证，不启动正式campaign。逐模型估计见 [资源汇总](../reports/MODEL_RESOURCE_ESTIMATES.md)：区分冷编码/热缓存、GPU allocator/整机空余、优化/验证/I/O、多阶段开销和未测范围。正式分片需要明确checkpoint归档策略。

## 文档维护与科研身份

```powershell
.venv/Scripts/python.exe scripts/document_experiments.py
.venv/Scripts/python.exe scripts/document_experiments.py --check
.venv/Scripts/python.exe scripts/check_refactor_equivalence.py
```

参数文档覆盖当前全部模型配置；hash不符会提示重新生成。公式注释与文档里的局部编号应随算法变更一起修订。`implementation_variant`只是身份标签，改名字不改变算法；硬编码参数必须改代码并重新验证。不要把“形式上有YAML字段”当作“训练器一定读取它”。

所有正式结果仍未运行；工程闭环、原论文复现、代码整理完成是不同状态。保留原PDF、旧日志和checkpoint，不因新的兼容性检查覆盖原来的实验预测。
