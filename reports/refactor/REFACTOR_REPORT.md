# 科研代码整理交付记录

本次按用户要求补齐代码组织、逐公式注释、完整调用入口、逐模型参数说明和资源/时间预算。没有启动正式多折多seed训练，也没有读取真实目标域评分。

## 代码组织变更

- 十二模型和共享框架展开分号长行、使用显式导入，统一Black格式。模型参数名、构造顺序与state_dict结构保留。
- CIRM `model.py` 清晰呈现mask、互补分解、五专家、router和分类；其独立 `loss.py` 保存donor、counterfactual构造、GRL领域目标、路由/预测一致性和专家专门化目标。草稿式(1)–(23)都有代码/文档对应与shape说明。
- VREx/GroupDRO风险目标回到各自loss.py；DEAR/MERMAID阶段、冻结集、损失与合并逻辑回到各自trainer.py。common仅复用基础张量操作、数据、校准、训练生命周期、checkpoint和评估。
- 新增 `common/inference.load_text_detector` 与 `scripts/predict.py`，从真实run加载完整encoder+head，支持字符串或UTF-8文本文件输入。reference仍需要已知领域/真实辅助特征，不冒充纯正文入口。
- 源码身份现在覆盖模型目录的全部Python组件，loss/trainer修改也会改变身份。旧checkpoint可做显式输出兼容性验证，训练resume仍严格要求身份匹配。

## 文档交付

- [完整研究代码指南](../../docs/RESEARCH_CODE_GUIDE.md)：文件职责、调用图、环境、训练、评价、推理、阶段恢复、历史版本、正式队列入口。
- [十二模型文档索引](../../docs/EXPERIMENT_PARAMETERS.md)：每模型三个独立文件 `FORMULAS.md`、`EXPERIMENT_PARAMETERS.md`、`RESOURCE_BUDGET.md`，共36份；十二份README增加阅读导航及具体命令，保留旧验收记录。
- 参数表逐项列出smoke/pilot/formal，明确固定结构、有效开关、模板遗留不生效字段、多阶段实际预算和未支持轨道。例如DEAR/MERMAID的pilot不读取steps=100，而按stage_steps=3运行每阶段；领域损失等固定系数也未伪装成可调YAML字段。
- [资源与时间汇总](../MODEL_RESOURCE_ESTIMATES.md)：分别列encoder与下游峰值reserved、进程RAM、参数量、cache与checkpoint、热/冷缓存耗时。MDFEND/M3FEND补做真实reference子集B32校准；全量M3 KMeans等未测项明确排除。
- 正式batch组件估计来自原有实测；本次精确数值对照确认受检计算未改变。短测推算不是正式实验成绩或硬件最低配置承诺。

## 已执行验证

| 检查 | 结果与证据 |
|---|---|
| 重构前后计算对照 | 23个模型/消融夹具，2,488个参数/输出/梯度/阶段状态张量逐位相同，最大差0；NUMERICAL_EQUIVALENCE.json |
| 机制测试 | 18 passed；pytest_final.log |
| 旧checkpoint新进程复查 | 24个旧成功run全部通过，真实encoder加载、严格state_dict、源验证输出容差；../CURRENT_CODE_RELOAD_CHECK.json |
| 新CIRM完整入口 | 真实源数据20-step，源验证、参数更新、best/last、独立reload通过；cirm_fresh_smoke.log |
| DEAR/MERMAID当前代码 | 连续训练、首阶段停下、另一进程恢复；batch/loss/最终参数完全相同；../PHASE_RESUME_CHECK.json |
| 纯正文CLI | 用两条源验证正文实际预测，输出2个合法概率；public_predict.log |
| 十二模型CLI | train/evaluate共24个--help入口返回0；对应*_help.log |
| 队列 | 270/90/297正式项及三个99项消融shard重新dry-run；源码hash更新，未启动正式任务 |
| 文档 | 配置hash核对、36个逐模型说明存在；check_docs.log；链接独立核对 |
| 原文件与协议 | 原Method PDF和计划SHA-256未变；无metrics_target_test.json；audit_runs.log |

总体机器可读验收：[REFACTOR_CHECK.json](REFACTOR_CHECK.json)。每条真实命令、完整日志、退出码及墙钟耗时都列在该文件的commands中，并追加到全局EXECUTED_COMMANDS.jsonl。

新CIRM smoke完整命令墙钟约14.23秒，包括模型启动、校准、源训练/验证、保存和独立恢复；这与resource_usage中较短的训练循环计时不是同一种口径。参考资源文档已经分开标注这些范围。

## 版本与剩余边界

重构前Git基线：`5a341da6d24607a30b82e37e97daf623135e561f`。数值基线保存为before_numerics.pt，旧日志/源码/训练产物保留。一次性迁移脚本reorganize.py/annotate.py再次执行会拒绝重复改写。

本次是科研代码与说明整理，不扩展到finetune、AMP训练、英文十模型DG完整验收或正式长实验。原本在源码固定的超参数已如实说明，没有通过文档声称它们已经全部可配置。

容量限制：四数据视图完整Token缓存理论合计16.10GiB，超过当前12GiB cache预算；三个正式队列预计checkpoint合计56.05GiB，不能与环境/数据/缓存全部常驻60GiB项目预算。需要按协议/分片安排归档，本轮未自动删除资产。
