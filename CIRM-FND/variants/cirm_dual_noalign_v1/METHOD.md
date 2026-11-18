# cirm_dual_noalign_v1

无内容对齐。父版本为 `cirm_dual_cond_v1`。本方法对应 Issue #6 修订 1 的 R0。

只保留真假 BCE 和领域映射上的源域 CE。内容域头的兼容张量沿用旧 D 初始化，训练中没有前向调用和梯度。

沿用未训练 D 的独立双映射、5 个 TextCNN 专家、路由、线性真假头、全文编码和源域采样。每个逻辑批只计算一次目标，分桶执行后恢复采样顺序。外部仅需正文即可推理。训练的辅助项按第一轮为零、接下来两轮线性爬升的旧函数缩放。

[冻结数学与训练契约](../../../reports/issue-6/task_contract.md) · [完整逻辑批实现](../../../cirm_attempts/issue6_methods.py)
