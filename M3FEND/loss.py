"""M3FEND 真实辅助输入的分类目标；memory 更新由训练器在 optimizer 后执行。"""

import torch.nn.functional as F


def objective_from_output(output, labels):
    """M3-6：L=mean BCEWithLogits(logits, y)，不伪造辅助特征。"""
    loss = F.binary_cross_entropy_with_logits(output.logits, labels.float())
    return loss, {"total": loss.item(), "cls": loss.item()}
