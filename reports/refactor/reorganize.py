"""One-time, source-preserving organization migration. Baseline is in Git."""
import ast
from pathlib import Path

root = Path(__file__).resolve().parents[2]
if "class DEARTrainer:" not in (root / "common/multistage.py").read_text(encoding="utf-8"):
    raise SystemExit("One-time migration already applied; no files changed.")

def write(relative, text):
    (root / relative).write_text(text, encoding="utf-8")

write("common/objectives.py", '''"""训练目标分发；具体方法的研究逻辑在 <模型目录>/loss.py。

donors/perturb 保留旧导入接口，真实实现归 CIRM-FND 所有。
"""
from common.registry import load_component

def objective(model,h,a,y,d,cfg,donor_rng,alpha_rng,scale=1.):
    """统一损失接口：返回可反向 loss 和已脱离图的日志字典。"""
    return load_component(cfg['model_id'], 'loss').objective(
        model,h,a,y,d,cfg,donor_rng,alpha_rng,scale)

def donors(y,d,generator):
    """兼容旧机制测试入口；仅 CIRM 使用。"""
    return load_component('cirm_fnd','loss').donors(y,d,generator)

def perturb(aux,a,index,alpha):
    """兼容旧机制测试入口；仅 CIRM 使用。"""
    return load_component('cirm_fnd','loss').perturb(aux,a,index,alpha)
''')

for directory in ["ERM", "TextCNN", "BiGRU", "PlainMoE", "EANN-Text", "MDFEND"]:
    write(directory + "/loss.py", f'''"""{directory} 的分类目标入口。

基础 BCE 复用 common.losses；EANN-Text 或 grl_z=True 的 PlainMoE
额外使用 0.1×scale×CE(D(GRL(z)),domain)。公式及参数见 docs/FORMULAS.md。
本文件是有意保留的薄入口，避免各模型复制同一个数值稳定 BCE。
"""
from common.losses import classification_objective as objective
''')

for directory in ["VREx", "GroupDRO"]:
    method = '''# VREx-2：等权源风险均值 + scale × Var(R_d)，unbiased=False。
    stats['risk_variance'] = risks.var(unbiased=False)
    loss = risks.mean() + scale * stats['risk_variance']
''' if directory == "VREx" else '''# GDRO-2：log q_d ← log q_d + η sg(R_d)，η=.01；再做 log-sum-exp 归一化。
    with torch.no_grad():
        model.log_q.add_(.01 * risks.detach())
        model.log_q.sub_(torch.logsumexp(model.log_q, 0))
    # GDRO-3：冻结 q 的梯度，用加权域风险更新分类网络。
    loss = (model.log_q.exp().detach() * risks).sum()
    stats['q'] = model.log_q.exp().tolist()
'''
    write(directory + "/loss.py", f'''"""{directory} 源域风险目标；所有源域必须同时出现在逻辑 batch。"""
import torch
import torch.nn.functional as F
from common.losses import scalar_statistics

def objective(model,h,a,y,d,cfg,donor_rng,alpha_rng,scale=1.):
    output = model.forward_from_hidden(h,a,return_aux=True,domain=d)
    bce = F.binary_cross_entropy_with_logits(output.logits.float(),y.float(),reduction='none')
    stats = {{'cls': bce.mean()}}
    # VREx-1 / GDRO-1：先在域内平均；域间等权，不能按域样本量混成一个均值。
    risks = torch.stack([bce[d == i].mean() for i in range(cfg['num_domains'])])
    assert torch.isfinite(risks).all()
    {method}
    stats['total'] = loss
    return loss, scalar_statistics(stats)
''')

write("M3FEND/loss.py", '''"""M3FEND 真实辅助输入的分类目标；memory 更新由训练器在 optimizer 后执行。"""
import torch.nn.functional as F

def objective_from_output(output, labels):
    """M3-6：L=mean BCEWithLogits(logits, y)，不伪造辅助特征。"""
    loss = F.binary_cross_entropy_with_logits(output.logits, labels.float())
    return loss, {'total': loss.item(), 'cls': loss.item()}
''')

# Relocate intact phase classes, so optimizer/RNG ordering remains unchanged.
path = root / "common/multistage.py"
original = path.read_text(encoding="utf-8")
lines = original.splitlines(keepends=True)
tree = ast.parse(original)
classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
for directory, name in [("DEAR", "DEARTrainer"), ("MERMAID", "MERMAIDTrainer")]:
    node = classes[name]
    code = ''.join(lines[node.lineno - 1:node.end_lineno])
    imports = '''import torch
import torch.nn.functional as F
'''
    if directory == "MERMAID":
        imports += '''import random
import importlib.util
from common.modules import mean_pool
from common.io import ROOT
'''
    write(directory + "/trainer.py", f'''"""{directory} 专属阶段、采样、冻结参数与训练目标。

公共 common.multistage 仅负责阶段运行、资源校准、验证、保存和恢复。
具体公式与阶段清单见 docs/FORMULAS.md。
"""
{imports}
{code}
''')
    write(directory + "/loss.py", f'''"""{directory} 的损失依赖训练阶段，不应降为普通联合 BCE。

真实目标定义在本目录 trainer.py 的 {name}.step；
common.multistage 根据阶段调用它。此模块只提供明确的查阅入口。
"""
''')
first = classes["DEARTrainer"].lineno - 1
last = classes["MERMAIDTrainer"].end_lineno
remaining = ''.join(lines[:first] + lines[last:])
remaining = remaining.replace('from common.training import *', '''import copy
import datetime
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
import psutil
import torch
import yaml
from common.io import ROOT, sha, read_json, write_json, rows, jsonl
from common.data import encoder_identity, split_path
from common.registry import build, DIRECTORIES, load_component
from common.checkpoint import save, restore_rng
from common.training import seed_all, code_hash, make_sampler, optimizer, evaluate, sync

# 兼容旧导入名；实现归属于各自模型目录。
DEARTrainer = load_component('dear', 'trainer').DEARTrainer
MERMAIDTrainer = load_component('mermaid', 'trainer').MERMAIDTrainer''')
remaining = remaining.replace('from common.modules import mean_pool\n', '').replace('import torch.nn.functional as F,importlib.util\n', '')
write("common/multistage.py", remaining)

descriptions = {
"ERM": "ERM-1/2：有效 Token 均值 → 线性 logit；研究基线，编码器由公共层提供。",
"TextCNN": "CNN-1/2：多尺度有效卷积窗口最大池化 → 线性 logit。",
"BiGRU": "GRU-1/2：按真实长度打包的双向 GRU → masked mean → 线性 logit。",
"PlainMoE": "MoE-1/2/3：正文均值路由、五个 TextCNN、门控融合；无领域 embedding。",
"EANN-Text": "EANN-1/2：CNN 特征同时供真假头和训练专用 GRL 领域头使用。",
"VREx": "VREx 的网络与 ERM/PlainMoE 共享；算法差异定义于本目录 loss.py。",
"GroupDRO": "GroupDRO 网络与可恢复域权重 log_q；风险更新见本目录 loss.py。",
"MDFEND": "MDF-1/2/3：已知域 embedding 与注意力文本共同路由的参考模型。",
"M3FEND": "M3-1…6：语义/情感/风格专家、LNN 融合、域记忆读写的额外输入参考。",
"DEAR": "DEAR-paper-reimplementation：原论文式 (1)–(6) 的多粒度与交叉扰动网络。",
"MERMAID": "MERMAID-encoder-controlled：领域专家与 dense gate；阶段训练见 trainer.py。",
}
for directory, description in descriptions.items():
    path = root / directory / "model.py"
    source = path.read_text(encoding="utf-8")
    names = {node.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}
    imports = []
    if 'torch' in names and 'import torch\n' not in source: imports += ['import torch']
    if 'nn' in names: imports += ['from torch import nn']
    if 'F' in names: imports += ['import torch.nn.functional as F']
    shared = sorted(names & {'HeadBase', 'ModelOutput', 'TextCNN', 'mean_pool', 'mlp'})
    if shared: imports += ['from common.modules import ' + ', '.join(shared)]
    source = source.replace('from common.modules import *', '\n'.join(imports))
    source = source.replace('import numpy as np\n', '')
    source = '"""' + description + '\n\n输入 H[B,L,h]、a[B,L]；完整公式和维度见 docs/FORMULAS.md。\n保留原模块参数名称以兼容既有 checkpoint。\n"""\n' + source
    path.write_text(source, encoding="utf-8")

replacements = {
    'common/training.py': {
        'from common.io import *': 'import datetime, json, shutil\nfrom pathlib import Path\nfrom common.io import ROOT, sha, read_json, write_json, rows, jsonl',
        'from common.data import *': 'from common.data import BalancedSampler, encoder_identity, get_features, select_records, split_path',
        'loss=torch.nn.functional.binary_cross_entropy_with_logits(out.logits,y.float()); stats={\'total\':loss.item(),\'cls\':loss.item()}': "from common.registry import load_component\n        loss,stats=load_component('m3fend','loss').objective_from_output(out,y)",
        "[ROOT/d/'model.py' for d in DIRECTORIES.values() if (ROOT/d/'model.py').exists()]": "[p for d in DIRECTORIES.values() for p in (ROOT/d).glob('*.py')]",
    },
    'common/data.py': {'from common.io import *': 'import shutil\nfrom common.io import ROOT, sha, read_json, write_json, rows'},
    'common/checkpoint.py': {'from common.io import *\n': ''},
    'common/evaluation.py': {'from common.training import *': '''import os
from pathlib import Path
from common.io import ROOT, sha, rows, write_json, jsonl
from common.data import encoder_identity, split_path, select_records, get_features
from common.registry import build
from common.training import seed_all, device_for, code_hash, evaluate'''},
}
for relative, pairs in replacements.items():
    text = (root / relative).read_text(encoding='utf-8')
    for old, new in pairs.items():
        assert old in text, (relative, old)
        text = text.replace(old, new)
    write(relative, text)

print('Model ownership and explicit imports reorganized')
