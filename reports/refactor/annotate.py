"""Insert audited equation/shape comments without changing executable statements."""
from pathlib import Path
root = Path(__file__).resolve().parents[2]
if "ERM-1：z=Pool" in (root / "ERM/model.py").read_text(encoding="utf-8"):
    raise SystemExit("Formula annotations already applied; no files changed.")
annotations = {
"ERM/model.py": {"z = mean_pool": "ERM-1：z=Pool(H,a)[B,h]；ERM-2：logit=wᵀz+b，BCE 在 loss.py。"},
"TextCNN/model.py": {"z = self.features": "CNN-1：有效窗口池化得到 [B,320]；CNN-2：线性二分类。"},
"BiGRU/model.py": {"p = nn.utils": "GRU-1：打包真实序列长度，双向各 256 隐藏单元，padding 不进入循环。", "z = mean_pool": "GRU-2：解包后 [B,L,512]，masked mean 得 [B,512]。"},
"PlainMoE/model.py": {"g = self.router": "MoE-1：g=softmax(MLP(Pool(H,a)))，仅由正文决定。", "e = torch.stack": "MoE-2：五个独立 CNN → [B,5,320]。", "z = (g.unsqueeze": "MoE-3：z=Σ g_k e_k；无 CIRM mask 或 CF 训练。"},
"EANN-Text/model.py": {"self.domain_head": "EANN-2：训练专用 Ds 类领域头；GRL(z) 和 0.1 辅助权重见 loss.py。", "z = self.features": "EANN-1：共享 CNN 表示 z[B,320]，真假头与领域头均有 384 隐藏单元。"},
"GroupDRO/model.py": {"self.register_buffer": "GDRO-2：log q 初始化为 -log(Ds)，作为 buffer 随 best/last 恢复。"},
"MDFEND/model.py": {"weights = (": "MDF-1：学习型注意力池化 H，屏蔽 padding。", "g = self.router": "MDF-2：concat(已知域 embedding, pooled text) → 5 维门控。", "z = (g.unsqueeze": "MDF-3：五个 linear-convolution 专家融合；额外已知域输入决定参考身份。"},
"M3FEND/model.py": {"s = (": "M3-1：语义注意力池化，与 190 情感+32 风格拼接并 L2 归一化。", "topic = (": "M3-2：域内 prototype attention，温度逆系数 32。", "att = torch.einsum": "M3-3：跨域 attention → general domain embedding。", "e = torch.stack": "M3-4：7 semantic + 7 emotion + 2 style = 16 个 [B,320] 专家。", "fused = torch.expm1": "M3-5：expm1(W @ log1p(abs(E)+1e-7))；W[1,50,16] 为可训练 Parameter。", "self.memory[d].mul_": "M3-7：写入率 .05；只更新当前 batch 出现的域，调用发生在 optimizer.step 后。", "centers = (": "M3-8：仅源训练特征初始化每域 10 个 KMeans 原型；seed=2021,n_init=10。"},
"DEAR/model.py": {"global_ = self.global_projection": "原论文式 (1)–(3)：CLS 全局视角、global→local、local→local 三个视角。", "gl = (g_att": "global→local 同一 query 按有效 query 数累计，替代公共代码硬编码 512。", "weights = perspectives": "式 (1)–(3)：三视角特征均值 softmax 权重，再做加权聚合。", "c = F.relu": "content/event generators，各输出 128 维；这两个分支在 refinement 中继续训练。", "index = torch.randperm": "式 (4)/(6)：当前源 batch 随机交叉配对；这不是 CIRM 的同标签跨域 donor 规则。", "if self.perturbation": "Gaussian 是单列公共代码扰动对照；默认采用下面的 paper AdaIN 分支。", "cp = alpha": "式 (4)/(6)：按印刷公式的 AdaIN(e_j,c_i) 与 AdaIN(c_j,e_i) 顺序。"},
"DEAR/trainer.py": {"model.zero_grad": "阶段切换清除所有旧梯度，避免冻结参数的残留梯度影响新阶段裁剪。", "cls = F.cross_entropy": "式 (5)/(7)：两条扰动路径的真假 CE；交叉路径使用配对样本标签。", "loss = cls +": "式 (8)：L_rep=L_auth + .4 L_event。", "keep = F.cross_entropy": "式 (9)：正确分支保持正确标签，discriminators 与编码投影冻结。", "yr = torch.randint": "式 (10)：另一分支用均匀随机真假/领域标签混淆；随机状态须保存。", "loss = 0.6": "式 (11)：L_refine=.6 L_keep + .4 L_confuse，仅两 generator 更新。"},
"MERMAID/model.py": {"if not any": "合并后的专家冻结时禁用 dropout；不把冻结误当作只 requires_grad=False。", "gates = self.gate": "论文式 (3)–(7) 的门控路径；预测阶段不需要真实领域 ID。", "p = (gates": "概率混合 p=Σg_k sigmoid(logit_k)，与 logits 混合不同。"},
"MERMAID/trainer.py": {"rng = random.Random": "仅在 source_train 内按域/类别分成互斥 base/adapt 子集，固定划分 seed=2021。", "model.zero_grad": "阶段切换清空残留梯度；每一阶段由公共生命周期创建独立 optimizer。", "weights = len(pool)": "式 (1)：当前训练子集的类权重 N/(2N_y)，不读取 source_val/target 统计。", "l1 = sum": "式 (1)：专家 L1 系数固定 1e-5（适配选择），与 AdamW weight_decay 不同。", "penalty = (": "式 (2)：confidence 正则；总域预训练目标为 CE - .1*penalty。", "error = (y": "式 (3)–(7)：按专家误差和 gate 权重构造专家选择项。", "return bce + l1": "门控联合目标：BCE + L1 + .5 L_expert + .1 L_domain。", "merged = mod.get_models": "作者 TIES：K=35%，dis-mean，λ=1；destination base_j 为任务向量基准。"},
}
for relative, mapping in annotations.items():
    path=root/relative;out=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        for prefix,comment in mapping.items():
            if line.lstrip().startswith(prefix):out.append(line[:len(line)-len(line.lstrip())]+'# '+comment)
        out.append(line)
    path.write_text('\n'.join(out)+'\n',encoding='utf-8')

docstrings={
"common/training.py": {
"seed_all": "统一 Python/NumPy/CPU/CUDA seed；固定 6 个 CPU 线程，不启用 cuDNN benchmark。",
"code_hash": "训练身份：公共代码与各模型全部 Python 组件；loss/trainer 的变化也会改变身份。",
"optimizer": "AdamW：bias/一维参数不衰减，其余用 cfg.weight_decay；固定学习率，无 LR scheduler。",
"evaluate": "只评估调用者授权的数据视图；按域等权 F1 选模，分批推理 B=16。",
"train_step": "一个完整逻辑 batch：全部开启目标→backward→全局范数裁剪→AdamW→可选 memory 写入。",
"calibrate": "真实源特征上临时模型完整运行 3 步；记录身份/显存/内存/时间，不改变正式初始化。",
"run": "入口流水线：协议检查→源数据/缓存→资源校准→模型训练→源选模→独立进程恢复检查。",
"main": "模型目录 train.py 的公共 CLI；--resume 只接受代码/配置/数据/编码器身份全匹配。",
},
"common/multistage.py": {"run_multistage": "多阶段生命周期；研究目标在 DEAR/trainer.py 与 MERMAID/trainer.py。每阶段先临时校准，再用独立 optimizer 训练并保存边界。"},
"common/data.py": {"select_records": "按 manifest 读取单独的源训练/源验证文件；默认禁止 target_test。", "encoder_identity": "核对固定 revision 和全部 encoder 资产 hash，不接受静默替换权重。", "get_features": "式 (2)：frozen eval encoder → Token H；按文本/encoder/长度寻址共享 FP16 缓存。"},
"common/checkpoint.py": {"rng_state": "保存 Python/NumPy/Torch CPU/CUDA 与 sampler/donor/alpha 独立随机流。", "save": "保存下游全部参数/缓冲区、optimizer、调度步数、随机状态和 encoder 精确引用。"},
}
import ast
for relative,mapping in docstrings.items():
    path=root/relative;text=path.read_text(encoding='utf-8');lines=text.splitlines();tree=ast.parse(text);inserts=[]
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in mapping:
            inserts.append((node.body[0].lineno-1,'    """'+mapping[node.name]+'"""'))
    for at,line in sorted(inserts,reverse=True):lines.insert(at,line)
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Formula and lifecycle comments inserted')
