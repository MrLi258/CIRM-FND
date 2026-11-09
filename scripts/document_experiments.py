"""从实际 YAML、结构参数与实测报告生成逐模型科研文档。

说明正文是人工核对的代码契约；数值由配置/产物读取，避免手抄数值漂移。
不会训练模型或读取目标评分。--check 检查文档里的配置 hash 是否仍匹配。
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from common.io import ROOT, read_json, write_json, sha
from common.registry import DIRECTORIES, build

FORMULAS = {
    "erm": [
        ("ERM-1", "z = Σ_t a_t H_t / Σ_t a_t", "model.py: mean_pool；z[B,h]，仅有效 Token 进入平均。"),
        ("ERM-2", "logit = wᵀz+b；L = mean BCEWithLogits(logit,y)", "model.py: classifier；loss.py → common.losses，输入标签 0=real、1=fake。"),
    ],
    "textcnn": [
        ("CNN-1", "v_w = max_valid ReLU(Conv_w(H))；z = concat_w v_w", "common/modules.py: TextCNN；w∈{1,2,3,5,10}，每窗64通道，z[B,320]。"),
        ("CNN-2", "logit=wᵀz+b；L=mean BCEWithLogits(logit,y)", "model.py: classifier；loss.py 复用基础 BCE。短于卷积核时只允许一个补零窗口。"),
    ],
    "bigru": [
        ("GRU-1", "U=BiGRU(pack(H,valid_lengths))", "model.py: gru；单层，双向各256隐藏维；先打包避免 padding 进入循环。"),
        ("GRU-2", "z=Pool(unpack(U),a)；logit=wᵀz+b；L=BCE", "model.py: forward_from_hidden；z[B,512]。使用统一 final H，与原作者 embedding-only/attention 配方有差异。"),
    ],
    "plain_moe": [
        ("MoE-1", "g=softmax(W₂ ReLU(W₁ Pool(H,a)+b₁)+b₂)", "model.py: router；h→128→5，不输入 domain ID。"),
        ("MoE-2", "E_k=TextCNN_k(H)，k=1…5", "model.py: experts；独立参数；E[B,5,320]。"),
        ("MoE-3", "z=Σ_k g_k E_k；logit=wᵀz+b；L=BCE", "model.py: 门控融合。默认没有 CIRM mask/CF/专门化项。"),
        ("MoE-GRL", "L=BCE + .1·s(t)·CE(D(GRL(z)),d)", "仅 configs/grl_z.yaml 开启；领域头320→128→Ds，GRL为-1。"),
    ],
    "eann_text": [
        ("EANN-1", "z=TextCNN(H)；logit=C(z)", "model.py: features/classifier；C为320→384→1。"),
        ("EANN-2", "L=BCE + .1·s(t)·CE(D(GRL(z)),d)", "loss.py → common.losses；D为320→384→Ds，GRL前向恒等、反向-1；领域项正号相加。仅正文适配，不含图像。"),
    ],
    "vrex": [
        ("VREx-1", "R_d=mean_{i:domain_i=d} BCE_i", "loss.py: risks；每个逻辑batch必须含所有源域。"),
        ("VREx-2", "L=mean_d R_d + s(t)·Var_d(R_d)", "loss.py；方差 unbiased=False，固定系数1；不是对逐样本loss求方差。"),
    ],
    "groupdro": [
        ("GDRO-1", "R_d=mean_{i:domain_i=d} BCE_i", "loss.py: risks；默认 ERM，也有 PlainMoE 对照骨干。"),
        ("GDRO-2", "log q_d ← log q_d + .01·sg(R_d)，再减 logsumexp", "model.py 中初始 q=1/Ds；loss.py 无梯度更新 q，buffer 随checkpoint恢复。"),
        ("GDRO-3", "L=Σ_d sg(q_d)·R_d", "loss.py；使用本步更新后的 q；当前不使用 s(t) 预热 q。"),
    ],
    "cirm_fnd": [
        ("(1)", "S={(x_i,y_i,d_i)}，训练只包含源域", "common/data.py: select_records、BalancedSampler；d为源域索引，不是目标推理输入。"),
        ("(2)", "H=Fθ(x,a)；H←a⊙H", "common/modules.py: TextModel；common/data.py: get_features。真实 encoder 冻结/eval，H[B,L,768]。"),
        ("(3)", "M=σ(W₂ tanh(W₁H+b₁)+b₂)⊙a", "model.py: mask_net；768→128→1，M[B,L,1]，无额外 LayerNorm。"),
        ("(4)", "Hc=M⊙H；Hs=(1−M)⊙H", "model.py: hc/hs；互补代数关系不等于已证明因果解耦。"),
        ("(5)", "c=Pool(Hc,a)；u=Pool(Hs,a)", "common/modules.py: mean_pool；c/u[B,768]，除以有效长度。"),
        ("(6)", "q_s=softmax(D_s(u))；q_c=softmax(D_c(GRL(c)))", "model.py: specific/invariant；loss.py 调用；两个头均768→128→Ds。"),
        ("(7)", "L_s=CE(D_s(u),d)；L_a=CE(D_c(GRL(c)),d)", "loss.py；两项正号相加，GRL内部已反转梯度。"),
        ("(8)", "g=softmax(MLP(c))", "model.py: router；768→128→5，g[B,5]。"),
        ("(9)", "v_{k,w}=max_valid ReLU(Conv_{k,w}(Hc))", "common/modules.py: TextCNN；w={1,2,3,5,10}，64通道；屏蔽无效窗口。"),
        ("(10)", "e_k=concat_w v_{k,w}", "e_k[B,320]；五专家参数独立。"),
        ("(11)", "z=Σ_k g_k e_k", "model.py；z[B,320]。"),
        ("(12)", "p=σ(wᵀz+b)；P=[1−p,p]", "model.py 返回 logits；common/modules.py: distribution；正类是假新闻。"),
        ("(13)", "L_cls=mean BCEWithLogits(logit,y)", "loss.py；基础分类项不乘辅助预热 scale。"),
        ("(14)", "U_j=Broadcast(sg(u_j))", "loss.py: donors/perturb；j来自同batch、同标签、不同源域。"),
        ("(15)", "H~=sg(Hc+(1−α)Hs+α(1−M)u_j)⊙a", "loss.py: perturb；α~U[0,alpha_max]。整个构造停止梯度，padding再次置零。"),
        ("(16)", "M~=Gφ(H~)；Hc~=M~⊙H~", "loss.py 调用同一 model.forward_from_hidden；仍对共享参数有梯度。"),
        ("(17)", "c~=Pool(Hc~,a)；g~=Rω(c~)", "重新计算路由，不对已得到的 clean gate 做静态扰动。"),
        ("(18)", "e_k~=E_k(Hc~)；z~=Σ_k g_k~e_k~", "同一组五专家与分类器，无第二套模型参数。"),
        ("(19)", "p~=σ(wᵀz~+b)；P~=[1−p~,p~]", "不重新执行冻结 encoder。"),
        ("(20)", "JS(p,q)=½KL(p||m)+½KL(q||m)，m=(p+q)/2", "common/modules.py: js；FP32、eps=1e-8，逐样本返回。"),
        ("(21)", "L_r=mean_valid JS(sg(g),g~)；L_p=mean_valid JS(sg(P),P~)", "仅有合法 donor 的 anchors；空集合为同设备零标量。草稿 λ_cf·β 拆为独立 prediction 权重。"),
        ("(22)", "L_sp=mean_i H(g_i)−H(mean_i g_i)", "loss.py；负值合法，不取绝对值；同时记录样本熵与batch熵。"),
        ("(23)", "L=L_cls+s(t)(λ_sL_s+λ_aL_a+λ_rL_r+λ_pL_p+λ_spL_sp)", "默认系数 .1/.1/1/1/.01；scale由训练器提供。pilot前10步scale=0，接着20步线性至1。"),
    ],
    "mdfend": [
        ("MDF-1", "α=softmax(mask(W_aH+b_a))；v=Σ_t α_t H_t", "model.py: attention；学习型注意力池化。"),
        ("MDF-2", "g=softmax(MLP([embedding(d),v]))", "已知领域d必须提供；输入1536→384→5，与纯正文DG分轨。"),
        ("MDF-3", "z=Σ_k g_k TextCNN_k(H)；logit=MLP_BN(z)", "五专家无卷积ReLU；classifier320→384→1、BN/ReLU/dropout=.2；L=BCE。"),
    ],
    "m3fend": [
        ("M3-1", "f=normalize([attention_pool(H),emotion190,style32])", "model.py: memory_features；h=768时f[B,990]；辅助输入不允许零填补。"),
        ("M3-2", "A_{d,m}=softmax_m(32·topic_fc(f)ᵀM_{d,m})；S_d=Σ_m A_{d,m}M_{d,m}", "每域10个prototype；M[Ds,10,990]是buffer。"),
        ("M3-3", "b_d=softmax_d(32·S_dᵀdomain_fc(f))；v=Σ_d b_d embedding_d", "general domain embedding 与当前已知域embedding拼接后产生50维gate。"),
        ("M3-4", "E=stack(7 semantic,7 emotion,2 style experts)", "语义CNN；情感190→256→320；风格32→256→320；E[B,16,320]。"),
        ("M3-5", "Z=expm1(W·log1p(abs(E)+1e−7))；z=Σ_j gate_j Z_j", "W[1,50,16]为Parameter，50个LNN组合；z[B,320]。"),
        ("M3-6", "logit=classifier(z)；L=BCEWithLogits(logit,y)", "本目录loss.py；memory不是由optimizer直接学习。"),
        ("M3-7", "M_d←M_d⊙(1−.05 mean_i A_i)+.05 Σ_i A_i f_i/N_d", "update_memory：optimizer之后，以该batch更新前的attention特征写入；只更新出现的域。"),
        ("M3-8", "M_d←KMeans_10(source_train_features_d)", "initialize_memory；seed2021、n_init10，仅源训练；best memory对应best选模时刻。"),
    ],
    "dear": [
        ("原文(1)–(3)", "v_g=W_g tanh(W_pool H_CLS)；V_l=W_lH；Att(Q,K,V)=softmax(QKᵀ/√128)V", "model.py：global、global→local、local→local；单注意力头与有效padding mask。"),
        ("聚合实现", "r=Σ_j softmax_j(mean_features(v_j))·v_j；c=ReLU(G_c r)，e=ReLU(G_e r)", "三视角聚合与两个128维generator；global→local按有效query数累计，local→local按有效query求和。"),
        ("原文(4)/(6)", "c'=αc+(1−α)AdaIN(e_j,c)；e'=βe+(1−β)AdaIN(c_j,e)", "默认paper AdaIN；α、β逐样本Uniform[0,1]；随机batch配对；AdaIN按特征维均值/总体标准差，eps=1e-5。"),
        ("原文(5)/(7)/(8)", "L_rep=CE(C(c'),y)+CE(C(e'),y_j)+.4[CE(D(e'),d)+CE(D(c'),d_j)]", "trainer.py: representation_cp；全部下游投影、generator、discriminator更新；encoder仍冻结。"),
        ("原文(9)", "L_keep=CE(C(c),y)+CE(D(e),d)", "trainer.py: refinement；只更新两个generator，其他参数冻结。"),
        ("原文(10)/(11)", "L_confuse=CE(C(e),y_rand)+CE(D(c),d_rand)；L_ref=.6 L_keep+.4 L_confuse", "随机标签均匀采样；冻结的discriminators保持eval，梯度仍穿过它们更新generator。"),
        ("Gaussian 对照", "c'=c+N(0,1)·std_batch(e)；e'=e+N(0,1)·std_batch(c)", "dear_public_gaussian.yaml 只替换扰动，仍保留两阶段；不是逐字节公共代码复现。"),
    ],
    "mermaid": [
        ("阶段构造", "Ds 个 base，Ds(Ds−1) 个有序 adapt，merge，domain pretrain，joint", "trainer.py；Weibo21留一域时8+56+2=66个可训练阶段；merge不执行AdamW。"),
        ("原文(1)", "L_expert=mean[w_y BCE(expert(x),y)]+1e−5||θ_expert||₁；w_y=N/(2N_y)", "base在本域base子集；i→j从base_i恢复，在j的adapt子集训练。x=mean valid token H。"),
        ("TIES", "merged_j=TIES(base_j,{adapt_i_j}_{i≠j})", "作者get_models；K=35%、dis-mean、λ=1；无target-trained祖先。"),
        ("原文(2)", "L_domain_pre=CE(D(v),d)−.1 Σ_k[.5−abs(.5−softmax(D(v))_k)]", "v=pre_gate(x)，768→1024→1024→64；专家冻结且eval。"),
        ("原文(3)–(7)", "g=softmax(G(v))；p=Σ_k g_k p_k；L_sel=mean[abs(y−p_k)g_k+(1−abs(y−p_k))(1−g_k)]", "model.py 概率混合；trainer.py 专家选择辅助项。"),
        ("联合目标", "L=BCE(p,y)+1e−5||θ_trainable||₁+.5 L_sel+.1 CE(D(v),d)", "训练pre_gate/domain_detector/gate；不更新合并后的experts。"),
    ],
}

STRUCTURE = {
    "erm": "masked mean(h=768)；线性768→1；无下游dropout。",
    "textcnn": "CNN窗口1/2/3/5/10，各64通道，ReLU；拼接320→1；无下游dropout。",
    "bigru": "单层双向GRU，hidden_size=256/方向，batch_first=True；packed lengths；512→1；默认GRU dropout=0。",
    "plain_moe": "5个独立CNN，各窗口1/2/3/5/10×64；router768→128→5；classifier320→1；grl_z变体增加320→128→Ds领域头。",
    "eann_text": "CNN320维；真假MLP320→384→1；领域MLP320→384→Ds；GRL=-1，领域系数固定0.1。",
    "vrex": "默认ERM骨干，configs/plain_moe.yaml 切换PlainMoE。风险方差系数固定1，使用总体方差unbiased=False。",
    "groupdro": "默认ERM骨干，configs/plain_moe.yaml 切换PlainMoE。q初始均匀，指数更新率η固定0.01；log_q为buffer。",
    "cirm_fnd": "mask768→128(Tanh)→1(Sigmoid)；router768→128(ReLU)→5；5×CNN，每个320维；classifier320→1；两个领域头各768→128→Ds；无LayerNorm/下游dropout。",
    "mdfend": "注意力768→1；已知域embedding Ds×768；router1536→384→5；5个CNN不加ReLU；classifier320→384(BN/ReLU/dropout0.2)→1。",
    "m3fend": "7 semantic CNN + 7 emotion MLP(190→256→320) + 2 style MLP(32→256→320)；特征MLP每层BN/ReLU/dropout0.2；LNN权重[1,50,16]；memory[Ds,10,990]；router1536→384→50；classifier320→384(BN/ReLU/dropout0.2)→1；memory attention逆温度32、写入率0.05。",
    "dear": "CLS pooler768→128、local768→128、global_projection128→128；单head attention；两个generator128→128 ReLU；两个判别器128→64(ReLU/dropout0.2)→2/Ds；λ1=.4、λ2=.6固定；默认AdaIN，Gaussian由dear_perturbation切换。",
    "mermaid": "Ds个专家768→256(ReLU/dropout0.2)→128(ReLU)→1；pre_gate768→1024→1024→64(ReLU)；domain/gate各64→Ds；L1=1e-5、gate专家损失=.5、gate领域损失=.1、domain pretrain正则=.1；TIES K35/dis-mean/λ1。",
}

FIELD_NOTES = {
    "dataset": "数据身份；weibo21中文，en3英文；决定精确encoder锁。",
    "protocol": "DG留一域或作者已知域reference；禁止把reference加入DG主表。",
    "target_domain": "选择已经生成的split目录；DG训练不读取该域；reference使用seen。",
    "profile": "只接受matched_frozen_v1/upstream_compat_v1；finetune未实现。",
    "run_stage": "决定步数、验证频率和辅助调度，smoke/pilot/formal不能混入同一结果表。",
    "hardware_profile": "当前仅支持local_rtx5060ti_16gb；阈值与代码中固定预算对应，不是通用硬件自动调优。",
    "seed": "模型/训练采样随机种子；--seed覆盖；正式队列为2021/2022/2023。",
    "split_seed": "划分身份记录；训练器不会据此重建split。现有manifest已固定2021，需另建协议才能改变划分。",
    "device": "auto按doctor结果选择5060Ti；也可cpu/cuda:0。多阶段资源校准仍依赖CUDA API。",
    "max_length": "包含special tokens的截断/右padding长度；改变后会产生新的缓存。",
    "num_domains": "启动时由source_domain_mapping.json覆盖；不是可任意调大的类别数。",
    "h": "编码器输出维度，当前真实权重为768；仅改YAML不会改变encoder结构。",
    "batch_size": "完整逻辑batch，不等于编码器提取batch；DG须可整除源域数，reference自然抽样。",
    "compute_dtype": "实际计算只接受float32；不是AMP开关。",
    "cache_storage_dtype": "声明字段，当前缓存实现固定FP16；读取时转FP32，修改字段不自动切换实现。",
    "cache_mode": "声明字段，当前实现为frozen Token H；没有在线微调cache分支。",
    "num_workers": "声明字段，当前按需同步读取npz，没有DataLoader worker池；修改不产生多进程读取。",
    "gradient_accumulation_steps": "当前只接受1；不允许用任意微batch累积冒充跨域逻辑batch。",
    "steps": "单阶段非空时决定优化步数；null时epochs×ceil(N/B)。多阶段不读取，见stage_steps。",
    "max_train_samples": "源训练工程子集上限；null全量；固定2021按域×标签选子集。",
    "max_val_samples": "源验证子集上限；null全量；不读取目标分数。",
    "lr": "下游AdamW固定学习率；没有学习率预热/衰减scheduler。",
    "weight_decay": "AdamW decoupled decay；bias及一维参数不衰减。与MERMAID的显式L1不同。",
    "grad_clip": "单阶段全局梯度范数上限；DEAR/MERMAID当前固定1.0，未从此字段读取。",
    "alpha_max": "仅CIRM反事实强度上限；不控制DEAR AdaIN/Gaussian。",
    "warmup_steps": "非formal辅助损失预热步数；不是lr warmup。仅消耗scale的算法生效。",
    "ramp_steps": "非formal辅助权重线性爬升步数。",
    "epochs": "单阶段formal最大epoch；多阶段当前固定每阶段20 epoch，YAML同值不表示可自动覆盖。",
    "patience": "formal按源验证连续不改善次数早停；多阶段只在refinement/gate_joint最终阶段生效。",
    "warmup_epochs": "formal辅助项预热epoch数，乘当前ceil(N/B)。",
    "ramp_epochs": "formal辅助项线性爬升epoch数。",
    "stage_steps": "DEAR/MERMAID非formal每阶段真实更新数；每阶段另外3步临时校准；formal忽略此字段。",
    "paper_result_reproduced": "状态标签false，不是训练开关；不得将工程通过改写为论文结果复现。",
    "model_id": "注册表路由到对应目录的model/loss/trainer。",
    "implementation_variant": "实现身份标签，本身不切换网络；真正开关另列。",
}


def flattened(cfg):
    result={}
    for key,value in cfg.items():
        if isinstance(value,dict):result.update({key+'.'+k:v for k,v in value.items()})
        else:result[key]=value
    return result


def display(value):
    return '—' if value == '__missing__' else json.dumps(value,ensure_ascii=False)


def full_counts(cfg):
    p=ROOT/'data/splits'/cfg['dataset']/cfg['protocol']/cfg['target_domain']
    return tuple(len((p/(split+'.ids')).read_text().splitlines()) for split in ['source_train','source_val'])


def resource_rows():
    components={r['model_id']:r for r in read_json(ROOT/'reports/FORMAL_COMPONENT_PROBES.json')['runs']}
    reference={r['model_id']:r for r in read_json(ROOT/'reports/refactor/REFERENCE_RESOURCE_PROBES.json')['runs']}
    encoders=read_json(ROOT/'reports/ENCODER_RESOURCE_PROBE.json')['probes']
    runs={r['model_id']:r for r in read_json(ROOT/'reports/RUN_INDEX.json')}
    result=[]
    for mid,directory in DIRECTORIES.items():
        cfg=yaml.safe_load((ROOT/directory/'configs/formal.yaml').read_text())
        ntrain,nval=full_counts(cfg);rd=ROOT/runs[mid]['run_dir'];actual=read_json(rd/'resource_usage.json')
        if mid in components:
            r=components[mid];stages=r['stages'];train_seconds=r['estimated_max_epoch20_optimization_seconds'];val_seconds=r['estimated_20_validation_seconds'];io_seconds=r['estimated_40_checkpoint_seconds'];basis='当前Weibo21 politics源折、B32完整三步/阶段校准'
        else:
            r=reference[mid];stages=[r['calibration']];train_seconds=r['estimated_20epoch_training_seconds'];val_seconds=r['estimated_20epoch_validation_seconds'];io_seconds=0;basis=f"B32真实reference子集{r['probe_source_train_n']}/{r['probe_source_val_n']}短测，按全量线性外推"
        encoder=next(e for e in encoders if e['dataset']==cfg['dataset'] and e['max_length']==cfg['max_length'])
        cold=math.ceil((ntrain+nval)/16)*encoder['seconds_per_batch']
        extra=0
        if mid in ['dear','mermaid']:
            phase=next(p for p in read_json(ROOT/'reports/PHASE_RESUME_CHECK.json')['models'] if p['model'].lower()==mid)
            prd=ROOT/phase['uninterrupted'];pt=read_json(prd/'resource_usage.json')['elapsed_seconds'];pc=read_json(prd/'stage_calibration.json');extra=max(0,pt-2*sum(x['seconds_per_step']*x['steps'] for x in pc))
        model=build(cfg);parameters=sum(p.numel() for p in model.parameters())
        active_parameters={}
        if mid=='dear':active_parameters={'representation_cp':parameters,'refinement':sum(p.numel() for block in [model.content_generator,model.event_generator] for p in block.parameters())}
        if mid=='mermaid':active_parameters={'base/adapt（单个专家）':sum(p.numel() for p in model.experts[0].parameters()),'gate_domain':sum(p.numel() for block in [model.pre_gate,model.domain_detector] for p in block.parameters()),'gate_joint':sum(p.numel() for block in [model.pre_gate,model.domain_detector,model.gate] for p in block.parameters())}
        del model
        output_bytes=sum(p.stat().st_size for p in rd.rglob('*.pt'))
        result.append(dict(model_id=mid,directory=directory,dataset=cfg['dataset'],protocol=cfg['protocol'],batch_size=cfg['batch_size'],train_n=ntrain,val_n=nval,head_parameters=parameters,active_stage_parameters=active_parameters,stage_details=[{k:s[k] for k in ['stage','batch_size','seconds_per_step','peak_reserved_gib','maximum_epoch20_steps'] if k in s} for s in stages],encoder_peak_reserved_gib=encoder['peak_reserved_gib'],head_peak_reserved_gib=max(x['peak_reserved_gib'] for x in stages),process_ram_gib=max([encoder['ram_gib']]+[x['ram_gib'] for x in stages]),train_seconds=train_seconds,validation_seconds=val_seconds,checkpoint_seconds=io_seconds,multistage_overhead_proxy_seconds=extra,cold_source_encoder_seconds=cold,warm_point_minutes=(train_seconds+val_seconds+io_seconds+extra)/60,cold_point_minutes=(train_seconds+val_seconds+io_seconds+extra+cold)/60,smoke_loop_seconds=actual['elapsed_seconds'],smoke_new_steps=actual['optimizer_steps'],checkpoint_mib=output_bytes/2**20,source_cache_gib=(ntrain+nval)*cfg['max_length']*(768*2+8)/2**30,basis=basis,source_run=runs[mid]['run_dir'],limitations='3-step timing is noisy; no cold downloads/process startup/independent reload; target evaluation excluded; reference full KMeans/I/O not separately measured'))
    return result


def write_docs():
    index=ROOT/'docs';index.mkdir(exist_ok=True)
    resources=resource_rows();resource_map={r['model_id']:r for r in resources}
    config_hashes={};links=[]
    for mid,directory in DIRECTORIES.items():
        base=ROOT/directory;docs=base/'docs';docs.mkdir(exist_ok=True)
        configurations={s:yaml.safe_load((base/'configs'/(s+'.yaml')).read_text()) for s in ['smoke','pilot','formal']}
        smoke=configurations['smoke'];flat={s:flattened(c) for s,c in configurations.items()};keys=list(dict.fromkeys(k for c in flat.values() for k in c))
        text=[f'# {directory} 实验参数说明','',f'实现身份：`{smoke["implementation_variant"]}`；输入协议：`{smoke["protocol"]}`。本文从三个实际 YAML 生成，结构说明按当前代码核对。','', '## 网络结构与固定算法参数','',STRUCTURE[mid],'','这些结构常量目前写在 model.py/trainer.py 中，未开放成通用 YAML 参数；仅在 YAML 添加同名字段不会自动改变结构。修改结构后必须单列实现身份并重新校准。','', '## 配置逐项说明','', '| 字段 | smoke | pilot | formal | 含义／当前生效范围 |','|---|---|---|---|---|']
        for key in keys:
            if key.startswith('loss.'):
                note='CIRM式(23)对应辅助项系数；乘s(t)。' if mid=='cirm_fnd' else '本模型不读取这个CIRM模板字段；不能用它调本模型损失。'
            else:note=FIELD_NOTES.get(key,'见本模型结构/变体说明。')
            if key in ['warmup_steps','ramp_steps','warmup_epochs','ramp_epochs'] and mid not in ['cirm_fnd','vrex','eann_text','plain_moe']:note+=' 本模型当前不消费辅助scale。'
            if key=='batch_size' and mid=='mermaid':note+=' base/adapt固定B16；此字段只决定gate阶段总batch。'
            if key=='steps' and mid in ['dear','mermaid']:note='本模型忽略此字段；pilot.yaml的100也不代表100步！非formal按stage_steps×阶段数。'
            text.append('| '+key+' | '+' | '.join(display(flat[s].get(key,'__missing__')) for s in ['smoke','pilot','formal'])+' | '+note+' |')
        text+=['','## 优化、采样与选择规则','', '- AdamW：betas=(0.9,0.999)、eps=1e-8；学习率固定。bias/一维参数无weight decay。checkpoint中的scheduler字段记录步数/辅助调度元数据，不是学习率调度器。', '- 中文DG留一域：8个源域；smoke每域2条，共16，pilot/formal每域4条，共32。域内保留自然标签分布。英文DG为2个源域且保持B16/B32。reference按当前源训练视图自然随机取batch，不要求按域平衡。', '- seed控制初始化与训练采样；split、工程子集、MERMAID base/adapt划分和M3 KMeans另外固定2021。改变seed不改变已有划分。', '- 源验证每个batch按B16评估；主选模指标为各源域Macro-F1等权平均，其次更低BCE，再其次保留更早checkpoint。formal patience=5；smoke/pilot不早停。目标域没有参与选模。']
        if mid in ['dear','mermaid']:
            text+=['- 多阶段每阶段重新创建optimizer，冻结集在trainer.py显式切换；仅最后refinement/gate_joint阶段做源验证选模。formal每阶段20 epoch；前置阶段没有早停。','- 每阶段先在临时模型校准3步并恢复随机状态，再做真实stage_steps更新。Weibo21 smoke：DEAR 2×3=6步，MERMAID(8+56+2)×3=198步。其pilot配置仍每阶段3步，尚未作为100-step源域pilot执行。']
            text+=['','| 阶段 | 此阶段可训练参数量（不含冻结encoder） |','|---|---:|']+[f'| {phase} | {count:,} |' for phase,count in resource_map[mid]['active_stage_parameters'].items()]
        if mid=='cirm_fnd':text+=['- s(t)：smoke=1；pilot前10步=0，接下来20步线性到1；formal前1 epoch=0，随后2 epoch线性到1。λ_r=λ_cf，λ_p=λ_cf·β，当前β=1。','- α~Uniform[0,alpha_max]，同标签不同源域donor仅取当前训练batch；无donor不计算对应一致性anchor。']
        if mid=='eann_text':text+=['- 实际领域损失权重固定0.1；不会读取loss.domain_adv，当前修改需要改common/losses.py。']
        if mid=='vrex':text+=['- 风险方差系数固定1并乘s(t)；默认ERM骨干。']
        if mid=='groupdro':text+=['- q每步以η=.01更新，无预热；必须保存log_q才能恢复算法状态。']
        if mid=='m3fend':text+=['- emotion190=content38+comments76+gap76；style32，按sample_id读取真实sidecar。每个训练域至少10条供KMeans；batch中必须能训练BN。新进程恢复时memory与LNN weight都由state_dict严格加载。']
        text+=['','## 其他配置与消融','', '| 配置 | 相对 smoke.yaml 的差异 |','|---|---|']
        for path in sorted((base/'configs').rglob('*.yaml')):
            config_hashes[str(path.relative_to(ROOT))]=sha(path)
            if path.name in ['smoke.yaml','pilot.yaml','formal.yaml'] and path.parent==base/'configs':continue
            other=flattened(yaml.safe_load(path.read_text()));delta={k:v for k,v in other.items() if flat['smoke'].get(k,'__missing__')!=v}
            text.append(f'| {path.relative_to(base)} | {json.dumps(delta,ensure_ascii=False)} |')
        if text[-1]=='|---|---|':text.append('| 无额外配置 | — |')
        text+=['','自动超参数搜索当前未启用；configs/search_space.yaml仅声明每方法最多8候选与源验证规则，没有执行搜索。','', '## 运行入口与资源','', '训练、验证、纯文本推理、阶段恢复见本目录 README.md；显存、RAM、cache、checkpoint与时间估计见 [RESOURCE_BUDGET.md](RESOURCE_BUDGET.md)。完整公共调用链见 [RESEARCH_CODE_GUIDE.md](../../docs/RESEARCH_CODE_GUIDE.md)。']
        (docs/'EXPERIMENT_PARAMETERS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')

        f=[f'# {directory} 公式与代码对应','', '记号：H[B,L,h]为真实encoder最终层Token表示；a[B,L]为有效Token掩码；logit[B]未经过Sigmoid。标签0=real、1=fake。','', 'CIRM编号对应用户Method草稿；DEAR/MERMAID注明原文编号。其他前缀编号是本文档对当前适配实现的局部编号，不冒充论文原始式号。','', '| 公式编号 | 当前实现的数学操作 | 代码／形状／边界 |','|---|---|---|']
        f += ['| '+' | '.join(cell.replace('|',r'\|') for cell in row)+' |' for row in FORMULAS[mid]]
        f+=['','训练目标读取标签/源域；纯正文模型的推理前向不读取它们。MDFEND/M3FEND是已知域/额外输入参考，必须使用reference入口。','',f'固定结构与全部实验参数见 [EXPERIMENT_PARAMETERS.md](EXPERIMENT_PARAMETERS.md)。模型只定义下游head，encoder封装与缓存属于共享层。']
        if mid=='cirm_fnd':f+=['','必要实现差异：同标签donor从草稿可选改为计划必选；一致性按有效配对而非全B平均；反事实构造后重置padding；域内采样采用自然标签分布。原PDF保持不变，原始对齐记录见 METHOD_ALIGNMENT.md。']
        (docs/'FORMULAS.md').write_text('\n'.join(f)+'\n',encoding='utf-8')

        r=resource_map[mid]
        resource=[f'# {directory} 资源与耗时预算','',f'基准：RTX 5060 Ti 16GB / torch 2.7.1+cu128，frozen encoder，FP32计算＋FP16 Token H缓存。{r["basis"]}。这些数值不适用于finetune或AMP。','', '| 项目 | 数值／口径 |','|---|---|',f'| 数据/协议 | {r["dataset"]} / {r["protocol"]} |',f'| 全量源train/val | {r["train_n"]} / {r["val_n"]} |',f'| 下游参数量 | {r["head_parameters"]:,}；不含共享冻结encoder |',f'| 编码提取GPU峰值reserved | {r["encoder_peak_reserved_gib"]:.3f} GiB；B16，独立阶段 |',f'| 下游完整训练步骤峰值reserved | {r["head_peak_reserved_gib"]:.3f} GiB；正式B32，MERMAID单域阶段B16 |',f'| 已测进程RAM | {r["process_ram_gib"]:.2f} GiB；不含整个Windows/其他程序 |',f'| 此源折Token缓存理论量 | {r["source_cache_gib"]:.2f} GiB，含int64 mask近似，不含文件头 |',f'| 已验收run全部.pt实际量 | {r["checkpoint_mib"]:.2f} MiB；best/last及必要阶段资产 |',f'| 已验收smoke训练循环 | {r["smoke_loop_seconds"]:.2f}秒，当前进程新增{r["smoke_new_steps"]}步；不含初次下载/缓存/独立reload |', '', '## 一折一seed、最多20 epoch的推算','',f'- 优化更新：{r["train_seconds"]:.1f}秒。多阶段为所有训练阶段之和。',f'- 20次源验证：{r["validation_seconds"]:.1f}秒。',f'- 单阶段40次best/last写入估计：{r["checkpoint_seconds"]:.2f}秒；0表示reference未单独测量，不能理解为没有I/O。',f'- 多阶段额外开销代理：{r["multistage_overhead_proxy_seconds"]:.2f}秒；由完整smoke减去校准优化时间估计，包含merge/资产写入等，非精确独立计时。',f'- 热缓存组件合计：约 **{r["warm_point_minutes"]:.1f}分钟**；全新源缓存需另外约{r["cold_source_encoder_seconds"]:.1f}秒纯编码。',f'- 冷缓存组件合计：约 **{r["cold_point_minutes"]:.1f}分钟**，未包含下载、Python/CUDA启动、哈希检查、npz写盘、独立reload和最终target评估。',f'- 排期占位可先留 **{r["cold_point_minutes"]:.1f}–{2*r["cold_point_minutes"]:.1f}分钟/折/seed** 再加启动等固定开销；这是人为1–2倍缓冲，不是置信区间或性能承诺。', '', '## 使用限制与磁盘安排','', '- GPU值是PyTorch allocator reserved，不是显卡总占用；不能据此声称1GB显卡足够。编码和下游分阶段执行，实际设备还要容纳CUDA上下文、桌面与其他程序。本机预算：reserved<12GiB、设备空闲≥2GiB。', '- 单GPU串行；进程RAM软预算12GiB、主机可用余量6GiB；实际系统为32GB。cache按样本共享，不为模型/fold/seed重复存同一H。', '- 项目软预算60GiB、磁盘空闲底线25GiB、Token cache 12GiB、active checkpoint 25GiB。正式队列会检查预计保留量，不能把每折encoder重复打包。', '- 三步校准包含首次算子开销，短测方差可能很大；这里是工程预算估计。early stopping可能缩短实际运行，不应把未跑的20epoch标为已完成。',f'- 具体证据：reports/FORMAL_COMPONENT_PROBES.json、reports/refactor/REFERENCE_RESOURCE_PROBES.json、reports/ENCODER_RESOURCE_PROBE.json；原已验收run：`{r["source_run"]}`。']
        if mid in ['dear','mermaid']:resource+=['- 多阶段开销代理可能与单列验证/I/O有重叠，作为保守余量使用，不声称各项已经完全解耦计时。']
        if mid in ['dear','mermaid']:
            groups={}
            for stage in r['stage_details']:
                label=stage['stage'];group='base_*' if label.startswith('base_') else ('adapt_*' if label.startswith('adapt_') else label)
                groups.setdefault(group,[]).append(stage)
            resource+=['','## 各阶段实测与正式步数','', '| 阶段组 | 阶段数 | batch | 秒/step范围 | 峰值reserved GiB | 20epoch总更新步数 |','|---|---:|---|---:|---:|---:|']
            for name,items in groups.items():resource.append(f'| {name} | {len(items)} | {sorted({s["batch_size"] for s in items})} | {min(s["seconds_per_step"] for s in items):.4f}–{max(s["seconds_per_step"] for s in items):.4f} | {max(s["peak_reserved_gib"] for s in items):.3f} | {sum(s["maximum_epoch20_steps"] for s in items)} |')
            resource+=['','merge无AdamW步骤，属于额外合并/I/O；阶段数和时间仅对应当前中文8源域配置。']
        if mid=='m3fend':resource+=['- 全量KMeans初始化与全部辅助sidecar读取未单独实测，需在上述时间外预留；本次B32校准使用192条真实源样本初始化，不代表全量初始化用时。']
        (docs/'RESOURCE_BUDGET.md').write_text('\n'.join(resource)+'\n',encoding='utf-8')
        # Preserve all prior README content and exact run evidence below the new navigation.
        readme=base/'README.md';old=readme.read_text(encoding='utf-8');marker='<!-- RESEARCH_GUIDE_END -->'
        if marker in old:old=old.split(marker,1)[1].lstrip()
        heading=[f'# {directory} 科研代码入口','',f'实现：`{smoke["implementation_variant"]}`；协议：`{smoke["protocol"]}`。', '', '- [逐公式说明](docs/FORMULAS.md)', '- [全部实验参数与生效范围](docs/EXPERIMENT_PARAMETERS.md)', '- [资源与时间预算](docs/RESOURCE_BUDGET.md)', '', '`model.py` 是下游网络；`loss.py` 是目标函数入口；DEAR/MERMAID另有 `trainer.py` 保存完整阶段逻辑。共享encoder、数据、checkpoint和评估在根目录common。', '', '从项目根目录运行（VS Code请打开 experiments 根目录，并选择 .venv/Scripts/python.exe）：', '', '```powershell',f'.venv/Scripts/python.exe {directory}/train.py --help',f'.venv/Scripts/python.exe {directory}/train.py --config {directory}/configs/smoke.yaml --device auto',f'.venv/Scripts/python.exe {directory}/train.py --config {directory}/configs/pilot.yaml --device auto',f'.venv/Scripts/python.exe {directory}/evaluate.py --run-dir "<实际run目录>" --reload-check --allow-code-change','```', '', '新run会打印RUN_DIR。evaluate命令默认仅source_val；旧checkpoint因重构代码hash变化需显式兼容性检查。', '', '同版本续训：', '', '```powershell',f'.venv/Scripts/python.exe {directory}/train.py --config "<run目录>/resolved_config.yaml" --resume "<run目录>/last.pt" --device auto','```', '', '续训要求代码/配置/数据/encoder身份一致；旧版本checkpoint不能直接跨源码hash续训。原始源码Git基线与代码快照保留，兼容性评估通过不等于放宽续训校验。']
        if mid not in ['mdfend','m3fend']:
            heading+=['','正文推理（不需要domain/label）：','','```powershell',f'.venv/Scripts/python.exe scripts/predict.py --run-dir "<实际run目录>" --text "要判断的新闻正文" --allow-code-change','```']
        else:heading+=['','本模型不接受纯正文predict入口：需要已知domain'+('及真实222维辅助特征' if mid=='m3fend' else '')+'。上面的reference evaluate会按sample_id读取必需输入，禁止以零向量伪造。']
        if mid in ['dear','mermaid']:heading+=['','阶段边界验证可传 --stop-after-phases 1；继续使用last.pt。中途best.pt可能未完成阶段，会拒绝用作续训边界。pilot YAML仍由stage_steps=3控制每阶段步数，不是steps=100。']
        heading+=['','完整调用链、公共命令与旧源码恢复规则见 [研究代码指南](../docs/RESEARCH_CODE_GUIDE.md)。', '',marker,'',old]
        readme.write_text('\n'.join(heading),encoding='utf-8')
        links.append(f'| {directory} | [{smoke["implementation_variant"]}](../{directory}/README.md) | [公式](../{directory}/docs/FORMULAS.md) | [参数](../{directory}/docs/EXPERIMENT_PARAMETERS.md) | [资源](../{directory}/docs/RESOURCE_BUDGET.md) |')
    (index/'EXPERIMENT_PARAMETERS.md').write_text('# 十二模型实验文档索引\n\n每个参数表同时列出smoke/pilot/formal原始值及当前生效范围。硬编码参数、仅身份记录字段和未实现轨道均明确标出。\n\n| 模型 | 实现/入口 | 逐公式 | 参数 | 资源/耗时 |\n|---|---|---|---|---|\n'+'\n'.join(links)+'\n',encoding='utf-8')
    write_json(ROOT/'reports/refactor/DOCUMENT_CONFIG_HASHES.json',config_hashes)
    cache_views=[{'view':view,'records':n,'max_length':length,'estimated_gib':n*length*1544/2**30} for view,n,length in [('Weibo21 DG',8713,128),('Weibo21 reference',9128,170),('En-3 DG',26341,128),('En-3 reference',30347,170)]]
    write_json(ROOT/'reports/MODEL_RESOURCE_ESTIMATES.json',{'assumptions':'frozen FP32, local RTX5060Ti; max20epochs; source-only timing; no full campaign executed','models':resources,'all_view_cache_planning':cache_views,'all_view_cache_estimated_gib':sum(r['estimated_gib'] for r in cache_views)})
    table=['# 各模型资源需求与时间估计','', '基于本机真实源数据测量。下表为各自默认数据/协议的一折一seed，最多20epoch；DEAR/MERMAID包含全部训练阶段。MDFEND/M3FEND是reference，不能与DG指标混排。英文十模型DG没有完整计时基准，不借用M3FEND参考用时替代。','', '| 模型 | 下游参数 | encoder/head峰值reserved GiB | 进程RAM GiB | 热缓存组件分钟 | 冷缓存组件分钟 | 已验收.pt MiB |','|---|---:|---:|---:|---:|---:|---:|']
    for r in resources:table.append(f'| [{r["directory"]}](../{r["directory"]}/docs/RESOURCE_BUDGET.md) | {r["head_parameters"]:,} | {r["encoder_peak_reserved_gib"]:.3f} / {r["head_peak_reserved_gib"]:.3f} | {r["process_ram_gib"]:.2f} | {r["warm_point_minutes"]:.1f} | {r["cold_point_minutes"]:.1f} | {r["checkpoint_mib"]:.2f} |')
    dg=[r for r in resources if r['protocol']!='upstream_seen_domain']
    table+=['', '估算公式：T_train=Σ_stage ceil(N_stage/B_stage)×20×实测秒/step；T_val=20×实测验证秒；共享冷编码≈ceil((N_train+N_val)/16)×实测秒/batch。checkpoint按实测写入与阶段额外开销代理另计。reference验证按子集吞吐线性外推，M3全量KMeans未计。','', f'中文十模型当前单折单seed热缓存组件合计约 {sum(r["warm_point_minutes"] for r in dg):.1f} 分钟。直接乘9折×3seed得到粗排期量级约 {sum(r["warm_point_minutes"] for r in dg)*27/60:.1f} 小时；这是以politics折代替所有折的粗推，未计其他折样本量差异、目标评估、进程启动、独立恢复、下载/写盘，也没有提前停止收益。不能当成实测campaign时长。', '', '建议初始排期在组件估计上保留1–2倍人工缓冲，再加固定启动/I/O开销；不是统计置信区间。编码cache跨模型/种子/折复用一次，不能重复累加。PyTorch reserved不是整张显卡用量，也不是最低硬件需求。', '', '存储：原正式队列约Weibo21 15.74GiB、En-3 3.58GiB、CIRM消融36.73GiB checkpoint保留量；消融超25GiB active预算，按3×99-run分片执行并明确归档。项目软预算60GiB，磁盘保留25GiB，cache≤12GiB。具体生成时状态以reports/queues/*/queue.json为准。', '', '本轮没有启动正式长训练。需要改变encoder/L/batch/精度/结构时，旧资源估计失效，先用真实源训练数据重新校准。']
    table+=['','## 跨数据视图的缓存容量','', '共享缓存必须encoder、文本、长度、dtype等完全一致。128-token DG与170-token reference不能合并为同一份H。按已准备数据条数估算未来全视图缓存（含最终评估阶段才允许读取的target表示；本轮没有生成这些target缓存）：','', '| 数据视图 | 记录数 | 长度 | 理论H+mask GiB |','|---|---:|---:|---:|']
    table += [f'| {r["view"]} | {r["records"]} | {r["max_length"]} | {r["estimated_gib"]:.2f} |' for r in cache_views]
    table += [f'','全视图合计约 **'+f'{sum(r["estimated_gib"] for r in cache_views):.2f}'+' GiB**（未扣同视图重复文本，也未计文件头），超过12GiB cache预算。完整中英文DG与reference长期同时保留需要分批归档可重建缓存或另行调整预算；本轮不自动删除任何缓存。','', '三个正式队列的checkpoint估计合计约56.05GiB，还未加现有环境/数据/缓存，不能全部常驻在60GiB项目软预算内。各模型单独可运行，不代表全部campaign产物可以同时保留。']
    (ROOT/'reports/MODEL_RESOURCE_ESTIMATES.md').write_text('\n'.join(table)+'\n',encoding='utf-8')
    print('Wrote 12×3 model documents, README navigation, parameter index and resource estimates')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    if args.check:
        hashes=read_json(ROOT/'reports/refactor/DOCUMENT_CONFIG_HASHES.json')
        assert all(sha(ROOT/path)==digest for path,digest in hashes.items()),'Configuration changed; regenerate documentation'
        for directory in DIRECTORIES.values():
            for name in ['FORMULAS','EXPERIMENT_PARAMETERS','RESOURCE_BUDGET']:assert (ROOT/directory/'docs'/(name+'.md')).stat().st_size>500
        print('Documentation covers all models and matches',len(hashes),'configuration files')
    else:write_docs()


if __name__=='__main__':main()
