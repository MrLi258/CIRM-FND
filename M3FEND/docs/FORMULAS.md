# M3FEND 公式与代码对应

记号：H[B,L,h]为真实encoder最终层Token表示；a[B,L]为有效Token掩码；logit[B]未经过Sigmoid。标签0=real、1=fake。

CIRM编号对应用户Method草稿；DEAR/MERMAID注明原文编号。其他前缀编号是本文档对当前适配实现的局部编号，不冒充论文原始式号。

| 公式编号 | 当前实现的数学操作 | 代码／形状／边界 |
|---|---|---|
| M3-1 | f=normalize([attention_pool(H),emotion190,style32]) | model.py: memory_features；h=768时f[B,990]；辅助输入不允许零填补。 |
| M3-2 | A_{d,m}=softmax_m(32·topic_fc(f)ᵀM_{d,m})；S_d=Σ_m A_{d,m}M_{d,m} | 每域10个prototype；M[Ds,10,990]是buffer。 |
| M3-3 | b_d=softmax_d(32·S_dᵀdomain_fc(f))；v=Σ_d b_d embedding_d | general domain embedding 与当前已知域embedding拼接后产生50维gate。 |
| M3-4 | E=stack(7 semantic,7 emotion,2 style experts) | 语义CNN；情感190→256→320；风格32→256→320；E[B,16,320]。 |
| M3-5 | Z=expm1(W·log1p(abs(E)+1e−7))；z=Σ_j gate_j Z_j | W[1,50,16]为Parameter，50个LNN组合；z[B,320]。 |
| M3-6 | logit=classifier(z)；L=BCEWithLogits(logit,y) | 本目录loss.py；memory不是由optimizer直接学习。 |
| M3-7 | M_d←M_d⊙(1−.05 mean_i A_i)+.05 Σ_i A_i f_i/N_d | update_memory：optimizer之后，以该batch更新前的attention特征写入；只更新出现的域。 |
| M3-8 | M_d←KMeans_10(source_train_features_d) | initialize_memory；seed2021、n_init10，仅源训练；best memory对应best选模时刻。 |

训练目标读取标签/源域；纯正文模型的推理前向不读取它们。MDFEND/M3FEND是已知域/额外输入参考，必须使用reference入口。

固定结构与全部实验参数见 [EXPERIMENT_PARAMETERS.md](EXPERIMENT_PARAMETERS.md)。模型只定义下游head，encoder封装与缓存属于共享层。
