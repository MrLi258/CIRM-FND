# Measured runtime

- BiGRU\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174201708113: 0.84 s, 20 new optimizer steps.
- CIRM-FND\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\pilot\2021\20261108T174723491436: 20.56 s, 100 new optimizer steps.
- CIRM-FND\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174306485302: 1.77 s, 20 new optimizer steps.
- CIRM-FND\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174428269763_disentangled_moe: 1.04 s, 20 new optimizer steps.
- CIRM-FND\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174441801561_prediction_consistency: 1.37 s, 20 new optimizer steps.
- CIRM-FND\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174455713229_routing_consistency: 1.36 s, 20 new optimizer steps.
- CIRM-FND\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174509476728_full: 1.38 s, 20 new optimizer steps.
- DEAR\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174406315589: 0.50 s, 6 new optimizer steps.
- DEAR\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175501014498: 0.50 s, 6 new optimizer steps.
- DEAR\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175518421868: 0.36 s, 3 new optimizer steps.
- DEAR\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175617015234: 0.48 s, 6 new optimizer steps.
- DEAR\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175634315022: 0.35 s, 3 new optimizer steps.
- EANN-Text\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174228116632: 0.72 s, 20 new optimizer steps.
- ERM\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\pilot\2021\20261108T174611939720: 27.93 s, 100 new optimizer steps.
- ERM\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174135293701: 1.76 s, 20 new optimizer steps.
- GroupDRO\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174253984251: 0.56 s, 20 new optimizer steps.
- M3FEND\outputs\en3\upstream_seen_domain\seen\upstream_compat_v1\smoke\2021\20261108T174349051288: 1.83 s, 20 new optimizer steps.
- MDFEND\outputs\weibo21\upstream_seen_domain\seen\upstream_compat_v1\smoke\2021\20261108T174326826666: 2.02 s, 20 new optimizer steps.
- MERMAID\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175645720630: 7.30 s, 198 new optimizer steps.
- MERMAID\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T175709836311: 7.08 s, 195 new optimizer steps.
- PlainMoE\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\pilot\2021\20261108T174652911119: 16.99 s, 100 new optimizer steps.
- PlainMoE\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174214671439: 1.18 s, 20 new optimizer steps.
- TextCNN\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174148991448: 0.66 s, 20 new optimizer steps.
- VREx\outputs\weibo21\weibo21_lodo_v1\politics\matched_frozen_v1\smoke\2021\20261108T174241170743: 0.58 s, 20 new optimizer steps.

## 当前 politics 外层折的组件估计

仅源数据，三步完整资源探测；不是正式训练结果。最多 20 epoch、未计 early stopping。编码共享一次，不能为每个模型重复相加。多阶段额外开销的实测残差另见 JSON；不能据此承诺全部 campaign 用时。

| 模型 | 优化秒数估计 | 20 次源验证秒数 | 40 次 checkpoint 秒数 | 冷源编码秒数（共享） |
|---|---:|---:|---:|---:|
| erm | 249.41 | 11.42 | 0.05 | 59.12 |
| textcnn | 215.88 | 13.67 | 0.28 | 59.12 |
| bigru | 122.14 | 22.19 | 0.40 | 59.12 |
| plain_moe | 165.54 | 22.91 | 1.31 | 59.12 |
| eann_text | 94.06 | 14.38 | 0.37 | 59.12 |
| vrex | 124.07 | 11.73 | 0.05 | 59.12 |
| groupdro | 83.09 | 12.22 | 0.04 | 59.12 |
| cirm_fnd | 527.79 | 26.25 | 1.39 | 59.12 |
| dear | 147.79 | 12.92 | 0.08 | 59.12 |
| mermaid | 738.92 | 15.57 | 2.17 | 59.12 |

Full campaigns are not started. Frozen weights shared once, token features addressed by exact text/encoder contract across folds. Refer to queue disk estimates before execution.
