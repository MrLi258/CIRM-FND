# FineFake 六折留一域终评 · Issue #22 · revision 1

2026-12-25 · M5 · Exploratory archive · Draft PR #23 · no promotion

用户唤起后仅归档留一域评测。72 项新训练与 #19 的 24 项只读复用合计 96 个不同模型。主表为十种方法和两个零偏移诊断，三种子表的 54 项与主表共享 18 项。目标域此前已观察，跨种子结果仅描述同一划分下的训练波动。

## 1 · Main table / 英文主表

finefake_lodo_v1 · B32 · train/split 2021 · 15,283 unique targets. Primary outcome is the unweighted mean of six binary Macro-F1 scores. Rates in %, BCE in nats, gaps in percentage points (pp). Pooled scores merge decisions first. Weighted F1 averages fold F1 by n. Other rates and losses give each fold one vote. Real = 0, fake = 1.

### Seed 2021 · 10 methods + 2 fixed-logit diagnostics

| Model | Domain F1 | Acc | Pooled F1 | Pooled Acc | Weighted fold F1 | AUROC | Raw BCE | Cal BCE | Raw ECE | Cal ECE | Real FPR | Fake recall | Trainable | Active/token | Source F1 | Post-hoc oracle gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FT_ERM | 75.659 | 76.039 | 76.162 | 76.287 | 75.854 | 83.403 | 0.83959 | 0.50624 | 13.006 | 6.073 | 25.340 | 76.658 | 129,143,051 | 129,143,051 | 78.605 | 0.650 |
| EANN_Text | 76.174 | 76.397 | 75.648 | 75.757 | 75.467 | 82.328 | 1.61294 | 0.51939 | 20.623 | 6.412 | 25.952 | 78.754 | 125,336,390 | 125,336,390 | 78.439 | 0.522 |
| MDFEND | 75.990 | 76.097 | 75.820 | 75.888 | 75.744 | 83.662 | 1.07294 | 0.50352 | 17.645 | 6.639 | 25.507 | 78.295 | 129,938,759 | 129,938,759 | 78.374 | 0.641 |
| PlainMoE | 74.320 | 74.710 | 74.773 | 74.946 | 74.547 | 82.013 | 1.25788 | 0.53098 | 20.267 | 8.058 | 27.399 | 77.195 | 129,316,998 | 129,316,998 | 78.662 | 1.557 |
| VREx | 74.521 | 74.819 | 74.824 | 74.841 | 74.567 | 81.099 | 0.95960 | 0.53095 | 16.194 | 6.741 | 21.910 | 71.334 | 124,055,809 | 124,055,809 | 78.425 | 1.418 |
| GroupDRO | 76.035 | 76.286 | 75.327 | 75.469 | 75.165 | 82.070 | 0.94532 | 0.52197 | 16.542 | 8.154 | 28.427 | 81.105 | 124,055,809 | 124,055,809 | 77.950 | 0.479 |
| A0 | 76.599 | 76.733 | 75.941 | 75.986 | 75.848 | 84.401 | 0.52747 | 0.48691 | 8.356 | 5.702 | 23.434 | 77.238 | 7,840,523 | 7,840,523 | 78.283 | 0.641 |
| V3_debiased | 75.461 | 75.581 | 75.305 | 75.345 | 75.222 | 83.578 | 0.57633 | 0.50964 | 12.197 | 8.106 | 23.659 | 75.385 | 7,840,523 | 7,840,523 | 78.237 | 1.507 |
| V3_debiased_zero | 75.461 | 75.581 | 75.305 | 75.345 | 75.222 | 83.578 | 0.57633 | 0.50964 | 12.197 | 8.106 | 23.659 | 75.385 | 7,840,523 | 7,840,523 | 78.237 | 1.507 |
| G1 | 76.499 | 76.725 | 76.328 | 76.392 | 76.125 | 84.910 | 0.50679 | 0.48398 | 8.607 | 6.846 | 23.787 | 77.244 | 9,929,499 | 7,963,419 | 78.425 | 0.924 |
| V3_full | 75.517 | 75.634 | 74.771 | 74.789 | 74.642 | 83.772 | 0.54128 | 0.50431 | 9.803 | 7.754 | 24.298 | 76.300 | 10,373,784 | 10,373,784 | 77.675 | 1.516 |
| V3_full_zero | 75.405 | 75.549 | 74.750 | 74.769 | 74.611 | 83.772 | 0.54128 | 0.50144 | 9.803 | 7.368 | 24.347 | 76.005 | 10,373,784 | 10,373,784 | 77.675 | 1.629 |

Calibration uses source validation only, z/T_src − τ_src ≥ 0. ECE uses ten equal-width bins. Source F1 is unshifted validation domain Macro-F1. Zero rows remove only τ. Post-hoc oracle gap is the fold mean of best possible F1 over distinct score cuts minus locked F1. Ties stay together. No target threshold is stored or applied.

Active/token is a trainable-parameter proxy including shared weights and routers. For the five dense external models we use total trainable parameters, including training-only heads, as an upper bound. This does not measure FLOPs. G1 counts the active Top-2 FFN experts.

### macro_f1 (%) · held-out domains

| Domain | n | FT_ERM | EANN_Text | MDFEND | PlainMoE | VREx | GroupDRO | A0 | V3_debiased | V3_debiased_zero | G1 | V3_full | V3_full_zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| business | 956 | 74.650 | 78.339 | 75.399 | 69.466 | 76.284 | 79.514 | 77.271 | 75.602 | 75.602 | 75.701 | 77.615 | 78.233 |
| conflict | 1628 | 70.562 | 68.232 | 69.346 | 68.969 | 67.831 | 69.743 | 70.508 | 68.565 | 68.565 | 70.908 | 69.769 | 69.591 |
| entertainment | 3205 | 81.552 | 80.366 | 81.544 | 78.984 | 80.173 | 79.898 | 81.787 | 81.412 | 81.412 | 81.105 | 81.040 | 81.040 |
| health | 686 | 77.242 | 81.885 | 81.047 | 80.730 | 76.244 | 80.167 | 82.454 | 80.295 | 80.295 | 81.450 | 80.137 | 79.020 |
| politics | 5230 | 73.949 | 74.643 | 75.047 | 74.675 | 74.135 | 74.179 | 74.946 | 75.143 | 75.143 | 74.875 | 73.294 | 73.294 |
| society | 3578 | 75.997 | 73.580 | 73.556 | 73.095 | 72.460 | 72.712 | 72.627 | 71.749 | 71.749 | 74.955 | 71.250 | 71.250 |

### accuracy (%) · held-out domains

| Domain | n | FT_ERM | EANN_Text | MDFEND | PlainMoE | VREx | GroupDRO | A0 | V3_debiased | V3_debiased_zero | G1 | V3_full | V3_full_zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| business | 956 | 74.686 | 78.347 | 75.418 | 70.084 | 76.360 | 79.603 | 77.301 | 75.628 | 75.628 | 75.732 | 77.615 | 78.243 |
| conflict | 1628 | 70.577 | 68.243 | 69.349 | 69.103 | 67.998 | 69.902 | 70.516 | 68.612 | 68.612 | 70.946 | 69.902 | 69.779 |
| entertainment | 3205 | 81.872 | 80.905 | 81.654 | 79.875 | 80.406 | 80.343 | 82.028 | 81.560 | 81.560 | 81.466 | 81.154 | 81.154 |
| health | 686 | 77.697 | 81.924 | 81.050 | 80.758 | 76.822 | 80.175 | 82.653 | 80.466 | 80.466 | 81.633 | 80.175 | 79.155 |
| politics | 5230 | 73.958 | 74.646 | 75.048 | 74.685 | 74.187 | 74.187 | 74.952 | 75.143 | 75.143 | 74.914 | 73.384 | 73.384 |
| society | 3578 | 77.446 | 74.315 | 74.064 | 73.756 | 73.141 | 73.505 | 72.946 | 72.079 | 72.079 | 75.657 | 71.576 | 71.576 |

### auroc (%) · held-out domains

| Domain | n | FT_ERM | EANN_Text | MDFEND | PlainMoE | VREx | GroupDRO | A0 | V3_debiased | V3_debiased_zero | G1 | V3_full | V3_full_zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| business | 956 | 82.572 | 83.333 | 84.176 | 78.335 | 77.463 | 84.037 | 85.525 | 85.802 | 85.802 | 86.108 | 86.021 | 86.021 |
| conflict | 1628 | 76.167 | 73.131 | 76.415 | 74.700 | 73.329 | 75.563 | 77.046 | 76.532 | 76.532 | 77.417 | 75.486 | 75.486 |
| entertainment | 3205 | 90.010 | 87.172 | 88.207 | 88.123 | 88.563 | 86.917 | 90.334 | 87.601 | 87.601 | 90.551 | 89.016 | 89.016 |
| health | 686 | 85.738 | 87.973 | 87.279 | 87.796 | 84.655 | 87.184 | 87.744 | 86.460 | 86.460 | 87.667 | 87.365 | 87.365 |
| politics | 5230 | 80.994 | 81.968 | 82.327 | 81.950 | 81.502 | 82.017 | 83.401 | 83.256 | 83.256 | 82.779 | 81.942 | 81.942 |
| society | 3578 | 84.937 | 80.392 | 83.565 | 81.176 | 81.079 | 76.700 | 82.357 | 81.816 | 81.816 | 84.938 | 82.803 | 82.803 |

### V3_debiased · LOSO-Cal 安全门

Pass only if held-source mean F1 exceeds source zero-shift F1 by more than 0.050 pp. The sealed 121-point grid uses a 0.01τ² penalty. Passing permits a final fit on all sources. The held-out target delta is reported only after locking.

### Source gate and locked outcomes

| Fold | T | Source zero % | LOSO % | Δ pp | Gate | τ | Target zero % | Locked % | Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| business | 1.04598 | 77.540 | 77.331 | -0.209 | False | 0.00 | 75.602 | 75.602 | +0.000 |
| conflict | 1.78940 | 79.061 | 78.991 | -0.070 | False | 0.00 | 68.565 | 68.565 | +0.000 |
| entertainment | 2.68532 | 76.677 | 75.903 | -0.774 | False | 0.00 | 81.412 | 81.412 | +0.000 |
| health | 1.38497 | 77.763 | 77.586 | -0.176 | False | 0.00 | 80.295 | 80.295 | +0.000 |
| politics | 1.68471 | 79.031 | 78.487 | -0.544 | False | 0.00 | 75.143 | 75.143 | +0.000 |
| society | 1.45750 | 79.352 | 79.173 | -0.178 | False | 0.00 | 71.749 | 71.749 | +0.000 |

## 2 · 三种子复核 / Fixed-split stability

Seeds 2021, 2022, 2023 · split_seed 2021 · 3 × 6 × 3 = 54 runs. Each single-model estimate is computed within seed first. SD uses ddof=1 across the three seeds. The 18 seed-2021 controls come from #19.

### Single models · mean ± sample SD

| Model | Domain F1 | Acc | Pooled F1 | Pooled Acc | Weighted fold F1 | AUROC | Raw BCE | Cal BCE | Raw ECE | Cal ECE | Real FPR | Fake recall | Trainable | Active/token | Source F1 | Post-hoc oracle gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FT_ERM | 75.476 ± 0.317 | 75.681 ± 0.419 | 75.513 ± 0.567 | 75.572 ± 0.624 | 75.350 ± 0.441 | 83.375 ± 0.035 | 0.81683 ± 0.06661 | 0.51064 ± 0.00498 | 13.753 ± 0.859 | 7.260 ± 1.163 | 24.072 ± 1.127 | 75.789 ± 1.116 | 129,143,051 ± 0 | 129,143,051 ± 0 | 78.159 ± 0.386 | 0.969 ± 0.364 |
| A0 | 76.328 ± 0.312 | 76.498 ± 0.299 | 76.032 ± 0.199 | 76.078 ± 0.206 | 75.905 ± 0.176 | 84.443 ± 0.389 | 0.56286 ± 0.07015 | 0.48804 ± 0.00854 | 9.894 ± 2.724 | 5.689 ± 0.108 | 23.030 ± 0.350 | 76.179 ± 1.000 | 7,840,523 ± 0 | 7,840,523 ± 0 | 78.499 ± 0.190 | 0.847 ± 0.277 |
| G1 | 76.862 ± 0.486 | 77.141 ± 0.575 | 76.731 ± 0.504 | 76.859 ± 0.601 | 76.523 ± 0.472 | 84.802 ± 0.402 | 0.52892 ± 0.02481 | 0.48550 ± 0.00661 | 9.179 ± 1.030 | 6.511 ± 0.319 | 24.856 ± 1.062 | 78.841 ± 1.721 | 9,929,499 ± 0 | 7,963,419 ± 0 | 78.581 ± 0.136 | 0.717 ± 0.181 |

### Single models · individual seeds

| Model | Domain F1 | Acc | Pooled F1 | Pooled Acc | Weighted fold F1 | AUROC | Raw BCE | Cal BCE | Raw ECE | Cal ECE | Real FPR | Fake recall | Trainable | Active/token | Source F1 | Post-hoc oracle gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FT_ERM 2021 | 75.659 | 76.039 | 76.162 | 76.287 | 75.854 | 83.403 | 0.83959 | 0.50624 | 13.006 | 6.073 | 25.340 | 76.658 | 129,143,051 | 129,143,051 | 78.605 | 0.650 |
| FT_ERM 2022 | 75.660 | 75.782 | 75.261 | 75.286 | 75.157 | 83.387 | 0.86909 | 0.51605 | 14.691 | 8.397 | 23.688 | 76.179 | 129,143,051 | 129,143,051 | 77.931 | 0.891 |
| FT_ERM 2023 | 75.111 | 75.220 | 75.117 | 75.142 | 75.038 | 83.337 | 0.74182 | 0.50962 | 13.561 | 7.309 | 23.187 | 74.531 | 129,143,051 | 129,143,051 | 77.941 | 1.366 |
| A0 2021 | 76.599 | 76.733 | 75.941 | 75.986 | 75.848 | 84.401 | 0.52747 | 0.48691 | 8.356 | 5.702 | 23.434 | 77.238 | 7,840,523 | 7,840,523 | 78.283 | 0.641 |
| A0 2022 | 75.987 | 76.161 | 75.894 | 75.934 | 75.765 | 84.076 | 0.64365 | 0.49708 | 13.039 | 5.789 | 22.829 | 75.252 | 7,840,523 | 7,840,523 | 78.571 | 0.737 |
| A0 2023 | 76.400 | 76.599 | 76.260 | 76.314 | 76.102 | 84.851 | 0.51746 | 0.48011 | 8.286 | 5.575 | 22.828 | 76.045 | 7,840,523 | 7,840,523 | 78.642 | 1.162 |
| G1 2021 | 76.499 | 76.725 | 76.328 | 76.392 | 76.125 | 84.910 | 0.50679 | 0.48398 | 8.607 | 6.846 | 23.787 | 77.244 | 9,929,499 | 7,963,419 | 78.425 | 0.924 |
| G1 2022 | 77.414 | 77.797 | 77.296 | 77.537 | 77.044 | 85.139 | 0.52422 | 0.47977 | 8.561 | 6.210 | 25.911 | 80.664 | 9,929,499 | 7,963,419 | 78.640 | 0.583 |
| G1 2023 | 76.673 | 76.901 | 76.570 | 76.647 | 76.402 | 84.356 | 0.55575 | 0.49274 | 10.368 | 6.476 | 24.869 | 78.616 | 9,929,499 | 7,963,419 | 78.677 | 0.646 |

### Per-fold mean ± sample SD (%)

| Fold | FT_ERM macro_f1 | FT_ERM accuracy | FT_ERM auroc | A0 macro_f1 | A0 accuracy | A0 auroc | G1 macro_f1 | G1 accuracy | G1 auroc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| business | 74.586 ± 1.236 | 74.651 ± 1.203 | 83.838 ± 1.134 | 77.144 ± 0.855 | 77.162 ± 0.845 | 86.160 ± 0.765 | 77.108 ± 1.261 | 77.127 ± 1.248 | 86.419 ± 1.249 |
| conflict | 69.398 ± 1.017 | 69.472 ± 0.959 | 75.537 ± 0.741 | 70.246 ± 0.977 | 70.250 ± 0.980 | 76.752 ± 1.193 | 70.760 ± 0.519 | 70.823 ± 0.443 | 77.078 ± 0.584 |
| entertainment | 81.758 ± 0.511 | 82.028 ± 0.502 | 90.306 ± 0.293 | 81.579 ± 0.342 | 81.789 ± 0.388 | 90.198 ± 0.949 | 81.758 ± 0.609 | 82.049 ± 0.550 | 90.566 ± 0.073 |
| health | 79.579 ± 2.187 | 79.786 ± 1.979 | 86.426 ± 0.719 | 80.557 ± 1.781 | 80.855 ± 1.690 | 87.649 ± 0.336 | 80.825 ± 0.700 | 81.050 ± 0.668 | 87.684 ± 0.266 |
| politics | 74.316 ± 0.343 | 74.334 ± 0.356 | 81.615 ± 1.227 | 75.112 ± 0.163 | 75.118 ± 0.163 | 83.009 ± 0.448 | 74.961 ± 0.074 | 75.003 ± 0.080 | 82.813 ± 0.261 |
| society | 73.221 ± 2.405 | 73.812 ± 3.148 | 82.531 ± 2.093 | 73.332 ± 0.655 | 73.812 ± 0.806 | 82.888 ± 0.479 | 75.760 ± 1.370 | 76.793 ± 1.969 | 84.249 ± 1.195 |

### Separate reference · 3-seed calibrated-probability ensemble

| Model | Domain F1 | Acc | Pooled F1 | Pooled Acc | Weighted fold F1 | AUROC | Raw BCE | Cal BCE | Raw ECE | Cal ECE | Real FPR | Fake recall | Post-hoc oracle gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FT_ERM | 75.921 | 76.088 | 75.992 | 76.045 | 75.864 | 84.463 | 0.58803 | 0.49440 | 10.944 | 6.701 | 24.000 | 76.630 | 1.347 |
| A0 | 76.979 | 77.147 | 76.641 | 76.700 | 76.521 | 85.175 | 0.50624 | 0.47664 | 8.065 | 5.595 | 22.942 | 77.352 | 0.808 |
| G1 | 77.292 | 77.546 | 77.106 | 77.230 | 76.923 | 85.572 | 0.48981 | 0.47217 | 7.366 | 6.157 | 24.780 | 79.596 | 0.888 |

Per document, average the three calibrated fake probabilities, then classify at 0.5. Raw loss and ECE columns use the corresponding raw probability average. No ensemble source fit or single-model parameter count is assigned.

## 3 · 配对差值 / Paired contrasts

Left minus right, equal domains, pp. Conditional percentile 95% intervals use 20,000 paired within-fold document resamples with replacement (NumPy seed 2021). F1/Acc use joint label/decision counts as in the sealed evaluator. AUROC uses empirical document counts with half credit for ties. Mean-of-seed differences use the same document multiplicities across all seeds. Exact two-sided p enumerates all 64 fold sign patterns under sign symmetry. W/T/L counts folds with tolerance 1e−10 pp. All comparisons are exploratory and unadjusted. Training sets overlap, so fold exchangeability is a working assumption. Intervals condition on observed models and domains. They exclude uncertainty from new training runs or new domains.

### 2021 · paired fold differences

| Pair | Metric | Δ pp | 95% CI | Exact p | W/T/L |
|---|---:|---:|---:|---:|---:|
| EANN_Text-FT_ERM | macro_f1 | +0.515 | [-0.217, +1.245] | 0.687500 | 3/0/3 |
| EANN_Text-FT_ERM | accuracy | +0.358 | [-0.371, +1.079] | 0.750000 | 3/0/3 |
| EANN_Text-FT_ERM | auroc | -1.075 | [-1.631, -0.519] | 0.406250 | 3/0/3 |
| MDFEND-FT_ERM | macro_f1 | +0.331 | [-0.461, +1.115] | 0.750000 | 3/0/3 |
| MDFEND-FT_ERM | accuracy | +0.058 | [-0.729, +0.839] | 1.000000 | 3/0/3 |
| MDFEND-FT_ERM | auroc | +0.259 | [-0.283, +0.803] | 0.718750 | 4/0/2 |
| PlainMoE-FT_ERM | macro_f1 | -1.339 | [-2.086, -0.600] | 0.343750 | 2/0/4 |
| PlainMoE-FT_ERM | accuracy | -1.329 | [-2.071, -0.595] | 0.312500 | 2/0/4 |
| PlainMoE-FT_ERM | auroc | -1.390 | [-1.946, -0.823] | 0.250000 | 2/0/4 |
| VREx-FT_ERM | macro_f1 | -1.137 | [-1.880, -0.380] | 0.250000 | 2/0/4 |
| VREx-FT_ERM | accuracy | -1.220 | [-1.949, -0.476] | 0.250000 | 2/0/4 |
| VREx-FT_ERM | auroc | -2.304 | [-2.905, -1.704] | 0.062500 | 1/0/5 |
| GroupDRO-FT_ERM | macro_f1 | +0.377 | [-0.402, +1.158] | 0.812500 | 3/0/3 |
| GroupDRO-FT_ERM | accuracy | +0.246 | [-0.532, +1.025] | 0.843750 | 3/0/3 |
| GroupDRO-FT_ERM | auroc | -1.333 | [-1.914, -0.748] | 0.531250 | 3/0/3 |
| A0-FT_ERM | macro_f1 | +0.940 | [+0.267, +1.618] | 0.437500 | 4/0/2 |
| A0-FT_ERM | accuracy | +0.693 | [+0.025, +1.369] | 0.562500 | 4/0/2 |
| A0-FT_ERM | auroc | +0.998 | [+0.558, +1.442] | 0.250000 | 5/0/1 |
| V3_debiased-FT_ERM | macro_f1 | -0.198 | [-0.914, +0.528] | 0.843750 | 3/0/3 |
| V3_debiased-FT_ERM | accuracy | -0.458 | [-1.164, +0.260] | 0.750000 | 3/0/3 |
| V3_debiased-FT_ERM | auroc | +0.175 | [-0.367, +0.696] | 0.812500 | 4/0/2 |
| V3_debiased_zero-FT_ERM | macro_f1 | -0.198 | [-0.914, +0.528] | 0.843750 | 3/0/3 |
| V3_debiased_zero-FT_ERM | accuracy | -0.458 | [-1.164, +0.260] | 0.750000 | 3/0/3 |
| V3_debiased_zero-FT_ERM | auroc | +0.175 | [-0.367, +0.696] | 0.812500 | 4/0/2 |
| G1-FT_ERM | macro_f1 | +0.840 | [+0.172, +1.511] | 0.375000 | 4/0/2 |
| G1-FT_ERM | accuracy | +0.685 | [+0.028, +1.344] | 0.500000 | 4/0/2 |
| G1-FT_ERM | auroc | +1.507 | [+1.056, +1.955] | 0.031250 | 6/0/0 |
| V3_full-FT_ERM | macro_f1 | -0.141 | [-0.935, +0.658] | 0.906250 | 2/0/4 |
| V3_full-FT_ERM | accuracy | -0.405 | [-1.191, +0.389] | 0.781250 | 2/0/4 |
| V3_full-FT_ERM | auroc | +0.369 | [-0.176, +0.911] | 0.718750 | 3/0/3 |
| V3_full_zero-FT_ERM | macro_f1 | -0.254 | [-1.031, +0.525] | 0.812500 | 2/0/4 |
| V3_full_zero-FT_ERM | accuracy | -0.491 | [-1.264, +0.283] | 0.718750 | 2/0/4 |
| V3_full_zero-FT_ERM | auroc | +0.369 | [-0.176, +0.911] | 0.718750 | 3/0/3 |
| G1-EANN_Text | macro_f1 | +0.325 | [-0.408, +1.056] | 0.656250 | 4/0/2 |
| G1-EANN_Text | accuracy | +0.328 | [-0.406, +1.052] | 0.625000 | 4/0/2 |
| G1-EANN_Text | auroc | +2.582 | [+2.013, +3.141] | 0.062500 | 5/0/1 |
| G1-MDFEND | macro_f1 | +0.510 | [-0.238, +1.245] | 0.250000 | 4/0/2 |
| G1-MDFEND | accuracy | +0.628 | [-0.120, +1.366] | 0.156250 | 4/0/2 |
| G1-MDFEND | auroc | +1.249 | [+0.759, +1.731] | 0.031250 | 6/0/0 |
| G1-PlainMoE | macro_f1 | +2.179 | [+1.452, +2.900] | 0.031250 | 6/0/0 |
| G1-PlainMoE | accuracy | +2.015 | [+1.298, +2.725] | 0.031250 | 6/0/0 |
| G1-PlainMoE | auroc | +2.897 | [+2.355, +3.438] | 0.062500 | 5/0/1 |
| G1-VREx | macro_f1 | +1.978 | [+1.220, +2.727] | 0.062500 | 5/0/1 |
| G1-VREx | accuracy | +1.906 | [+1.158, +2.649] | 0.062500 | 5/0/1 |
| G1-VREx | auroc | +3.811 | [+3.181, +4.436] | 0.031250 | 6/0/0 |
| G1-GroupDRO | macro_f1 | +0.464 | [-0.260, +1.190] | 0.656250 | 5/0/1 |
| G1-GroupDRO | accuracy | +0.439 | [-0.283, +1.164] | 0.656250 | 5/0/1 |
| G1-GroupDRO | auroc | +2.840 | [+2.291, +3.381] | 0.031250 | 6/0/0 |
| A0-EANN_Text | macro_f1 | +0.425 | [-0.289, +1.141] | 0.500000 | 4/0/2 |
| A0-EANN_Text | accuracy | +0.336 | [-0.376, +1.052] | 0.593750 | 4/0/2 |
| A0-EANN_Text | auroc | +2.073 | [+1.489, +2.654] | 0.062500 | 5/0/1 |
| A0-MDFEND | macro_f1 | +0.609 | [-0.145, +1.371] | 0.187500 | 4/0/2 |
| A0-MDFEND | accuracy | +0.636 | [-0.117, +1.393] | 0.218750 | 4/0/2 |
| A0-MDFEND | auroc | +0.740 | [+0.205, +1.266] | 0.187500 | 5/0/1 |
| A0-PlainMoE | macro_f1 | +2.279 | [+1.526, +3.035] | 0.093750 | 5/0/1 |
| A0-PlainMoE | accuracy | +2.023 | [+1.271, +2.778] | 0.093750 | 5/0/1 |
| A0-PlainMoE | auroc | +2.388 | [+1.819, +2.950] | 0.062500 | 5/0/1 |
| A0-VREx | macro_f1 | +2.078 | [+1.306, +2.846] | 0.031250 | 6/0/0 |
| A0-VREx | accuracy | +1.914 | [+1.152, +2.674] | 0.062500 | 5/0/1 |
| A0-VREx | auroc | +3.303 | [+2.666, +3.949] | 0.031250 | 6/0/0 |
| A0-GroupDRO | macro_f1 | +0.564 | [-0.169, +1.296] | 0.406250 | 4/0/2 |
| A0-GroupDRO | accuracy | +0.447 | [-0.285, +1.181] | 0.500000 | 4/0/2 |
| A0-GroupDRO | auroc | +2.331 | [+1.752, +2.908] | 0.031250 | 6/0/0 |
| V3_debiased-EANN_Text | macro_f1 | -0.713 | [-1.474, +0.041] | 0.312500 | 3/0/3 |
| V3_debiased-EANN_Text | accuracy | -0.815 | [-1.571, -0.066] | 0.281250 | 3/0/3 |
| V3_debiased-EANN_Text | auroc | +1.250 | [+0.615, +1.865] | 0.156250 | 5/0/1 |
| V3_debiased-MDFEND | macro_f1 | -0.529 | [-1.312, +0.223] | 0.187500 | 2/0/4 |
| V3_debiased-MDFEND | accuracy | -0.516 | [-1.298, +0.238] | 0.218750 | 2/0/4 |
| V3_debiased-MDFEND | auroc | -0.084 | [-0.659, +0.481] | 0.906250 | 3/0/3 |
| V3_debiased-PlainMoE | macro_f1 | +1.141 | [+0.372, +1.912] | 0.406250 | 3/0/3 |
| V3_debiased-PlainMoE | accuracy | +0.871 | [+0.108, +1.636] | 0.593750 | 3/0/3 |
| V3_debiased-PlainMoE | auroc | +1.564 | [+0.937, +2.188] | 0.281250 | 4/0/2 |
| V3_debiased-VREx | macro_f1 | +0.940 | [+0.135, +1.744] | 0.218750 | 4/0/2 |
| V3_debiased-VREx | accuracy | +0.762 | [-0.028, +1.551] | 0.375000 | 4/0/2 |
| V3_debiased-VREx | auroc | +2.479 | [+1.783, +3.169] | 0.093750 | 5/0/1 |
| V3_debiased-GroupDRO | macro_f1 | -0.574 | [-1.313, +0.180] | 0.625000 | 3/0/3 |
| V3_debiased-GroupDRO | accuracy | -0.704 | [-1.441, +0.049] | 0.437500 | 3/0/3 |
| V3_debiased-GroupDRO | auroc | +1.508 | [+0.902, +2.107] | 0.093750 | 5/0/1 |
| V3_debiased-A0 | macro_f1 | -1.138 | [-1.769, -0.505] | 0.062500 | 1/0/5 |
| V3_debiased-A0 | accuracy | -1.151 | [-1.782, -0.520] | 0.062500 | 1/0/5 |
| V3_debiased-A0 | auroc | -0.823 | [-1.221, -0.430] | 0.093750 | 1/0/5 |
| V3_debiased-G1 | macro_f1 | -1.038 | [-1.684, -0.394] | 0.218750 | 2/0/4 |
| V3_debiased-G1 | accuracy | -1.143 | [-1.788, -0.501] | 0.187500 | 2/0/4 |
| V3_debiased-G1 | auroc | -1.332 | [-1.730, -0.947] | 0.093750 | 1/0/5 |
| V3_debiased-V3_debiased_zero | macro_f1 | +0.000 | [+0.000, +0.000] | 1.000000 | 0/6/0 |
| V3_debiased-V3_debiased_zero | accuracy | +0.000 | [+0.000, +0.000] | 1.000000 | 0/6/0 |
| V3_debiased-V3_debiased_zero | auroc | +0.000 | [+0.000, +0.000] | 1.000000 | 0/6/0 |
| G1-A0 | macro_f1 | -0.100 | [-0.684, +0.480] | 0.906250 | 2/0/4 |
| G1-A0 | accuracy | -0.008 | [-0.590, +0.571] | 0.968750 | 2/0/4 |
| G1-A0 | auroc | +0.509 | [+0.192, +0.824] | 0.375000 | 4/0/2 |

### 2022 · paired fold differences

| Pair | Metric | Δ pp | 95% CI | Exact p | W/T/L |
|---|---:|---:|---:|---:|---:|
| A0-FT_ERM | macro_f1 | +0.327 | [-0.412, +1.054] | 0.687500 | 4/0/2 |
| A0-FT_ERM | accuracy | +0.378 | [-0.359, +1.097] | 0.562500 | 4/0/2 |
| A0-FT_ERM | auroc | +0.689 | [+0.199, +1.182] | 0.281250 | 4/0/2 |
| G1-FT_ERM | macro_f1 | +1.754 | [+1.027, +2.484] | 0.125000 | 5/0/1 |
| G1-FT_ERM | accuracy | +2.014 | [+1.290, +2.743] | 0.093750 | 5/0/1 |
| G1-FT_ERM | auroc | +1.752 | [+1.247, +2.263] | 0.031250 | 6/0/0 |
| G1-A0 | macro_f1 | +1.427 | [+0.785, +2.070] | 0.093750 | 5/0/1 |
| G1-A0 | accuracy | +1.636 | [+0.996, +2.274] | 0.093750 | 5/0/1 |
| G1-A0 | auroc | +1.062 | [+0.674, +1.444] | 0.031250 | 6/0/0 |

### 2023 · paired fold differences

| Pair | Metric | Δ pp | 95% CI | Exact p | W/T/L |
|---|---:|---:|---:|---:|---:|
| A0-FT_ERM | macro_f1 | +1.289 | [+0.636, +1.938] | 0.093750 | 5/0/1 |
| A0-FT_ERM | accuracy | +1.379 | [+0.730, +2.028] | 0.093750 | 5/0/1 |
| A0-FT_ERM | auroc | +1.514 | [+1.122, +1.901] | 0.031250 | 6/0/0 |
| G1-FT_ERM | macro_f1 | +1.562 | [+0.871, +2.248] | 0.062500 | 5/0/1 |
| G1-FT_ERM | accuracy | +1.681 | [+0.992, +2.366] | 0.062500 | 5/0/1 |
| G1-FT_ERM | auroc | +1.020 | [+0.595, +1.440] | 0.062500 | 5/0/1 |
| G1-A0 | macro_f1 | +0.274 | [-0.312, +0.863] | 0.437500 | 3/0/3 |
| G1-A0 | accuracy | +0.302 | [-0.280, +0.884] | 0.406250 | 3/0/3 |
| G1-A0 | auroc | -0.495 | [-0.830, -0.161] | 0.031250 | 0/0/6 |

### ensemble · paired fold differences

| Pair | Metric | Δ pp | 95% CI | Exact p | W/T/L |
|---|---:|---:|---:|---:|---:|
| A0-FT_ERM | macro_f1 | +1.058 | [+0.478, +1.644] | 0.031250 | 6/0/0 |
| A0-FT_ERM | accuracy | +1.059 | [+0.480, +1.645] | 0.031250 | 6/0/0 |
| A0-FT_ERM | auroc | +0.712 | [+0.417, +0.998] | 0.125000 | 5/0/1 |
| G1-FT_ERM | macro_f1 | +1.371 | [+0.792, +1.954] | 0.031250 | 6/0/0 |
| G1-FT_ERM | accuracy | +1.458 | [+0.882, +2.035] | 0.031250 | 6/0/0 |
| G1-FT_ERM | auroc | +1.110 | [+0.796, +1.424] | 0.031250 | 6/0/0 |
| G1-A0 | macro_f1 | +0.313 | [-0.195, +0.833] | 0.656250 | 4/0/2 |
| G1-A0 | accuracy | +0.398 | [-0.105, +0.916] | 0.750000 | 3/1/2 |
| G1-A0 | auroc | +0.398 | [+0.192, +0.604] | 0.156250 | 4/0/2 |

### seed_mean · paired fold differences

| Pair | Metric | Δ pp | 95% CI | Exact p | W/T/L |
|---|---:|---:|---:|---:|---:|
| A0-FT_ERM | macro_f1 | +0.852 | [+0.426, +1.280] | 0.093750 | 5/0/1 |
| A0-FT_ERM | accuracy | +0.817 | [+0.391, +1.244] | 0.125000 | 4/1/1 |
| A0-FT_ERM | auroc | +1.067 | [+0.771, +1.355] | 0.062500 | 5/0/1 |
| G1-FT_ERM | macro_f1 | +1.386 | [+0.950, +1.821] | 0.062500 | 5/0/1 |
| G1-FT_ERM | accuracy | +1.460 | [+1.026, +1.891] | 0.031250 | 6/0/0 |
| G1-FT_ERM | auroc | +1.426 | [+1.113, +1.739] | 0.031250 | 6/0/0 |
| G1-A0 | macro_f1 | +0.534 | [+0.182, +0.883] | 0.156250 | 4/0/2 |
| G1-A0 | accuracy | +0.643 | [+0.295, +0.993] | 0.125000 | 4/0/2 |
| G1-A0 | auroc | +0.359 | [+0.161, +0.557] | 0.093750 | 5/0/1 |

### Paired training seeds · n=3, eight sign patterns, minimum two-sided p=0.25

| Pair | Metric | 2021 | 2022 | 2023 | Mean ± SD (pp) | Exact p | Seed W/T/L |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0-FT_ERM | macro_f1 | +0.940 | +0.327 | +1.289 | +0.852 ± 0.487 | 0.250 | 3/0/0 |
| A0-FT_ERM | accuracy | +0.693 | +0.378 | +1.379 | +0.817 ± 0.512 | 0.250 | 3/0/0 |
| A0-FT_ERM | auroc | +0.998 | +0.689 | +1.514 | +1.067 ± 0.417 | 0.250 | 3/0/0 |
| G1-FT_ERM | macro_f1 | +0.840 | +1.754 | +1.562 | +1.386 ± 0.482 | 0.250 | 3/0/0 |
| G1-FT_ERM | accuracy | +0.685 | +2.014 | +1.681 | +1.460 ± 0.691 | 0.250 | 3/0/0 |
| G1-FT_ERM | auroc | +1.507 | +1.752 | +1.020 | +1.426 ± 0.373 | 0.250 | 3/0/0 |
| G1-A0 | macro_f1 | -0.100 | +1.427 | +0.274 | +0.534 ± 0.796 | 0.500 | 2/0/1 |
| G1-A0 | accuracy | -0.008 | +1.636 | +0.302 | +0.643 ± 0.874 | 0.500 | 2/0/1 |
| G1-A0 | auroc | +0.509 | +1.062 | -0.495 | +0.359 ± 0.789 | 0.500 | 2/0/1 |

## 4 · 造假策略与平台 / Pooled target subgroups

Accuracy within each group, pooling documents across folds. Label 0 measures specificity. Labels 1–5 measure recall within each fake type. Platform class counts matter because prevalences differ. All splits and methods have identical document IDs, labels and platforms. No causal or image-input claim follows from a fabrication category. Dashes indicate an absent class.

### fine_grained_label · 2021 accuracy (%)

| fine_grained_label | n | Real | Fake | FT_ERM | EANN_Text | MDFEND | PlainMoE | VREx | GroupDRO | A0 | V3_debiased | V3_debiased_zero | G1 | V3_full | V3_full_zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 Real | 7206 | 7206 | 0 | 73.217 | 73.231 | 74.854 | 70.691 | 76.617 | 71.982 | 75.978 | 75.645 | 75.645 | 75.507 | 76.492 | 76.381 |
| 1 Text-Image Inconsistency | 1426 | 0 | 1426 | 77.279 | 75.877 | 74.474 | 77.489 | 72.791 | 75.105 | 76.648 | 76.438 | 76.438 | 76.928 | 72.230 | 72.230 |
| 2 Content-Knowledge Inconsistency | 1261 | 0 | 1261 | 75.734 | 75.099 | 76.368 | 80.095 | 70.975 | 78.113 | 73.434 | 74.465 | 74.465 | 75.178 | 72.165 | 71.927 |
| 3 Text-Based Fake | 3407 | 0 | 3407 | 79.894 | 81.274 | 80.569 | 81.421 | 74.171 | 82.389 | 79.718 | 78.867 | 78.867 | 79.337 | 76.460 | 76.695 |
| 4 Image-Based Fake | 1720 | 0 | 1720 | 87.151 | 81.744 | 78.081 | 79.767 | 79.360 | 80.756 | 75.814 | 73.779 | 73.779 | 81.105 | 75.233 | 75.233 |
| 5 Others | 263 | 0 | 263 | 39.924 | 36.882 | 34.601 | 37.643 | 34.981 | 36.122 | 37.643 | 30.038 | 30.038 | 34.601 | 30.038 | 30.038 |

### fine_grained_label · mean ± sample SD

| Model | fine_grained_label | n | Real | Fake | Acc % | Real recall % | Fake recall % | G1 doc effE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FT_ERM | 0 Real | 7206 | 7206 | 0 | 75.317 ± 1.820 | 75.317 ± 1.820 | — | — |
| A0 | 0 Real | 7206 | 7206 | 0 | 76.025 ± 0.144 | 76.025 ± 0.144 | — | — |
| G1 | 0 Real | 7206 | 7206 | 0 | 73.994 ± 2.337 | 73.994 ± 2.337 | — | 3.969 ± 0.009 |
| FT_ERM | 1 Text-Image Inconsistency | 1426 | 0 | 1426 | 75.292 ± 1.724 | — | 75.292 ± 1.724 | — |
| A0 | 1 Text-Image Inconsistency | 1426 | 0 | 1426 | 75.900 ± 0.813 | — | 75.900 ± 0.813 | — |
| G1 | 1 Text-Image Inconsistency | 1426 | 0 | 1426 | 78.728 ± 2.372 | — | 78.728 ± 2.372 | 3.943 ± 0.033 |
| FT_ERM | 2 Content-Knowledge Inconsistency | 1261 | 0 | 1261 | 73.962 ± 1.575 | — | 73.962 ± 1.575 | — |
| A0 | 2 Content-Knowledge Inconsistency | 1261 | 0 | 1261 | 73.830 ± 0.346 | — | 73.830 ± 0.346 | — |
| G1 | 2 Content-Knowledge Inconsistency | 1261 | 0 | 1261 | 76.394 ± 2.315 | — | 76.394 ± 2.315 | 3.953 ± 0.016 |
| FT_ERM | 3 Text-Based Fake | 3407 | 0 | 3407 | 78.045 ± 1.605 | — | 78.045 ± 1.605 | — |
| A0 | 3 Text-Based Fake | 3407 | 0 | 3407 | 79.346 ± 0.801 | — | 79.346 ± 0.801 | — |
| G1 | 3 Text-Based Fake | 3407 | 0 | 3407 | 81.098 ± 2.330 | — | 81.098 ± 2.330 | 3.952 ± 0.016 |
| FT_ERM | 4 Image-Based Fake | 1720 | 0 | 1720 | 78.779 ± 7.251 | — | 78.779 ± 7.251 | — |
| A0 | 4 Image-Based Fake | 1720 | 0 | 1720 | 77.752 ± 1.865 | — | 77.752 ± 1.865 | — |
| G1 | 4 Image-Based Fake | 1720 | 0 | 1720 | 85.233 ± 6.555 | — | 85.233 ± 6.555 | 3.930 ± 0.044 |
| FT_ERM | 5 Others | 263 | 0 | 263 | 38.783 ± 1.976 | — | 38.783 ± 1.976 | — |
| A0 | 5 Others | 263 | 0 | 263 | 35.995 ± 2.854 | — | 35.995 ± 2.854 | — |
| G1 | 5 Others | 263 | 0 | 263 | 37.769 ± 2.803 | — | 37.769 ± 2.803 | 3.970 ± 0.010 |

### platform · 2021 accuracy (%)

| platform | n | Real | Fake | FT_ERM | EANN_Text | MDFEND | PlainMoE | VREx | GroupDRO | A0 | V3_debiased | V3_debiased_zero | G1 | V3_full | V3_full_zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| apnews | 692 | 627 | 65 | 90.029 | 88.873 | 90.462 | 89.740 | 90.462 | 90.318 | 90.462 | 90.607 | 90.607 | 90.462 | 90.462 | 90.462 |
| cdc_gov | 217 | 214 | 3 | 98.618 | 97.235 | 97.696 | 98.618 | 97.696 | 96.774 | 98.618 | 98.618 | 98.618 | 98.618 | 98.618 | 98.618 |
| cnn | 2191 | 1971 | 220 | 88.818 | 88.818 | 89.274 | 88.955 | 89.639 | 89.639 | 89.639 | 89.639 | 89.639 | 89.868 | 89.822 | 89.776 |
| reddit | 2845 | 944 | 1901 | 90.826 | 91.107 | 90.228 | 89.912 | 90.756 | 89.666 | 91.529 | 90.650 | 90.650 | 91.459 | 90.123 | 90.053 |
| snope | 7543 | 2469 | 5074 | 68.222 | 67.520 | 67.851 | 66.247 | 65.478 | 66.936 | 67.135 | 66.273 | 66.273 | 67.771 | 65.597 | 65.610 |
| twitter | 847 | 323 | 524 | 60.213 | 57.969 | 56.671 | 54.782 | 54.427 | 56.789 | 58.087 | 56.553 | 56.553 | 58.678 | 53.483 | 53.601 |
| washingtonpost | 948 | 658 | 290 | 67.089 | 66.456 | 67.405 | 68.671 | 68.987 | 68.987 | 68.460 | 68.882 | 68.882 | 69.093 | 69.304 | 69.093 |

### platform · mean ± sample SD

| Model | platform | n | Real | Fake | Acc % | Real recall % | Fake recall % | G1 doc effE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FT_ERM | apnews | 692 | 627 | 65 | 90.270 ± 0.221 | 99.468 ± 0.244 | 1.538 ± 1.538 | — |
| A0 | apnews | 692 | 627 | 65 | 90.318 ± 0.250 | 99.628 ± 0.368 | 0.513 ± 0.888 | — |
| G1 | apnews | 692 | 627 | 65 | 90.511 ± 0.083 | 99.894 ± 0.092 | 0.000 ± 0.000 | 3.987 ± 0.008 |
| FT_ERM | cdc_gov | 217 | 214 | 3 | 98.464 ± 0.266 | 99.844 ± 0.270 | 0.000 ± 0.000 | — |
| A0 | cdc_gov | 217 | 214 | 3 | 98.464 ± 0.266 | 99.844 ± 0.270 | 0.000 ± 0.000 | — |
| G1 | cdc_gov | 217 | 214 | 3 | 98.618 ± 0.000 | 100.000 ± 0.000 | 0.000 ± 0.000 | 3.978 ± 0.010 |
| FT_ERM | cnn | 2191 | 1971 | 220 | 89.244 ± 0.380 | 99.070 ± 0.511 | 1.212 ± 1.050 | — |
| A0 | cnn | 2191 | 1971 | 220 | 89.548 ± 0.158 | 99.526 ± 0.205 | 0.152 ± 0.262 | — |
| G1 | cnn | 2191 | 1971 | 220 | 89.639 ± 0.199 | 99.594 ± 0.268 | 0.455 ± 0.455 | 3.985 ± 0.006 |
| FT_ERM | reddit | 2845 | 944 | 1901 | 90.721 ± 0.093 | 83.298 ± 2.066 | 94.406 ± 1.165 | — |
| A0 | reddit | 2845 | 944 | 1901 | 90.803 ± 0.778 | 83.581 ± 0.318 | 94.389 ± 1.007 | — |
| G1 | reddit | 2845 | 944 | 1901 | 91.470 ± 0.404 | 83.121 ± 0.401 | 95.616 ± 0.616 | 3.938 ± 0.036 |
| FT_ERM | snope | 7543 | 2469 | 5074 | 66.702 ± 1.319 | 45.133 ± 3.127 | 77.197 ± 3.466 | — |
| A0 | snope | 7543 | 2469 | 5074 | 67.489 ± 0.339 | 46.119 ± 1.149 | 77.887 ± 0.943 | — |
| G1 | snope | 7543 | 2469 | 5074 | 68.642 ± 0.926 | 41.150 ± 6.035 | 82.019 ± 4.178 | 3.949 ± 0.019 |
| FT_ERM | twitter | 847 | 323 | 524 | 58.402 ± 1.675 | 33.024 ± 3.310 | 74.046 ± 4.748 | — |
| A0 | twitter | 847 | 323 | 524 | 58.717 ± 0.594 | 33.127 ± 4.025 | 74.491 ± 1.623 | — |
| G1 | twitter | 847 | 323 | 524 | 60.331 ± 1.856 | 26.832 ± 7.742 | 80.980 ± 7.720 | 3.960 ± 0.016 |
| FT_ERM | washingtonpost | 948 | 658 | 290 | 68.460 ± 1.244 | 95.745 ± 2.300 | 6.552 ± 1.195 | — |
| A0 | washingtonpost | 948 | 658 | 290 | 69.093 ± 0.633 | 97.822 ± 1.826 | 3.908 ± 3.488 | — |
| G1 | washingtonpost | 948 | 658 | 290 | 68.671 ± 0.731 | 97.467 ± 2.948 | 3.333 ± 4.311 | 3.987 ± 0.006 |

### G1 target effE · doc

| Seed | business | conflict | entertainment | health | politics | society | doc_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 3.982 | 3.924 | 3.927 | 3.904 | 3.965 | 3.913 | 3.939 |
| 2022 | 3.982 | 3.972 | 3.951 | 3.986 | 3.964 | 3.949 | 3.961 |
| 2023 | 3.971 | 3.983 | 3.976 | 3.984 | 3.968 | 3.967 | 3.972 |
| Mean ± SD | 3.978 ± 0.007 | 3.960 ± 0.032 | 3.951 ± 0.025 | 3.958 ± 0.047 | 3.966 ± 0.002 | 3.943 ± 0.028 | 3.957 ± 0.017 |

### G1 target effE · module

| Seed | business | conflict | entertainment | health | politics | society | module_fold_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 3.807 | 3.753 | 3.743 | 3.801 | 3.871 | 3.664 | 3.773 |
| 2022 | 3.782 | 3.663 | 3.726 | 3.870 | 3.751 | 3.697 | 3.748 |
| 2023 | 3.709 | 3.744 | 3.800 | 3.853 | 3.809 | 3.750 | 3.778 |
| Mean ± SD | 3.766 ± 0.051 | 3.720 ± 0.050 | 3.757 ± 0.039 | 3.841 ± 0.036 | 3.810 ± 0.060 | 3.704 ± 0.043 | 3.766 ± 0.016 |

Document effE is exp(entropy) of each document's four mean gate weights, pooled by item. Module effE uses the archived per-module summary then averages folds equally. Neither identifies domain-agnostic reasoning specialization.

## 双语留一域索引 · Bilingual LODO ledger

中文 Weibo21 · weibo21_lodo_v1 · 9 folds · 8,713 documents. 英文 FineFake · finefake_lodo_v1 · 6 folds · 15,283 documents. Both use text and independent encoder windows. Language, labels, encoder, topics and recipes differ. 两库分列，不合并样本或跨库排名。下表只对同一轨道的完整九折计算域等权均值。

Historical evidence snapshot on origin/main at b2c2c20d719a4be676e59e386599cb20a6f8f52e. The snapshot locates archived evidence. Each available execution SHA and run path is recorded in lodo_archive_summary.json → bilingual → rows → folds. Early full-text records have manifest identities and file hashes without an inferred execution commit. No historical checkpoints were loaded.

### Weibo21 · 完整九折 / complete nine-fold records (%)

| Track / stage | Cell | Seed | Batch × folds | F1 | Acc | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| finetune_fulltext_v1 | erm | 2021 | B32 × 1 + B128 × 8 | 84.517 | 86.004 | 93.496 |
| finetune_fulltext_v1 | textcnn | 2021 | B32 × 1 + B128 × 8 | 84.212 | 85.731 | 93.215 |
| finetune_fulltext_v1 | bigru | 2021 | B32 × 1 + B128 × 8 | 84.436 | 86.325 | 93.070 |
| finetune_fulltext_v1 | eann_text | 2021 | B32 × 9 | 85.019 | 86.553 | 91.980 |
| finetune_fulltext_v1 | vrex | 2021 | B32 × 1 + B128 × 8 | 84.573 | 85.865 | 93.340 |
| finetune_fulltext_v1 | groupdro | 2021 | B32 × 1 + B128 × 8 | 83.971 | 85.557 | 93.232 |
| finetune_fulltext_v1 | dear | 2021 | B32 × 9 | 84.371 | 86.008 | 90.491 |
| finetune_fulltext_v1 | mermaid | 2021 | B32 × 9 | 81.488 | 83.349 | 88.317 |
| finetune_fulltext_v1 | plain_moe | 2021 | B32 × 9 | 85.195 | 86.593 | 93.407 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/disentangled_moe | 2021 | B256 × 9 | 84.331 | 85.767 | 92.907 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/prediction_consistency | 2021 | B256 × 9 | 84.151 | 85.529 | 93.035 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/routing_consistency | 2021 | B256 × 9 | 84.739 | 86.331 | 93.044 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/no_domain_adversary | 2021 | B256 × 9 | 84.209 | 85.737 | 92.832 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/no_domain_supervision | 2021 | B256 × 9 | 84.482 | 86.083 | 93.194 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/route_only_consistency | 2021 | B256 × 9 | 83.970 | 85.390 | 93.074 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/unmasked_expert_input | 2021 | B256 × 9 | 84.136 | 85.709 | 93.061 |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd/unmasked_router_input | 2021 | B256 × 9 | 83.531 | 85.166 | 91.961 |
| issue-10/stage2a | Final | 2021 | B128 × 9 | 83.632 | 85.200 | 92.536 |
| issue-10/stage2b | G1 | 2021 | B32 × 9 | 86.198 | 87.526 | 92.622 |
| issue-10/stage2b | G2 | 2021 | B32 × 9 | 85.427 | 86.848 | 93.004 |
| issue-10/stage2c | G1 | 2022 | B32 × 9 | 84.778 | 86.190 | 92.352 |
| issue-10/stage2c | G1 | 2023 | B32 × 9 | 85.679 | 87.142 | 92.879 |
| issue-15/stage_a | A0 | 2021 | B32 × 9 | 85.394 | 86.854 | 92.608 |
| issue-15/stage_a | A1 | 2021 | B32 × 9 | 85.114 | 86.515 | 92.727 |
| issue-15/stage_a | A2 | 2021 | B32 × 9 | 85.333 | 86.747 | 92.292 |
| issue-15/stage_a | A3 | 2021 | B32 × 9 | 85.211 | 86.672 | 93.405 |
| issue-19/bilingual | V3_debiased | 2021 | B32 × 9 | 85.958 | 87.348 | 92.225 |
| issue-19/bilingual | V3_debiased_zero | 2021 | B32 × 9 | 85.935 | 87.325 | 92.225 |
| issue-19/bilingual | V3_full | 2021 | B32 × 9 | 85.200 | 86.671 | 92.072 |
| issue-19/bilingual | V3_full_zero | 2021 | B32 × 9 | 85.224 | 86.677 | 92.072 |
| issue-19/bilingual | V3_hetero | 2021 | B32 × 9 | 84.415 | 85.835 | 91.498 |

### Weibo21 · 部分折 / partial coverage, no nine-fold estimate

| Track / stage | Cell | Seed | Batch × folds | Observed targets |
|---|---:|---:|---:|---:|
| finetune_fulltext_v1 | cirm_fnd | 2021 | B32 × 2 | disasters, education |
| finetune_fulltext_v1 | cirm_fnd | 2022 | B32 × 1 | disasters |
| finetune_fulltext_batch_ceiling_v1 | cirm_fnd | 2021 | B256 × 7 | entertainment, finance, health, military, politics, science, society |
| issue-10 | S0_deconf | 2021 | B128 × 2 | disasters, finance |
| issue-10 | S0_plain | 2021 | B128 × 2 | disasters, finance |
| issue-10/stage1 | M1_loramoe | 2021 | B128 × 3 | disasters, entertainment, finance |
| issue-10/stage1 | M2_cfmask | 2021 | B128 × 3 | disasters, entertainment, finance |
| issue-10/stage1 | M3_full | 2021 | B128 × 3 | disasters, entertainment, finance |
| issue-10/stage1 | M0_plain | 2021 | B128 × 1 | entertainment |
| issue-10/stage15 | V1_llrd_moe | 2021 | B128 × 3 | disasters, entertainment, finance |
| issue-10/stage15 | V2_causal_ortho | 2021 | B128 × 3 | disasters, entertainment, finance |

### Separate historical CIRM references · seed 2021 (%)

| Track | F1 | Acc | AUROC |
|---|---:|---:|---:|
| Frozen / truncated · #10 Stage 2B reference | 82.568 | 84.356 | 91.435 |
| Full text · mixed B32 × 2 + B256 × 7 | 83.891 | 85.364 | 92.859 |

The mixed row is a descriptive reconstruction from two disjoint sets of targets. Its nine folds do not share one batch recipe. Freezing, length, precision and training also differ. No single-factor interpretation or matched rerun is implied.

### Weibo21 · G1 · Stage 2B / 2C (%)

| Estimator | F1 | Acc | AUROC |
|---|---:|---:|---:|
| Single model · 2021–23 | 85.552 ± 0.718 | 86.952 ± 0.688 | 92.618 ± 0.263 |
| Raw probability ensemble | 86.038 | 87.416 | 93.800 |

证据路径 / evidence paths at the snapshot

- reports/finetune_fulltext_20261113/completed_records_20261117/INDEX.csv and adjacent manifest.json. Checked each indexed LODO result and run manifest. Excluded seen-domain and En-3 jobs. ERM, TextCNN, BiGRU, VREx and GroupDRO mix disasters B32 with eight B128 folds under finetune_fulltext_baseline_autotuned_v1. The index track remains finetune_fulltext_v1. The original CIRM full rows span two tracks and are left separate. No complete MDFEND row in that index.
- reports/issue-10/{stage0_results.json,stage1/stage1_results.json,stage15/stage15_results.json}. Early coverage only. M0 also referenced two S0_plain folds. No duplicate runs added.
- reports/issue-10/{stage2a/stage2a_results.json,stage2b/stage2b_results.json,stage2c/confirmation.json}. Final uses B128. G1/G2 use B32. Source-selected G2 remains G_star. G1 in 2C reuses the nine 2B seed-2021 runs. The raw ensemble and the single-model average are different estimands.
- reports/issue-15/stage_a/stage_a_summary.json covers B32 A0–A3. reports/issue-19/bilingual/bilingual_summary.json adds Weibo21 V3 cells, reuses A0–A3/G1, and supplies the 24 FineFake controls. The zero-shift rows reuse identical logits.
- FineFake 见主表及 reports/issue-22/completion/{run_plan.json,source_lock.json,completion_summary.json}. The #22 plan is pinned at 06c26f595ae3826e72f799d3ff3df3f7db6587e4. The Issue #22 receipt pins the results commit. B32 全文微调基线与自然采样对照的采样、优化和选模配方不同。仅 FT_ERM、A0、G1 各有三个训练种子。

## 5 · 执行核验 / Execution receipt

Training including preflight 157877.58/194400 s, preflight 26.65 s. One-shot evaluation 1765.33/7200 s, 2026-12-25T11:27:15.722312+08:00 to 2026-12-25T11:56:41.038652+08:00. 72/72 completed, zero retries. All source locks preceded the exclusive target claim. Fresh reload reproduced every source row for each run before target access. No additional inference in the CPU archive.

Early stops 71/72. Other stops issue-22_finefake_entertainment_MDFEND_s2021_r01 (epoch cap). Of 42 runs reporting C1–C4, 42 passed C1–C3 and 31 met the descriptive C4 range. Five external baselines have no such flags. Their epoch, step, loss and stop records remain available. Reaching a cap does not certify convergence.

### New runs only · GPU ledger durations exclude preflight

| Method | Runs | Seconds | Min updates | Max updates | Source selection |
|---|---:|---:|---:|---:|---:|
| V3_debiased | 6 | 15432.71 | 2513 | 4015 | single_epoch × 6 |
| EANN_Text | 6 | 12067.62 | 2268 | 4745 | single_epoch × 6 |
| MDFEND | 6 | 13536.78 | 2268 | 5472 | single_epoch × 6 |
| PlainMoE | 6 | 13008.80 | 2016 | 4688 | single_epoch × 6 |
| VREx | 6 | 9754.30 | 2016 | 5472 | single_epoch × 6 |
| GroupDRO | 6 | 9619.93 | 1764 | 5130 | single_epoch × 6 |
| FT_ERM | 12 | 16302.73 | 1512 | 4380 | top3_soup × 4, single_epoch × 4, top5_soup × 4 |
| A0 | 12 | 22544.69 | 2016 | 4788 | top5_soup × 5, top3_soup × 6, single_epoch × 1 |
| G1 | 12 | 45583.38 | 2268 | 4380 | top3_soup × 5, single_epoch × 4, top5_soup × 3 |

RoBERTa-base · BF16 · independent full-text windows · cap/patience 16/5. EANN_Text, MDFEND, PlainMoE, VREx and GroupDRO balance all five sources, use 2048-token microbatches and select one epoch. MDFEND uses mean source embedding on unseen domains. Other rows use natural sampling, 2048 tokens for FT_ERM/G1 and 4096 for A0/V3, head dropout 0.1 and LoRA dropout 0.1 where applicable, with source-selected single or top-3/5 soup. FT_ERM updates the encoder. Adapter models freeze the base. Recipe differences preclude attributing gaps to a single component. Source domain F1, then lower BCE, determines selection.

Rebuild on CPU from the checkout with python reports/issue-22/completion/summarize_completion.py. The script verifies the plan, source lock, exclusive claim, source fits, predictions and sealed summary. The initial --capture-receipt used only local JSON ledgers. All best.pt files remain local. The Git archive contains hashes and run evidence, excluding checkpoints and raw news.

Execution f196b7e39696f95186aa9dec14258b9576742d49

Sealed plan 06c26f595ae3826e72f799d3ff3df3f7db6587e4

Plan SHA-256 5be0f1c331408da5133041935242bfa9b0024393b61d973b04a29548586117c2

Source lock SHA-256 014b82b3b040c64d5d658490d49da13209222cf54826ad4ecdbe04b293863ea3
