# Issue 19 · Bilingual held-out domain evaluation

Revision 1 · seed and split 2021 · exploratory single seed · no default promotion

Highest observed domain F1 in the main rows was G1 (86.198%) on Weibo21 and A0 (76.599%) on FineFake. V3_full versus G1 was -0.998 pp (95% CI [-1.826, -0.181], exact p=0.050781) on Weibo21 and -0.982 pp (95% CI [-1.706, -0.268], exact p=0.281250) on FineFake. These datasets have different language, topic, sample and encoder distributions.

**H1.** Weibo21 V3_hetero trailed A0 by 0.979 pp and A1 by 0.699 pp. Both comparisons lost six of nine folds. The predicted transfer improvement lacks support. The A1 comparison changes both backbone routing and aggregation. The heterogeneous head adds 2,533,261 trainable parameters over A0.

**H2.** V3_debiased versus A3 gave F1 +0.747 pp (95% CI [+0.007, +1.511], exact p=0.195312) but AUROC -1.180 pp (95% CI [-1.813, -0.548], exact p=0.007812). AUROC declined in eight folds. This fails the joint claim of higher F1 with preserved ranking. A positive temperature and a constant shift preserve within-fold rank. The models also differ in backbone routing and training objectives, so the ranking change cannot be assigned to PS-Ortho alone.

**LOSO.** Weibo21 V3_debiased 1/9 passed, 1 shifted, ΔF1 +0.023 pp. Weibo21 V3_full 3/9 passed, 3 shifted, ΔF1 -0.024 pp. FineFake V3_full 3/6 passed, 3 shifted, ΔF1 +0.113 pp. The source gate tests source transfer only. Each zero comparison isolates the shift on fixed logits.

**English transfer.** A0 versus FT_ERM gave +0.940 pp (95% CI [+0.267, +1.618], exact p=0.437500). The feature-distortion hypothesis is not identified by this comparison. Encoder updates, learning rates, regularization and snapshot precision differ. No representation drift intervention was run.

A0 minus FT_ERM varied from -3.370 pp on society to +5.213 pp on health. V3_full beat A0 only on business. Relative to G1, V3_full increased pooled real recall by 0.985 pp and lost fake recall across all five fake categories. The largest drop was -5.872 pp on image-based fake items. Platform prevalence varies sharply. For example, cdc_gov has only three fake examples among 217 documents, so its high accuracy gives little evidence about fake recall.

**Routing.** Pooled semantic / lexical / discourse weights were 0.627 / 0.222 / 0.151 for Weibo21 V3_hetero, 0.658 / 0.203 / 0.140 for Weibo21 V3_full and 0.540 / 0.216 / 0.244 for FineFake V3_full. FineFake semantic weight averaged 0.534 for single windows and 0.575 for longer documents. G1 averaged 3.939/4 effective experts per document and 3.773/4 by equal-fold module summary. FineFake semantic means ranged from 0.422 on entertainment to 0.684 on business. Averages can hide conditional routing. Length, topic, class and platform are intertwined. Unequal gates cannot establish domain-agnostic reasoning specialization or causal utility.


## Reading the evidence

The sealed evaluator checked 51 source-selected checkpoints, locked all source fits, then compared a fresh source reload row for row before each target evaluation. Weibo21 adds 45 archived controls from Issues 10 and 15. See run_plan.json, source_lock.json, target_once.lock, training_receipt.json and each run_manifest.json in this directory.

LODO uses full body text in independent encoder windows. B32 natural sampling, BF16 autocast, head dropout 0.1, LoRA dropout 0.1 where applicable. Weibo21 and FineFake use epoch cap / patience / cosine horizon 24/6/18 and 16/5/14. Source validation domain F1 then lower BCE selects a single epoch or top-3/5 soup. FT_ERM updates all layers with plain BCE and BF16 snapshots. Adapter cells freeze the encoder and retain the task regularizers.

Calibrated scores use z/T_src − τ_src. Temperatures minimize source NLL in [0.25, 10]. ECE uses ten equal-width bins. The zero rows reuse the same logits and temperature with no shift. LOSO uses the sealed 121-point grid, 0.01τ² penalty and absolute-shift tie-break.

Differences use equal-domain means and 20,000 paired within-fold resamples, seed 2021. F1 and accuracy resample joint label and decision counts. The additional H2 AUROC analysis resamples paired documents with half credit for ties. Intervals are percentile intervals. Bootstrap p doubles the smaller tail at zero, capped at 1. Exact p enumerates fold sign flips using absolute mean differences. All tests are two-sided and unadjusted. W/T/L uses a 1e−10 pp tie tolerance. Sample intervals condition on fixed folds and models. Folds share training data. Neither test measures seed variability. Weibo21 targets were previously examined.

## weibo21 · 9 folds · 8,713 documents

Rates in %. Domain means give each fold one vote. Pooled F1 uses one confusion matrix. Weighted F1 averages fold F1 by sample count. Source F1 uses unshifted source validation.

| Model | Domain F1 | Domain Acc | Pooled F1 | Pooled Acc | Weighted F1 | AUROC | Real FPR | Fake recall | Source F1 |
|---|---|---|---|---|---|---|---|---|---|
| A0 | 85.394 | 86.854 | 87.187 | 87.226 | 85.827 | 92.608 | 11.912 | 83.056 | 92.517 |
| A1 | 85.114 | 86.515 | 86.929 | 86.962 | 85.636 | 92.727 | 12.660 | 83.438 | 92.593 |
| A2 | 85.333 | 86.747 | 87.149 | 87.192 | 85.811 | 92.292 | 11.675 | 83.020 | 92.452 |
| A3 | 85.211 | 86.672 | 86.882 | 86.951 | 85.510 | 93.405 | 10.927 | 81.795 | 92.475 |
| G1 | 86.198 | 87.526 | 87.402 | 87.433 | 86.084 | 92.622 | 11.324 | 84.355 | 92.725 |
| V3_hetero | 84.415 | 85.835 | 85.897 | 85.929 | 84.594 | 91.498 | 12.880 | 82.858 | 92.205 |
| V3_debiased | 85.958 | 87.348 | 87.478 | 87.524 | 86.147 | 92.225 | 11.125 | 83.284 | 92.602 |
| V3_full | 85.200 | 86.671 | 86.744 | 86.790 | 85.362 | 92.072 | 11.947 | 82.854 | 92.176 |
| V3_debiased_zero | 85.935 | 87.325 | 87.467 | 87.513 | 86.135 | 92.225 | 11.171 | 83.284 | 92.602 |
| V3_full_zero | 85.224 | 86.677 | 86.759 | 86.801 | 85.380 | 92.072 | 12.429 | 83.444 | 92.176 |


| Model | BCE raw | BCE calibrated | ECE raw % | ECE calibrated % | Oracle gap pp¹ | Trainable | Active/token | Updates min–max |
|---|---|---|---|---|---|---|---|---|
| A0 | 0.58349 | 0.37992 | 11.926 | 6.883 | 1.862 | 7,840,523 | 7,840,523 | 3100–4462 |
| A1 | 0.56924 | 0.37990 | 11.858 | 7.289 | 1.793 | 9,929,499 | 7,963,419 | 1746–4620 |
| A2 | 0.57376 | 0.38108 | 11.773 | 6.784 | 1.505 | 9,929,499 | 7,963,419 | 1860–4800 |
| A3 | 0.56268 | 0.37531 | 12.047 | 7.081 | 2.029 | 9,929,499 | 7,963,419 | 2178–4620 |
| G1 | 0.54663 | 0.36676 | 11.082 | 6.746 | 1.390 | 9,929,499 | 7,963,419 | 1683–5112 |
| V3_hetero | 0.55128 | 0.38606 | 11.742 | 7.140 | 1.735 | 10,373,784 | 10,373,784 | 2800–4620 |
| V3_debiased | 0.55748 | 0.37237 | 11.509 | 6.653 | 1.433 | 7,840,523 | 7,840,523 | 2170–5040 |
| V3_full | 0.52144 | 0.37083 | 11.037 | 7.033 | 1.000 | 10,373,784 | 10,373,784 | 1704–4800 |
| V3_debiased_zero | 0.55748 | 0.37026 | 11.509 | 6.494 | 1.456 | 7,840,523 | 7,840,523 | 2170–5040 |
| V3_full_zero | 0.52144 | 0.36661 | 11.037 | 6.643 | 0.976 | 10,373,784 | 10,373,784 | 1704–4800 |

¹ Post-hoc diagnostic only. For each target fold, the best F1 over all distinct score splits (ties kept together) minus locked F1, averaged in points. No oracle settings are saved or applied. Active counts include routers and all shared trainable parameters, excluding inactive FFN experts. They are a parameter proxy, not FLOPs. Historical G1 uses A1’s matching Top-2 accounting (9,929,499 minus half of 3,932,160 FFN weights).

### Held-out fold Macro-F1 (%)

| Fold | n | A0 | A1 | A2 | A3 | G1 | V3_hetero | V3_debiased | V3_full |
|---|---|---|---|---|---|---|---|---|---|
| disasters | 749 | 84.356 | 84.592 | 82.207 | 83.799 | 83.484 | 80.364 | 83.036 | 83.000 |
| finance | 1270 | 86.511 | 87.013 | 87.334 | 86.133 | 88.016 | 85.511 | 87.529 | 85.269 |
| entertainment | 1386 | 82.695 | 83.661 | 82.801 | 82.770 | 83.204 | 82.157 | 84.268 | 82.668 |
| education | 473 | 84.639 | 83.331 | 85.785 | 85.753 | 84.833 | 82.614 | 84.406 | 83.345 |
| health | 955 | 84.057 | 83.652 | 82.980 | 81.300 | 83.635 | 82.498 | 84.368 | 83.951 |
| military | 319 | 87.457 | 86.124 | 83.436 | 84.788 | 87.885 | 88.304 | 85.981 | 87.246 |
| politics | 796 | 83.705 | 83.732 | 86.465 | 85.471 | 85.752 | 84.240 | 84.801 | 86.285 |
| science | 225 | 86.179 | 85.898 | 88.295 | 88.295 | 90.909 | 86.714 | 90.812 | 87.245 |
| society | 2540 | 88.942 | 88.020 | 88.697 | 88.592 | 88.061 | 87.328 | 88.420 | 87.788 |

### Paired differences · left minus right · 512 sign patterns

| macro_f1 | Δ pp | 95% paired CI pp | Bootstrap p | Exact p | W/T/L |
|---|---|---|---|---|---|
| V3_full-V3_hetero | +0.785 | [-0.028, +1.596] | 0.05930 | 0.082031 | 7/0/2 |
| V3_full-G1 | -0.998 | [-1.826, -0.181] | 0.01690 | 0.050781 | 2/0/7 |
| V3_full-A0 | -0.194 | [-1.003, +0.614] | 0.63280 | 0.578125 | 2/0/7 |
| V3_full-A1 | +0.086 | [-0.751, +0.930] | 0.84760 | 0.878906 | 5/0/4 |
| V3_full-A2 | -0.134 | [-1.001, +0.728] | 0.76160 | 0.843750 | 3/0/6 |
| V3_full-A3 | -0.012 | [-0.831, +0.801] | 0.98340 | 0.964844 | 3/0/6 |
| V3_full-V3_debiased | -0.758 | [-1.588, +0.060] | 0.07050 | 0.203125 | 2/0/7 |
| V3_debiased-V3_debiased_zero | +0.023 | [+0.000, +0.070] | 0.73560 | 1.000000 | 1/8/0 |
| V3_full-V3_full_zero | -0.024 | [-0.288, +0.245] | 0.85170 | 1.000000 | 2/6/1 |
| V3_hetero-A0 | -0.979 | [-1.862, -0.091] | 0.02950 | 0.078125 | 3/0/6 |
| V3_hetero-A1 | -0.699 | [-1.599, +0.207] | 0.12620 | 0.292969 | 3/0/6 |
| V3_debiased-A0 | +0.564 | [-0.156, +1.289] | 0.12450 | 0.449219 | 5/0/4 |
| V3_debiased-A3 | +0.747 | [+0.007, +1.511] | 0.04760 | 0.195312 | 5/0/4 |
| V3_debiased-G1 | -0.240 | [-1.012, +0.520] | 0.54210 | 0.460938 | 3/0/6 |


| accuracy | Δ pp | 95% paired CI pp | Bootstrap p | Exact p | W/T/L |
|---|---|---|---|---|---|
| V3_full-V3_hetero | +0.836 | [+0.101, +1.566] | 0.02380 | 0.054688 | 7/0/2 |
| V3_full-G1 | -0.855 | [-1.616, -0.100] | 0.02610 | 0.082031 | 2/0/7 |
| V3_full-A0 | -0.183 | [-0.914, +0.546] | 0.62240 | 0.656250 | 2/1/6 |
| V3_full-A1 | +0.156 | [-0.611, +0.921] | 0.69550 | 0.734375 | 4/1/4 |
| V3_full-A2 | -0.076 | [-0.867, +0.710] | 0.84770 | 0.929688 | 4/1/4 |
| V3_full-A3 | -0.001 | [-0.752, +0.740] | 0.99690 | 0.996094 | 3/0/6 |
| V3_full-V3_debiased | -0.678 | [-1.425, +0.062] | 0.07320 | 0.230469 | 2/0/7 |
| V3_debiased-V3_debiased_zero | +0.023 | [+0.000, +0.070] | 0.73560 | 1.000000 | 1/8/0 |
| V3_full-V3_full_zero | -0.006 | [-0.258, +0.257] | 0.95750 | 1.000000 | 2/6/1 |
| V3_hetero-A0 | -1.018 | [-1.820, -0.222] | 0.01150 | 0.062500 | 3/0/6 |
| V3_hetero-A1 | -0.679 | [-1.503, +0.149] | 0.10430 | 0.292969 | 3/0/6 |
| V3_debiased-A0 | +0.495 | [-0.159, +1.150] | 0.13860 | 0.445312 | 5/0/4 |
| V3_debiased-A3 | +0.677 | [-0.003, +1.377] | 0.05190 | 0.203125 | 5/0/4 |
| V3_debiased-G1 | -0.177 | [-0.899, +0.532] | 0.62400 | 0.578125 | 3/2/4 |


| auroc | Δ pp | 95% paired CI pp | Bootstrap p | Exact p | W/T/L |
|---|---|---|---|---|---|
| V3_debiased-A3 | -1.180 | [-1.813, -0.548] | 0.00020 | 0.007812 | 1/0/8 |

### Source calibration and safety gate

T is fitted on all selected source validation logits. LOSO holds out each source domain for shift validation only. Pass requires mean LOSO F1 > zero F1 + 0.0005. Only the eligible cells use the gate. Target Δ compares the locked decision to τ=0.

| Model | Fold | T_src | Zero % src | LOSO % src | Gate | τ_src | Zero % target | Target Δ pp |
|---|---|---|---|---|---|---|---|---|
| V3_debiased | disasters | 1.92122 | 91.548 | 91.498 | fallback | +0.00 | 83.036 | +0.000 |
| V3_debiased | finance | 1.83549 | 92.761 | 92.761 | fallback | +0.00 | 87.529 | +0.000 |
| V3_debiased | entertainment | 1.79962 | 93.073 | 93.073 | fallback | +0.00 | 84.268 | +0.000 |
| V3_debiased | education | 1.88848 | 92.276 | 92.352 | pass | +0.23 | 84.199 | +0.207 |
| V3_debiased | health | 1.61620 | 93.553 | 93.602 | fallback | +0.00 | 84.368 | +0.000 |
| V3_debiased | military | 1.91285 | 93.368 | 93.309 | fallback | +0.00 | 85.981 | +0.000 |
| V3_debiased | politics | 1.90260 | 92.061 | 92.061 | fallback | +0.00 | 84.801 | +0.000 |
| V3_debiased | science | 1.76698 | 93.090 | 93.033 | fallback | +0.00 | 90.812 | +0.000 |
| V3_debiased | society | 1.79961 | 91.686 | 91.242 | fallback | +0.00 | 88.420 | +0.000 |
| V3_full | disasters | 1.86412 | 90.894 | 90.981 | pass | -0.12 | 82.857 | +0.143 |
| V3_full | finance | 1.70355 | 92.437 | 92.461 | fallback | +0.00 | 85.269 | +0.000 |
| V3_full | entertainment | 1.67920 | 94.023 | 93.999 | fallback | +0.00 | 82.668 | +0.000 |
| V3_full | education | 1.78125 | 90.953 | 91.451 | pass | +0.46 | 84.080 | -0.735 |
| V3_full | health | 1.73924 | 93.066 | 93.066 | fallback | +0.00 | 83.951 | +0.000 |
| V3_full | military | 1.77036 | 92.602 | 92.459 | fallback | +0.00 | 87.246 | +0.000 |
| V3_full | politics | 1.79858 | 91.596 | 91.367 | fallback | +0.00 | 86.285 | +0.000 |
| V3_full | science | 1.63159 | 92.574 | 93.145 | pass | +0.26 | 86.870 | +0.375 |
| V3_full | society | 1.78550 | 91.438 | 90.887 | fallback | +0.00 | 87.788 | +0.000 |

Source temperatures for fixed τ=0 cells. Historical Weibo21 controls use the same source-only fit in this CPU audit. Their archived decisions are unchanged.

| Fold | A0 | A1 | A2 | A3 | G1 | V3_hetero |
|---|---|---|---|---|---|---|
| disasters | 1.92697 | 1.93473 | 1.90778 | 1.93987 | 1.86962 | 1.78058 |
| finance | 1.78397 | 1.76786 | 1.77548 | 1.77228 | 1.42029 | 1.69331 |
| entertainment | 1.93318 | 1.82592 | 1.78992 | 1.81873 | 1.77007 | 1.75316 |
| education | 1.96388 | 1.83727 | 1.69364 | 1.89964 | 1.94868 | 1.82963 |
| health | 1.83526 | 1.73335 | 1.79372 | 1.79750 | 1.75878 | 1.74054 |
| military | 1.86646 | 1.85281 | 1.96324 | 1.86600 | 1.86981 | 1.71106 |
| politics | 1.84557 | 1.86082 | 1.91656 | 1.67114 | 1.82257 | 1.68596 |
| science | 1.82343 | 1.79590 | 1.74465 | 1.74998 | 1.83372 | 1.71246 |
| society | 1.78322 | 1.74959 | 1.67770 | 1.79144 | 1.83909 | 1.75946 |

### Target routing

Each cell gives **mean ± population SD · p10 / p50 / p90** over individual documents. Effective counts are exp(−Σ g log g) per document. Length uses body tokens before windowing. Label and prediction groups use 0 real and 1 fake.

| V3_hetero | n | sem | lex | disc | effective |
|---|---|---|---|---|---|
| all | 8713 | 0.6273 ± 0.1605 · 0.3973 / 0.6621 / 0.8125 | 0.2219 ± 0.1227 · 0.1137 / 0.1898 / 0.3718 | 0.1507 ± 0.1014 · 0.0402 / 0.1214 / 0.3121 | 2.3239 ± 0.4081 · 1.7969 / 2.2884 / 2.9152 |
| domain=disasters | 749 | 0.6427 ± 0.1679 · 0.4119 / 0.6573 / 0.8564 | 0.1782 ± 0.1083 · 0.0604 / 0.1549 / 0.3180 | 0.1790 ± 0.1020 · 0.0621 / 0.1517 / 0.3290 | 2.3086 ± 0.4620 · 1.6633 / 2.2871 / 2.9273 |
| domain=education | 473 | 0.6255 ± 0.1541 · 0.3659 / 0.6600 / 0.7918 | 0.2114 ± 0.0879 · 0.0964 / 0.2019 / 0.3354 | 0.1631 ± 0.1096 · 0.0346 / 0.1480 / 0.3312 | 2.3502 ± 0.4051 · 1.8360 / 2.2399 / 2.9764 |
| domain=entertainment | 1386 | 0.6512 ± 0.1490 · 0.4277 / 0.6898 / 0.8186 | 0.1968 ± 0.0535 · 0.1338 / 0.1885 / 0.2678 | 0.1520 ± 0.1061 · 0.0334 / 0.1242 / 0.3193 | 2.3174 ± 0.4301 · 1.7588 / 2.2751 / 2.9236 |
| domain=finance | 1270 | 0.5154 ± 0.1906 · 0.3120 / 0.4753 / 0.8659 | 0.3728 ± 0.2020 · 0.0693 / 0.3913 / 0.6408 | 0.1119 ± 0.0902 · 0.0285 / 0.0760 / 0.2705 | 2.3261 ± 0.4247 · 1.6259 / 2.3854 / 2.8472 |
| domain=health | 955 | 0.6439 ± 0.1356 · 0.4234 / 0.6783 / 0.7917 | 0.2065 ± 0.0452 · 0.1520 / 0.2008 / 0.2697 | 0.1496 ± 0.1013 · 0.0446 / 0.1197 / 0.3167 | 2.3493 ± 0.3956 · 1.8573 / 2.3032 / 2.9340 |
| domain=military | 319 | 0.6535 ± 0.1915 · 0.3880 / 0.6733 / 0.8769 | 0.1988 ± 0.1159 · 0.0677 / 0.1759 / 0.3555 | 0.1477 ± 0.1033 · 0.0519 / 0.1019 / 0.3223 | 2.2494 ± 0.5041 · 1.5798 / 2.3401 / 2.9471 |
| domain=politics | 796 | 0.6554 ± 0.1335 · 0.4519 / 0.6895 / 0.8132 | 0.1803 ± 0.0621 · 0.1059 / 0.1718 / 0.2694 | 0.1643 ± 0.0909 · 0.0498 / 0.1530 / 0.2971 | 2.3306 ± 0.4017 · 1.8193 / 2.2768 / 2.9022 |
| domain=science | 225 | 0.5562 ± 0.1561 · 0.3792 / 0.5206 / 0.8090 | 0.3437 ± 0.1754 · 0.1027 / 0.3301 / 0.5806 | 0.1001 ± 0.1016 · 0.0146 / 0.0572 / 0.2905 | 2.2761 ± 0.3668 · 1.8401 / 2.1973 / 2.8687 |
| domain=society | 2540 | 0.6541 ± 0.1334 · 0.4298 / 0.6971 / 0.7911 | 0.1861 ± 0.0527 · 0.1328 / 0.1730 / 0.2626 | 0.1598 ± 0.0984 · 0.0553 / 0.1302 / 0.3200 | 2.3281 ± 0.3632 · 1.8879 / 2.2595 / 2.9032 |
| label=0 | 4545 | 0.6038 ± 0.1611 · 0.3734 / 0.6364 / 0.7950 | 0.2683 ± 0.1389 · 0.1473 / 0.2184 / 0.4885 | 0.1279 ± 0.0999 · 0.0305 / 0.0916 / 0.2984 | 2.3255 ± 0.3798 · 1.8380 / 2.2785 / 2.9040 |
| label=1 | 4168 | 0.6530 ± 0.1557 · 0.4228 / 0.6876 / 0.8325 | 0.1713 ± 0.0743 · 0.0831 / 0.1578 / 0.2689 | 0.1756 ± 0.0971 · 0.0635 / 0.1531 / 0.3230 | 2.3222 ± 0.4368 · 1.7537 / 2.2987 / 2.9205 |
| prediction=0 | 4585 | 0.5933 ± 0.1667 · 0.3511 / 0.6244 / 0.7913 | 0.2782 ± 0.1375 · 0.1520 / 0.2333 / 0.4919 | 0.1284 ± 0.1010 · 0.0305 / 0.0916 / 0.3011 | 2.3434 ± 0.3880 · 1.8507 / 2.2971 / 2.9418 |
| prediction=1 | 4128 | 0.6651 ± 0.1442 · 0.4459 / 0.6956 / 0.8343 | 0.1594 ± 0.0577 · 0.0817 / 0.1541 / 0.2405 | 0.1755 ± 0.0960 · 0.0640 / 0.1541 / 0.3192 | 2.3023 ± 0.4282 · 1.7414 / 2.2752 / 2.8921 |
| tokens<=510 | 8627 | 0.6281 ± 0.1606 · 0.3973 / 0.6636 / 0.8130 | 0.2215 ± 0.1227 · 0.1134 / 0.1894 / 0.3717 | 0.1503 ± 0.1014 · 0.0402 / 0.1209 / 0.3121 | 2.3216 ± 0.4080 · 1.7958 / 2.2850 / 2.9151 |
| tokens>510 | 86 | 0.5494 ± 0.1303 · 0.4008 / 0.5299 / 0.7627 | 0.2622 ± 0.1116 · 0.1539 / 0.2364 / 0.3861 | 0.1884 ± 0.1010 · 0.0459 / 0.1996 / 0.3133 | 2.5545 ± 0.3439 · 1.9558 / 2.6552 / 2.9177 |


| V3_full | n | sem | lex | disc | effective |
|---|---|---|---|---|---|
| all | 8713 | 0.6578 ± 0.1149 · 0.4756 / 0.6852 / 0.7877 | 0.2026 ± 0.0537 · 0.1395 / 0.1973 / 0.2721 | 0.1396 ± 0.0847 · 0.0458 / 0.1170 / 0.2745 | 2.3221 ± 0.3504 · 1.8943 / 2.2619 / 2.8605 |
| domain=disasters | 749 | 0.6827 ± 0.1301 · 0.4679 / 0.7244 / 0.8154 | 0.1906 ± 0.0586 · 0.1288 / 0.1693 / 0.2729 | 0.1267 ± 0.0860 · 0.0474 / 0.0974 / 0.2809 | 2.2364 ± 0.3917 · 1.7938 / 2.1457 / 2.8825 |
| domain=education | 473 | 0.6128 ± 0.0861 · 0.4921 / 0.6239 / 0.7134 | 0.2222 ± 0.0522 · 0.1477 / 0.2255 / 0.2883 | 0.1651 ± 0.0685 · 0.0742 / 0.1584 / 0.2612 | 2.4847 ± 0.2584 · 2.1612 / 2.4671 / 2.8344 |
| domain=entertainment | 1386 | 0.6767 ± 0.1123 · 0.4975 / 0.7065 / 0.8002 | 0.1877 ± 0.0398 · 0.1453 / 0.1787 / 0.2480 | 0.1357 ± 0.0869 · 0.0416 / 0.1117 / 0.2711 | 2.2724 ± 0.3593 · 1.8309 / 2.2227 / 2.8162 |
| domain=finance | 1270 | 0.6531 ± 0.1018 · 0.4834 / 0.6861 / 0.7566 | 0.2186 ± 0.0370 · 0.1720 / 0.2167 / 0.2666 | 0.1283 ± 0.0861 · 0.0406 / 0.1012 / 0.2745 | 2.3273 ± 0.3238 · 1.9623 / 2.2498 / 2.8491 |
| domain=health | 955 | 0.6594 ± 0.1128 · 0.4777 / 0.6869 / 0.7881 | 0.2165 ± 0.0613 · 0.1328 / 0.2291 / 0.3005 | 0.1241 ± 0.0827 · 0.0438 / 0.0923 / 0.2647 | 2.2963 ± 0.3401 · 1.9105 / 2.2359 / 2.8602 |
| domain=military | 319 | 0.6741 ± 0.1107 · 0.4769 / 0.7075 / 0.7880 | 0.1961 ± 0.0597 · 0.1243 / 0.1876 / 0.2777 | 0.1298 ± 0.0871 · 0.0412 / 0.1068 / 0.2683 | 2.2592 ± 0.3340 · 1.8950 / 2.1601 / 2.8574 |
| domain=politics | 796 | 0.6446 ± 0.1215 · 0.4459 / 0.6779 / 0.7620 | 0.2174 ± 0.0714 · 0.1512 / 0.1951 / 0.3339 | 0.1380 ± 0.0927 · 0.0306 / 0.1160 / 0.2863 | 2.3264 ± 0.3303 · 1.9686 / 2.2143 / 2.8808 |
| domain=science | 225 | 0.5895 ± 0.1049 · 0.4492 / 0.5819 / 0.7434 | 0.1866 ± 0.0711 · 0.0671 / 0.2064 / 0.2654 | 0.2239 ± 0.0477 · 0.1685 / 0.2209 / 0.2893 | 2.5551 ± 0.3143 · 2.0649 / 2.6335 / 2.9136 |
| domain=society | 2540 | 0.6584 ± 0.1168 · 0.4683 / 0.6902 / 0.7891 | 0.1952 ± 0.0483 · 0.1333 / 0.1899 / 0.2618 | 0.1464 ± 0.0794 · 0.0576 / 0.1251 / 0.2770 | 2.3374 ± 0.3549 · 1.8980 / 2.2729 / 2.8822 |
| label=0 | 4545 | 0.6503 ± 0.1102 · 0.4782 / 0.6731 / 0.7774 | 0.2239 ± 0.0481 · 0.1618 / 0.2227 / 0.2866 | 0.1258 ± 0.0864 · 0.0399 / 0.0946 / 0.2674 | 2.3254 ± 0.3451 · 1.9079 / 2.2639 / 2.8579 |
| label=1 | 4168 | 0.6660 ± 0.1192 · 0.4725 / 0.6995 / 0.7976 | 0.1795 ± 0.0497 · 0.1275 / 0.1681 / 0.2544 | 0.1545 ± 0.0802 · 0.0638 / 0.1348 / 0.2793 | 2.3186 ± 0.3560 · 1.8769 / 2.2596 / 2.8665 |
| prediction=0 | 4678 | 0.6384 ± 0.1178 · 0.4554 / 0.6634 / 0.7742 | 0.2318 ± 0.0479 · 0.1675 / 0.2327 / 0.2923 | 0.1297 ± 0.0897 · 0.0401 / 0.0965 / 0.2793 | 2.3546 ± 0.3605 · 1.9153 / 2.2923 / 2.8994 |
| prediction=1 | 4035 | 0.6802 ± 0.1070 · 0.5048 / 0.7072 / 0.7992 | 0.1688 ± 0.0379 · 0.1261 / 0.1632 / 0.2238 | 0.1510 ± 0.0770 · 0.0637 / 0.1328 / 0.2706 | 2.2845 ± 0.3344 · 1.8715 / 2.2342 / 2.8085 |
| tokens<=510 | 8627 | 0.6586 ± 0.1146 · 0.4768 / 0.6861 / 0.7880 | 0.2023 ± 0.0535 · 0.1392 / 0.1969 / 0.2718 | 0.1391 ± 0.0846 · 0.0456 / 0.1164 / 0.2739 | 2.3198 ± 0.3501 · 1.8934 / 2.2585 / 2.8596 |
| tokens>510 | 86 | 0.5781 ± 0.1103 · 0.4403 / 0.5943 / 0.7094 | 0.2360 ± 0.0608 · 0.1613 / 0.2333 / 0.3095 | 0.1859 ± 0.0882 · 0.0623 / 0.1833 / 0.3039 | 2.5519 ± 0.3026 · 2.1571 / 2.5798 / 2.8971 |

## finefake · 6 folds · 15,283 documents

Rates in %. Domain means give each fold one vote. Pooled F1 uses one confusion matrix. Weighted F1 averages fold F1 by sample count. Source F1 uses unshifted source validation.

| Model | Domain F1 | Domain Acc | Pooled F1 | Pooled Acc | Weighted F1 | AUROC | Real FPR | Fake recall | Source F1 |
|---|---|---|---|---|---|---|---|---|---|
| FT_ERM | 75.659 | 76.039 | 76.162 | 76.287 | 75.854 | 83.403 | 25.340 | 76.658 | 78.605 |
| A0 | 76.599 | 76.733 | 75.941 | 75.986 | 75.848 | 84.401 | 23.434 | 77.238 | 78.283 |
| G1 | 76.499 | 76.725 | 76.328 | 76.392 | 76.125 | 84.910 | 23.787 | 77.244 | 78.425 |
| V3_full | 75.517 | 75.634 | 74.771 | 74.789 | 74.642 | 83.772 | 24.298 | 76.300 | 77.675 |
| V3_full_zero | 75.405 | 75.549 | 74.750 | 74.769 | 74.611 | 83.772 | 24.347 | 76.005 | 77.675 |


| Model | BCE raw | BCE calibrated | ECE raw % | ECE calibrated % | Oracle gap pp¹ | Trainable | Active/token | Updates min–max |
|---|---|---|---|---|---|---|---|---|
| FT_ERM | 0.83959 | 0.50624 | 13.006 | 6.073 | 0.650 | 129,143,051 | 129,143,051 | 2344–3078 |
| A0 | 0.52747 | 0.48691 | 8.356 | 5.702 | 0.641 | 7,840,523 | 7,840,523 | 2268–3624 |
| G1 | 0.50679 | 0.48398 | 8.607 | 6.846 | 0.924 | 9,929,499 | 7,963,419 | 2513–3516 |
| V3_full | 0.54128 | 0.50431 | 9.803 | 7.754 | 1.516 | 10,373,784 | 10,373,784 | 2016–3650 |
| V3_full_zero | 0.54128 | 0.50144 | 9.803 | 7.368 | 1.629 | 10,373,784 | 10,373,784 | 2016–3650 |

¹ Post-hoc diagnostic only. For each target fold, the best F1 over all distinct score splits (ties kept together) minus locked F1, averaged in points. No oracle settings are saved or applied. Active counts include routers and all shared trainable parameters, excluding inactive FFN experts. They are a parameter proxy, not FLOPs. Historical G1 uses A1’s matching Top-2 accounting (9,929,499 minus half of 3,932,160 FFN weights).

### Held-out fold Macro-F1 (%)

| Fold | n | FT_ERM | A0 | G1 | V3_full |
|---|---|---|---|---|---|
| business | 956 | 74.650 | 77.271 | 75.701 | 77.615 |
| conflict | 1628 | 70.562 | 70.508 | 70.908 | 69.769 |
| entertainment | 3205 | 81.552 | 81.787 | 81.105 | 81.040 |
| health | 686 | 77.242 | 82.454 | 81.450 | 80.137 |
| politics | 5230 | 73.949 | 74.946 | 74.875 | 73.294 |
| society | 3578 | 75.997 | 72.627 | 74.955 | 71.250 |

### Paired differences · left minus right · 64 sign patterns

| macro_f1 | Δ pp | 95% paired CI pp | Bootstrap p | Exact p | W/T/L |
|---|---|---|---|---|---|
| V3_full-FT_ERM | -0.141 | [-0.935, +0.658] | 0.73150 | 0.906250 | 2/0/4 |
| V3_full-A0 | -1.081 | [-1.808, -0.368] | 0.00270 | 0.062500 | 1/0/5 |
| V3_full-G1 | -0.982 | [-1.706, -0.268] | 0.00660 | 0.281250 | 1/0/5 |
| V3_full-V3_full_zero | +0.113 | [-0.184, +0.408] | 0.45550 | 0.750000 | 2/3/1 |
| A0-FT_ERM | +0.940 | [+0.267, +1.618] | 0.00610 | 0.437500 | 4/0/2 |
| G1-FT_ERM | +0.840 | [+0.172, +1.511] | 0.01260 | 0.375000 | 4/0/2 |
| G1-A0 | -0.100 | [-0.684, +0.480] | 0.74400 | 0.906250 | 2/0/4 |


| accuracy | Δ pp | 95% paired CI pp | Bootstrap p | Exact p | W/T/L |
|---|---|---|---|---|---|
| V3_full-FT_ERM | -0.405 | [-1.191, +0.389] | 0.30500 | 0.781250 | 2/0/4 |
| V3_full-A0 | -1.098 | [-1.826, -0.382] | 0.00190 | 0.062500 | 1/0/5 |
| V3_full-G1 | -1.090 | [-1.808, -0.378] | 0.00260 | 0.281250 | 1/0/5 |
| V3_full-V3_full_zero | +0.086 | [-0.210, +0.380] | 0.57640 | 0.750000 | 2/3/1 |
| A0-FT_ERM | +0.693 | [+0.025, +1.369] | 0.04090 | 0.562500 | 4/0/2 |
| G1-FT_ERM | +0.685 | [+0.028, +1.344] | 0.04110 | 0.500000 | 4/0/2 |
| G1-A0 | -0.008 | [-0.590, +0.571] | 0.98700 | 0.968750 | 2/0/4 |

### Source calibration and safety gate

T is fitted on all selected source validation logits. LOSO holds out each source domain for shift validation only. Pass requires mean LOSO F1 > zero F1 + 0.0005. Only the eligible cells use the gate. Target Δ compares the locked decision to τ=0.

| Model | Fold | T_src | Zero % src | LOSO % src | Gate | τ_src | Zero % target | Target Δ pp |
|---|---|---|---|---|---|---|---|---|
| V3_full | business | 1.21279 | 77.671 | 78.322 | pass | +0.15 | 78.233 | -0.618 |
| V3_full | conflict | 1.60714 | 78.615 | 78.827 | pass | +0.07 | 69.591 | +0.178 |
| V3_full | entertainment | 2.07070 | 75.993 | 74.858 | fallback | +0.00 | 81.040 | +0.000 |
| V3_full | health | 1.43963 | 77.301 | 77.628 | pass | -0.29 | 79.020 | +1.117 |
| V3_full | politics | 1.57408 | 79.205 | 78.778 | fallback | +0.00 | 73.294 | +0.000 |
| V3_full | society | 1.44476 | 77.264 | 77.106 | fallback | +0.00 | 71.250 | +0.000 |

Source temperatures for fixed τ=0 cells. Historical Weibo21 controls use the same source-only fit in this CPU audit. Their archived decisions are unchanged.

| Fold | FT_ERM | A0 | G1 |
|---|---|---|---|
| business | 1.70901 | 1.13440 | 1.04923 |
| conflict | 2.66832 | 1.28384 | 1.50631 |
| entertainment | 2.54627 | 1.75873 | 1.05851 |
| health | 2.53748 | 1.67058 | 1.18135 |
| politics | 6.19524 | 1.34420 | 1.58873 |
| society | 1.32238 | 2.03843 | 1.24467 |

### FineFake subgroups

Pooled within each subgroup. Each entry gives accuracy / real recall / fake recall in %. A dash marks an absent class. Counts show the denominator for each recall. The classifier sees body text only. Subgroup outcomes cannot establish image or knowledge verification.

| fine_grained_label | n real | n fake | FT_ERM | A0 | G1 | V3_full |
|---|---|---|---|---|---|---|
| 0 Real | 7206 | 0 | 73.217 / 73.217 / — | 75.978 / 75.978 / — | 75.507 / 75.507 / — | 76.492 / 76.492 / — |
| 1 Text-Image Inconsistency | 0 | 1426 | 77.279 / — / 77.279 | 76.648 / — / 76.648 | 76.928 / — / 76.928 | 72.230 / — / 72.230 |
| 2 Content-Knowledge Inconsistency | 0 | 1261 | 75.734 / — / 75.734 | 73.434 / — / 73.434 | 75.178 / — / 75.178 | 72.165 / — / 72.165 |
| 3 Text-Based Fake | 0 | 3407 | 79.894 / — / 79.894 | 79.718 / — / 79.718 | 79.337 / — / 79.337 | 76.460 / — / 76.460 |
| 4 Image-Based Fake | 0 | 1720 | 87.151 / — / 87.151 | 75.814 / — / 75.814 | 81.105 / — / 81.105 | 75.233 / — / 75.233 |
| 5 Others | 0 | 263 | 39.924 / — / 39.924 | 37.643 / — / 37.643 | 34.601 / — / 34.601 | 30.038 / — / 30.038 |


| platform | n real | n fake | FT_ERM | A0 | G1 | V3_full |
|---|---|---|---|---|---|---|
| apnews | 627 | 65 | 90.029 / 99.203 / 1.538 | 90.462 / 99.841 / 0.000 | 90.462 / 99.841 / 0.000 | 90.462 / 99.841 / 0.000 |
| cdc_gov | 214 | 3 | 98.618 / 100.000 / 0.000 | 98.618 / 100.000 / 0.000 | 98.618 / 100.000 / 0.000 | 98.618 / 100.000 / 0.000 |
| cnn | 1971 | 220 | 88.818 / 98.529 / 1.818 | 89.639 / 99.645 / 0.000 | 89.868 / 99.899 / 0.000 | 89.822 / 99.797 / 0.455 |
| reddit | 944 | 1901 | 90.826 / 80.932 / 95.739 | 91.529 / 83.898 / 95.318 | 91.459 / 83.581 / 95.371 | 90.123 / 82.627 / 93.845 |
| snope | 2469 | 5074 | 68.222 / 41.555 / 81.198 | 67.135 / 46.335 / 77.257 | 67.771 / 43.945 / 79.365 | 65.597 / 45.200 / 75.522 |
| twitter | 323 | 524 | 60.213 / 29.412 / 79.198 | 58.087 / 28.483 / 76.336 | 58.678 / 32.198 / 75.000 | 53.483 / 48.916 / 56.298 |
| washingtonpost | 658 | 290 | 67.089 / 93.161 / 7.931 | 68.460 / 97.720 / 2.069 | 69.093 / 99.392 / 0.345 | 69.304 / 98.936 / 2.069 |

### Target routing

Each cell gives **mean ± population SD · p10 / p50 / p90** over individual documents. Effective counts are exp(−Σ g log g) per document. Length uses body tokens before windowing. Label and prediction groups use 0 real and 1 fake.

| G1 | n | effective |
|---|---|---|
| all | 15283 | 3.9385 ± 0.0547 · 3.8598 / 3.9538 / 3.9936 |
| domain=business | 956 | 3.9818 ± 0.0216 · 3.9588 / 3.9888 / 3.9982 |
| domain=conflict | 1628 | 3.9235 ± 0.0513 · 3.8561 / 3.9269 / 3.9871 |
| domain=entertainment | 3205 | 3.9270 ± 0.0650 · 3.8229 / 3.9476 / 3.9909 |
| domain=health | 686 | 3.9036 ± 0.0709 · 3.8073 / 3.9092 / 3.9865 |
| domain=politics | 5230 | 3.9646 ± 0.0316 · 3.9210 / 3.9727 / 3.9963 |
| domain=society | 3578 | 3.9127 ± 0.0513 · 3.8431 / 3.9150 / 3.9802 |
| label=0 | 7206 | 3.9605 ± 0.0414 · 3.8998 / 3.9768 / 3.9959 |
| label=1 | 8077 | 3.9189 ± 0.0575 · 3.8359 / 3.9283 / 3.9852 |
| prediction=0 | 7284 | 3.9666 ± 0.0364 · 3.9107 / 3.9809 / 3.9966 |
| prediction=1 | 7999 | 3.9129 ± 0.0560 · 3.8325 / 3.9232 / 3.9764 |
| fine_grained_label=0 | 7206 | 3.9605 ± 0.0414 · 3.8998 / 3.9768 / 3.9959 |
| fine_grained_label=1 | 1426 | 3.9053 ± 0.0657 · 3.8155 / 3.9114 / 3.9889 |
| fine_grained_label=2 | 1261 | 3.9358 ± 0.0479 · 3.8712 / 3.9457 / 3.9877 |
| fine_grained_label=3 | 3407 | 3.9340 ± 0.0457 · 3.8697 / 3.9422 / 3.9858 |
| fine_grained_label=4 | 1720 | 3.8814 ± 0.0576 · 3.8008 / 3.8877 / 3.9512 |
| fine_grained_label=5 | 263 | 3.9601 ± 0.0471 · 3.8863 / 3.9802 / 3.9978 |
| tokens<=510 | 12879 | 3.9292 ± 0.0545 · 3.8512 / 3.9410 / 3.9882 |
| tokens>510 | 2404 | 3.9885 ± 0.0102 · 3.9753 / 3.9912 / 3.9981 |

G1 also reports layer routing aggregated over target batches. Its effE uses a different averaging order from document-level MoE entropy above.

| Fold | G1 routing effE / 4 |
|---|---|
| business | 3.80715 |
| conflict | 3.75319 |
| entertainment | 3.74323 |
| health | 3.80113 |
| politics | 3.87086 |
| society | 3.66383 |


| V3_full | n | sem | lex | disc | effective |
|---|---|---|---|---|---|
| all | 15283 | 0.5405 ± 0.1246 · 0.3789 / 0.5539 / 0.6867 | 0.2157 ± 0.0923 · 0.1181 / 0.2023 / 0.3185 | 0.2438 ± 0.0481 · 0.1869 / 0.2392 / 0.3077 | 2.6474 ± 0.2339 · 2.2919 / 2.7005 / 2.9207 |
| domain=business | 956 | 0.6840 ± 0.0796 · 0.5925 / 0.6998 / 0.7688 | 0.1251 ± 0.0518 · 0.0783 / 0.1113 / 0.1799 | 0.1909 ± 0.0319 · 0.1523 / 0.1894 / 0.2279 | 2.2825 ± 0.2488 · 1.9922 / 2.2438 / 2.6005 |
| domain=conflict | 1628 | 0.6021 ± 0.0846 · 0.4952 / 0.5879 / 0.7418 | 0.1798 ± 0.0536 · 0.0957 / 0.1746 / 0.2550 | 0.2181 ± 0.0347 · 0.1616 / 0.2233 / 0.2571 | 2.5451 ± 0.2492 · 2.0984 / 2.6041 / 2.8371 |
| domain=entertainment | 3205 | 0.4217 ± 0.1362 · 0.1791 / 0.4503 / 0.5769 | 0.2747 ± 0.1137 · 0.1738 / 0.2366 / 0.5126 | 0.3036 ± 0.0471 · 0.2422 / 0.3014 / 0.3700 | 2.8106 ± 0.1599 · 2.6325 / 2.8228 / 2.9839 |
| domain=health | 686 | 0.5509 ± 0.0882 · 0.4304 / 0.5658 / 0.6403 | 0.1881 ± 0.0458 · 0.1398 / 0.1839 / 0.2424 | 0.2610 ± 0.0486 · 0.2151 / 0.2490 / 0.3306 | 2.6627 ± 0.2094 · 2.4440 / 2.6651 / 2.9117 |
| domain=politics | 5230 | 0.5544 ± 0.0705 · 0.4751 / 0.5452 / 0.6459 | 0.2115 ± 0.0506 · 0.1580 / 0.2136 / 0.2585 | 0.2341 ± 0.0285 · 0.1940 / 0.2375 / 0.2623 | 2.6797 ± 0.1812 · 2.4433 / 2.7273 / 2.8591 |
| domain=society | 3578 | 0.5582 ± 0.1246 · 0.3915 / 0.5801 / 0.6843 | 0.2150 ± 0.1121 · 0.1181 / 0.1875 / 0.3373 | 0.2268 ± 0.0266 · 0.1891 / 0.2303 / 0.2579 | 2.5951 ± 0.2025 · 2.2988 / 2.6324 / 2.8144 |
| label=0 | 7206 | 0.5548 ± 0.0942 · 0.4453 / 0.5543 / 0.6774 | 0.2060 ± 0.0704 · 0.1250 / 0.2008 / 0.2719 | 0.2392 ± 0.0423 · 0.1863 / 0.2385 / 0.2937 | 2.6510 ± 0.2167 · 2.3252 / 2.7016 / 2.8667 |
| label=1 | 8077 | 0.5277 ± 0.1453 · 0.3047 / 0.5537 / 0.6941 | 0.2244 ± 0.1075 · 0.1122 / 0.2043 / 0.3402 | 0.2479 ± 0.0524 · 0.1878 / 0.2400 / 0.3174 | 2.6442 ± 0.2482 · 2.2641 / 2.6996 / 2.9431 |
| prediction=0 | 7671 | 0.5663 ± 0.0886 · 0.4815 / 0.5617 / 0.6861 | 0.1997 ± 0.0681 · 0.1184 / 0.1980 / 0.2477 | 0.2340 ± 0.0373 · 0.1849 / 0.2357 / 0.2743 | 2.6282 ± 0.2137 · 2.2927 / 2.6820 / 2.8333 |
| prediction=1 | 7612 | 0.5145 ± 0.1481 · 0.2912 / 0.5394 / 0.6876 | 0.2319 ± 0.1091 · 0.1176 / 0.2107 / 0.3562 | 0.2536 ± 0.0553 · 0.1893 / 0.2452 / 0.3366 | 2.6667 ± 0.2511 · 2.2899 / 2.7191 / 2.9544 |
| fine_grained_label=0 | 7206 | 0.5548 ± 0.0942 · 0.4453 / 0.5543 / 0.6774 | 0.2060 ± 0.0704 · 0.1250 / 0.2008 / 0.2719 | 0.2392 ± 0.0423 · 0.1863 / 0.2385 / 0.2937 | 2.6510 ± 0.2167 · 2.3252 / 2.7016 / 2.8667 |
| fine_grained_label=1 | 1426 | 0.5058 ± 0.1225 · 0.3292 / 0.5129 / 0.6801 | 0.2275 ± 0.0702 · 0.1234 / 0.2239 / 0.3229 | 0.2667 ± 0.0604 · 0.1940 / 0.2582 / 0.3675 | 2.7331 ± 0.2532 · 2.3176 / 2.7962 / 2.9803 |
| fine_grained_label=2 | 1261 | 0.5495 ± 0.1054 · 0.3999 / 0.5547 / 0.6847 | 0.2027 ± 0.0593 · 0.1219 / 0.2019 / 0.2728 | 0.2478 ± 0.0526 · 0.1893 / 0.2398 / 0.3330 | 2.6586 ± 0.2408 · 2.3003 / 2.7026 / 2.9356 |
| fine_grained_label=3 | 3407 | 0.5674 ± 0.1048 · 0.4312 / 0.5711 / 0.7068 | 0.1929 ± 0.0596 · 0.1056 / 0.1941 / 0.2603 | 0.2396 ± 0.0511 · 0.1833 / 0.2332 / 0.3154 | 2.6155 ± 0.2506 · 2.2187 / 2.6595 / 2.9207 |
| fine_grained_label=4 | 1720 | 0.4382 ± 0.2055 · 0.1728 / 0.4932 / 0.6686 | 0.3087 ± 0.1730 · 0.1306 / 0.2463 / 0.5359 | 0.2531 ± 0.0430 · 0.2019 / 0.2499 / 0.3071 | 2.6393 ± 0.2090 · 2.3544 / 2.7068 / 2.9349 |
| fine_grained_label=5 | 263 | 0.6124 ± 0.1025 · 0.5105 / 0.5731 / 0.7437 | 0.1685 ± 0.0663 · 0.0904 / 0.1889 / 0.2332 | 0.2192 ± 0.0407 · 0.1629 / 0.2316 / 0.2556 | 2.4969 ± 0.3003 · 2.0854 / 2.6507 / 2.8022 |
| tokens<=510 | 12879 | 0.5341 ± 0.1314 · 0.3405 / 0.5526 / 0.6852 | 0.2211 ± 0.0981 · 0.1198 / 0.2034 / 0.3421 | 0.2448 ± 0.0502 · 0.1861 / 0.2389 / 0.3130 | 2.6513 ± 0.2384 · 2.2969 / 2.7020 / 2.9344 |
| tokens>510 | 2404 | 0.5748 ± 0.0692 · 0.5097 / 0.5580 / 0.6901 | 0.1872 ± 0.0403 · 0.1151 / 0.1998 / 0.2259 | 0.2380 ± 0.0341 · 0.1949 / 0.2402 / 0.2843 | 2.6265 ± 0.2069 · 2.2781 / 2.6951 / 2.7997 |

## Execution and recovery

Execution e2b212e058d337c4334ac9e84ae44c0380dac93b. Sealed plan 25039c7e8771faaf324f496fb9107e8c343d4137. Plan SHA-256 90230f65ed0396eb8e6fd074ccb5b52fddcc805c61111bc54c76cd4eed5fd213.

Training including preflight charged 90181.12 / 129,600 s. Evaluation charged 888.14 / 7,200 s. 2026-12-22 unexpected shutdown (Kernel-Power 41, EventLog 6008). The frozen manifest still says running for attempt 0. The ledger marks it interrupted and charges wall time including the ~1.8 h gap to retry, not measured GPU busy time or exact outage duration. Retry 1 resumed epoch 6 / step 2154 and completed. No time subtracted or duplicate run counted.

48 early stops and three epoch caps. Nine runs missed C1 (timing of the best single epoch relative to patience). All passed C2 and C3. Sixteen fell outside the descriptive C4 step range. training_receipt.json lists these IDs, checkpoint hashes and the single retry. All 51 best checkpoints remain local. No weights or raw articles are archived here.

Rebuild this report and bilingual_summary.json from the repository root with python reports/issue-19/bilingual/summarize_bilingual.py in the locked environment. The script reads archived evidence and uses CPU statistics only.
