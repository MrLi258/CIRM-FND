# Issue 10 · Stage 2C · G1 confirmation

Weibo21 measures seed stability after target-informed selection of G1. En-3 tests the fixed G1 recipe at one seed. Prior methods have already used these domains. No promotion or independent external replication is implied.

We reuse nine Stage 2B runs at seed 2021. The 21 new claims all follow the shared source lock `0d2247402b993dcd293957963be52edc47abff4f28bc6b35e46528d88a600637`. Across 30 G1 runs, positive source-only temperature scaling changed 0 predictions. Raw threshold = 0.5. ECE uses ten equal-width bins.

## Weibo21 · nine folds per seed

Entries are percentages. Weighted means weight each fold metric by its target size. SD is the sample standard deviation over three independently trained seeds with a fixed split.

| Single model | Accuracy | Macro-F1 | AUROC | Raw ECE | ECE@T_src |
|---|---:|---:|---:|---:|---:|
| domain_equal · 2021 | 87.526 | 86.198 | 92.622 | 11.082 | 6.746 |
| domain_equal · 2022 | 86.190 | 84.778 | 92.352 | 12.423 | 7.218 |
| domain_equal · 2023 | 87.142 | 85.679 | 92.879 | 11.375 | 6.513 |
| **domain_equal · mean ± SD** | 86.952 ± 0.688 | 85.552 ± 0.718 | 92.618 ± 0.263 | 11.626 ± 0.705 | 6.826 ± 0.359 |
| sample_weighted · 2021 | 87.433 | 86.084 | 92.568 | 10.907 | 6.599 |
| sample_weighted · 2022 | 86.859 | 85.532 | 92.717 | 11.691 | 6.336 |
| sample_weighted · 2023 | 87.547 | 86.137 | 93.190 | 10.942 | 5.926 |
| **sample_weighted · mean ± SD** | 87.280 ± 0.369 | 85.918 ± 0.335 | 92.825 ± 0.324 | 11.180 ± 0.443 | 6.287 ± 0.339 |

## Probability ensemble reference

Three raw probabilities averaged per item. No temperature was fitted for this ensemble.

| Ensemble | Accuracy | Macro-F1 | AUROC | Raw ECE | ECE@T_src |
|---|---:|---:|---:|---:|---:|
| domain_equal | 87.416 | 86.038 | 93.800 | — | — |
| sample_weighted | 87.811 | 86.470 | 93.993 | — | — |

## Paired Weibo21 differences

G1 minus each 2021 baseline in domain-equal Macro-F1 points. 20,000 paired within-fold row draws use seed 20211219 and preserve cross-seed pairing. Percentile intervals and centered two-sided p-values condition on these folds and fits. The exact two-sided sign-flip test flips fold differences over all 512 sign patterns. Unadjusted exploratory comparisons. Training budgets and frozen versus fine-tuned text representations differ across historical methods.

| G1 estimate | Baseline | Δ pp | 95% CI pp | Bootstrap p | Exact sign-flip p |
|---|---|---:|---:|---:|---:|
| single_model_seed_mean | frozen_cirm_fnd | +2.984 | [+2.103, +3.889] | 0.00005 | 0.00781 |
| probability_ensemble | frozen_cirm_fnd | +3.470 | [+2.496, +4.463] | 0.00005 | 0.01172 |
| single_model_seed_mean | ft_cirm_fnd | +1.661 | [+0.896, +2.455] | 0.00005 | 0.04688 |
| probability_ensemble | ft_cirm_fnd | +2.147 | [+1.291, +3.031] | 0.00005 | 0.01953 |
| single_model_seed_mean | ft_erm | +1.035 | [+0.234, +1.844] | 0.01195 | 0.13281 |
| probability_ensemble | ft_erm | +1.521 | [+0.637, +2.413] | 0.00070 | 0.07422 |
| single_model_seed_mean | ft_plain_moe | +0.356 | [-0.352, +1.060] | 0.32623 | 0.33984 |
| probability_ensemble | ft_plain_moe | +0.842 | [+0.071, +1.619] | 0.03235 | 0.11328 |
| single_model_seed_mean | Final | +1.919 | [+1.121, +2.725] | 0.00005 | 0.02344 |
| probability_ensemble | Final | +2.406 | [+1.499, +3.322] | 0.00005 | 0.01562 |
| single_model_seed_mean | G2 | +0.125 | [-0.504, +0.755] | 0.69212 | 0.69141 |
| probability_ensemble | G2 | +0.611 | [-0.066, +1.305] | 0.08160 | 0.15625 |

Available Weibo21 fold and seed pairs total 9/27 for ft_erm and 10/27 for ft_cirm_fnd. Neither supports a matched three-seed comparison.

## En-3 · seed 2021

Each method uses its own saved source validation logits to fit T_src. The historical ft_erm record lacks PolitiFact. Dashes indicate unavailable results.

| Fold / method | Accuracy | Macro-F1 | AUROC | Raw ECE | ECE@T_src |
|---|---:|---:|---:|---:|---:|
| gossipcop · G1 | 39.472 | 39.470 | 62.012 | 54.915 | 51.554 |
| gossipcop · frozen_cirm_fnd | 35.802 | 35.690 | 68.525 | 57.554 | 53.850 |
| gossipcop · ft_cirm_fnd | 28.498 | 27.002 | 57.338 | 65.835 | 60.636 |
| gossipcop · ft_erm | 35.655 | 35.499 | 65.019 | 59.864 | 57.178 |
| gossipcop · Final | 28.968 | 27.658 | 68.251 | 61.159 | 61.027 |
| gossipcop · S0_plain | 54.414 | 51.286 | 62.122 | 37.273 | 33.953 |
| covid · G1 | 85.891 | 76.099 | 81.689 | 8.772 | 5.821 |
| covid · frozen_cirm_fnd | 84.886 | 75.146 | 80.252 | 6.010 | 6.530 |
| covid · ft_cirm_fnd | 73.174 | 65.256 | 76.077 | 18.154 | 17.093 |
| covid · ft_erm | 81.468 | 70.413 | 79.768 | 12.827 | 9.532 |
| covid · Final | 81.987 | 74.103 | 82.311 | 13.273 | 14.225 |
| covid · S0_plain | 83.060 | 73.562 | 80.478 | 12.265 | 10.981 |
| politifact · G1 | 54.133 | 50.554 | 59.082 | 31.606 | 29.748 |
| politifact · frozen_cirm_fnd | 54.781 | 52.472 | 57.067 | 34.171 | 23.895 |
| politifact · ft_cirm_fnd | 51.216 | 45.228 | 52.900 | 39.909 | 35.412 |
| politifact · ft_erm | — | — | — | — | — |
| politifact · Final | 58.509 | 57.627 | 65.992 | 15.016 | 14.788 |
| politifact · S0_plain | 51.702 | 46.583 | 54.530 | 38.205 | 34.723 |
| domain_equal · G1 | 59.832 | 55.374 | 67.595 | 31.764 | 29.041 |
| domain_equal · frozen_cirm_fnd | 58.490 | 54.436 | 68.615 | 32.578 | 28.092 |
| domain_equal · ft_cirm_fnd | 50.962 | 45.829 | 62.105 | 41.299 | 37.714 |
| domain_equal · ft_erm | — | — | — | — | — |
| domain_equal · Final | 56.488 | 53.129 | 72.185 | 29.816 | 30.013 |
| domain_equal · S0_plain | 63.058 | 57.144 | 65.710 | 29.248 | 26.552 |
| sample_weighted · G1 | 50.332 | 48.029 | 66.402 | 43.915 | 40.682 |
| sample_weighted · frozen_cirm_fnd | 47.367 | 45.022 | 70.913 | 45.328 | 42.427 |
| sample_weighted · ft_cirm_fnd | 39.152 | 36.096 | 61.480 | 54.425 | 50.180 |
| sample_weighted · ft_erm | — | — | — | — | — |
| sample_weighted · Final | 41.673 | 38.883 | 71.384 | 49.229 | 49.340 |
| sample_weighted · S0_plain | 60.841 | 56.223 | 66.103 | 31.629 | 28.766 |

## Mechanism checks

Anchor gains subtract the same model with adapters disabled. Entropy averages target module gate distributions in nats using rounded archived gates. Share is the largest target expert share across modules and folds. CF rates and route JS average source validation mask-hit diagnostics. Balanced routing alone cannot establish specialization.

| Group | Runs | F1 gain pp | AUROC gain pp | Entropy | Peak share | Min effective experts | CF flips | CF JS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| weibo21_2021 | 9 | +9.897 | +4.175 | 1.3706 | 46.23% | 3.519 | 1.49% | 0.000127 |
| weibo21_2022 | 9 | +10.495 | +4.928 | 1.3718 | 44.92% | 3.634 | 1.67% | 0.000128 |
| weibo21_2023 | 9 | +12.858 | +4.829 | 1.3686 | 41.86% | 3.338 | 1.85% | 0.000121 |
| en3_2021 | 3 | +9.525 | +3.927 | 1.3263 | 56.17% | 3.083 | 0.90% | 0.000061 |
| weibo21_all | 27 | +11.084 | +4.644 | 1.3703 | 46.23% | 3.338 | 1.67% | 0.000125 |

All 30 manifests have base_encoder_max_delta, emb_delta and reload_max_abs_logit_diff equal to 0.0.

## G1 run inventory

Selected epochs follow source validation ranking. Run IDs resolve to sibling stage2b or stage2c directories.

| Run / n / epochs / T_src | Accuracy | Macro-F1 | AUROC | Raw ECE | ECE@T_src |
|---|---:|---:|---:|---:|---:|
| `issue-10_s2b_weibo21_disasters_G1_s2021_r01` / 749 / [7, 13, 11] / 1.8696 | 87.049 | 83.484 | 91.297 | 11.960 | 9.243 |
| `issue-10_s2b_weibo21_finance_G1_s2021_r01` / 1270 / [3, 4, 8, 7, 5] / 1.4203 | 90.472 | 88.016 | 95.686 | 6.201 | 4.887 |
| `issue-10_s2b_weibo21_entertainment_G1_s2021_r01` / 1386 / [9, 14, 10] / 1.7701 | 86.436 | 83.204 | 91.108 | 11.778 | 6.925 |
| `issue-10_s2b_weibo21_education_G1_s2021_r01` / 473 / [14, 17, 16] / 1.9487 | 84.989 | 84.833 | 93.436 | 13.693 | 7.921 |
| `issue-10_s2b_weibo21_health_G1_s2021_r01` / 955 / [14, 12, 18] / 1.7588 | 83.665 | 83.635 | 88.310 | 15.171 | 10.498 |
| `issue-10_s2b_weibo21_military_G1_s2021_r01` / 319 / [11] / 1.8698 | 89.028 | 87.885 | 92.945 | 10.450 | 5.389 |
| `issue-10_s2b_weibo21_politics_G1_s2021_r01` / 796 / [12] / 1.8226 | 86.307 | 85.752 | 94.120 | 12.159 | 7.135 |
| `issue-10_s2b_weibo21_science_G1_s2021_r01` / 225 / [18, 20, 22, 17, 16] / 1.8337 | 91.556 | 90.909 | 93.714 | 8.054 | 3.683 |
| `issue-10_s2b_weibo21_society_G1_s2021_r01` / 2540 / [10] / 1.8391 | 88.228 | 88.061 | 92.985 | 10.271 | 5.028 |
| `issue-10_s2c_weibo21_disasters_G1_s2022_r01` / 749 / [9, 8, 14] / 1.7824 | 87.583 | 83.960 | 92.250 | 11.313 | 6.906 |
| `issue-10_s2c_weibo21_finance_G1_s2022_r01` / 1270 / [12] / 1.7868 | 88.425 | 85.569 | 92.453 | 10.006 | 5.211 |
| `issue-10_s2c_weibo21_entertainment_G1_s2022_r01` / 1386 / [11] / 1.8019 | 85.137 | 82.454 | 91.624 | 13.249 | 7.976 |
| `issue-10_s2c_weibo21_education_G1_s2022_r01` / 473 / [13, 14, 8] / 1.8474 | 83.298 | 83.094 | 92.778 | 15.069 | 9.682 |
| `issue-10_s2c_weibo21_health_G1_s2022_r01` / 955 / [12] / 1.7794 | 83.455 | 83.383 | 89.586 | 15.622 | 10.632 |
| `issue-10_s2c_weibo21_military_G1_s2022_r01` / 319 / [20] / 1.8924 | 83.386 | 82.083 | 89.139 | 15.482 | 9.682 |
| `issue-10_s2c_weibo21_politics_G1_s2022_r01` / 796 / [10] / 1.8970 | 87.563 | 86.836 | 93.788 | 10.822 | 4.867 |
| `issue-10_s2c_weibo21_science_G1_s2022_r01` / 225 / [8, 14, 9, 11, 13] / 1.7136 | 88.000 | 86.794 | 94.882 | 10.668 | 6.375 |
| `issue-10_s2c_weibo21_society_G1_s2022_r01` / 2540 / [13] / 1.9484 | 88.858 | 88.830 | 94.671 | 9.573 | 3.633 |
| `issue-10_s2c_weibo21_disasters_G1_s2023_r01` / 749 / [12, 11, 9, 14, 10] / 1.8538 | 86.382 | 82.660 | 91.551 | 12.659 | 8.683 |
| `issue-10_s2c_weibo21_finance_G1_s2023_r01` / 1270 / [19] / 1.7571 | 89.134 | 86.143 | 94.363 | 9.913 | 5.470 |
| `issue-10_s2c_weibo21_entertainment_G1_s2023_r01` / 1386 / [7] / 1.7226 | 87.590 | 84.560 | 92.742 | 10.300 | 5.717 |
| `issue-10_s2c_weibo21_education_G1_s2023_r01` / 473 / [8, 14, 12, 13, 7] / 1.8647 | 84.144 | 83.950 | 93.599 | 14.025 | 8.426 |
| `issue-10_s2c_weibo21_health_G1_s2023_r01` / 955 / [13, 19, 18, 17, 9] / 1.7817 | 85.759 | 85.755 | 90.767 | 12.642 | 7.791 |
| `issue-10_s2c_weibo21_military_G1_s2023_r01` / 319 / [10, 12, 5, 9, 8] / 1.7788 | 86.520 | 85.239 | 91.922 | 12.572 | 7.152 |
| `issue-10_s2c_weibo21_politics_G1_s2023_r01` / 796 / [5, 8, 10] / 1.6525 | 87.437 | 86.661 | 93.158 | 10.674 | 6.264 |
| `issue-10_s2c_weibo21_science_G1_s2023_r01` / 225 / [11] / 1.8357 | 88.889 | 87.772 | 93.504 | 9.493 | 5.001 |
| `issue-10_s2c_weibo21_society_G1_s2023_r01` / 2540 / [23, 18, 17, 21, 14] / 1.9610 | 88.425 | 88.374 | 94.306 | 10.095 | 4.112 |
| `issue-10_s2c_en3_gossipcop_G1_s2021_r01` / 19756 / [5, 6, 9] / 1.4203 | 39.472 | 39.470 | 62.012 | 54.915 | 51.554 |
| `issue-10_s2c_en3_covid_G1_s2021_r01` / 5968 / [7] / 1.3067 | 85.891 | 76.099 | 81.689 | 8.772 | 5.821 |
| `issue-10_s2c_en3_politifact_G1_s2021_r01` / 617 / [11] / 1.1601 | 54.133 | 50.554 | 59.082 | 31.606 | 29.748 |
