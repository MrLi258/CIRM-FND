# Frozen experiment design

All rows fixed before any target score. No hyperparameter search (budget=0).

## Variants

| Variant | Specific | Adversarial | Route JS | Prediction JS | Specialization | Unmasked experts | Unmasked router |
|---|---:|---:|---:|---:|---:|---|---|
| full | 0.1 | 0.1 | 1.0 | 1.0 | 0.01 | False | False |
| disentangled_moe | 0.1 | 0.1 | 0.0 | 0.0 | 0.0 | False | False |
| prediction_consistency | 0.1 | 0.1 | 0.0 | 1.0 | 0.0 | False | False |
| routing_consistency | 0.1 | 0.1 | 1.0 | 1.0 | 0.0 | False | False |
| no_domain_adversary | 0.1 | 0.0 | 1.0 | 1.0 | 0.01 | False | False |
| no_domain_supervision | 0.0 | 0.0 | 1.0 | 1.0 | 0.01 | False | False |
| route_only_consistency | 0.1 | 0.1 | 1.0 | 0.0 | 0.01 | False | False |
| no_specialization | 0.1 | 0.1 | 1.0 | 1.0 | 0.0 | False | False |
| unmasked_expert_input | 0.1 | 0.1 | 1.0 | 1.0 | 0.01 | True | False |
| unmasked_router_input | 0.1 | 0.1 | 1.0 | 1.0 | 0.01 | False | True |
| plain_moe | 0.1 | 0.1 | 1.0 | 1.0 | 0.01 | False | False |

PlainMoE has no mask or auxiliary domain/counterfactual objectives. Its inherited auxiliary-weight fields shown above are not consumed by the PlainMoE loss; this configuration trains with classification BCE only. Full Weibo21 runs are reused as full ablation results. Post-run documentation correction: routing_consistency and no_specialization have identical effective configurations and account for 27 duplicate pairs; these are aliases, not independent scientific evidence. No frozen configuration was changed. See QUEUE_CONTENTS_AUDIT.md.

## Outer folds

| Dataset | Target | Source train | Source val | Target test | Steps/epoch | Maximum steps |
|---|---|---:|---:|---:|---:|---:|
| weibo21 | disasters | 6372 | 1592 | 749 | 200 | 4000 |
| weibo21 | education | 6592 | 1648 | 473 | 206 | 4120 |
| weibo21 | entertainment | 5862 | 1465 | 1386 | 184 | 3680 |
| weibo21 | finance | 5955 | 1488 | 1270 | 187 | 3740 |
| weibo21 | health | 6207 | 1551 | 955 | 194 | 3880 |
| weibo21 | military | 6716 | 1678 | 319 | 210 | 4200 |
| weibo21 | politics | 6334 | 1583 | 796 | 198 | 3960 |
| weibo21 | science | 6791 | 1697 | 225 | 213 | 4260 |
| weibo21 | society | 4939 | 1234 | 2540 | 155 | 3100 |
| en3 | covid | 16298 | 4075 | 5968 | 510 | 10200 |
| en3 | gossipcop | 5267 | 1318 | 19756 | 165 | 3300 |
| en3 | politifact | 20579 | 5145 | 617 | 644 | 12880 |

Data IDs/counts are protocol metadata, not model target scores. Dataset split/group overlap audit passed. The target split is read by the final evaluator only after source selection and independent reload.

## Cost and retention

Existing project: 19.88 GiB; disk free: 83.46 GiB. Final retained checkpoint cost depends on measured lossless compression; every completed run verifies per-file SHA256 and ZIP CRC. Next-job guards preserve 0.5 GiB growth reserve below the 60 GiB project limit and above the 25 GiB disk free floor. Historical datasets, models, installation caches and runs are preserved. If the measured size reaches a guard, remaining jobs are honestly blocked and the report includes the reason.

Execution and final report are independent local Python processes launched from the visible PowerShell queue. Training model files remain byte-identical to the committed and validated revision.
