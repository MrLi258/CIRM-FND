# CIRM-FND known-domain experiment

State: completed. 6/6 complete; 0 failed.

Same fixed known-domain splits and training settings as the nine text-only baselines.
Frozen encoders, 170 tokens, balanced batch 32, AdamW 3e-4, 20 epochs max, patience 5, three seeds. CIRM-FND uses its full objective; domain labels are training supervision and are not inputs at inference.

| Dataset | Seed | Status | Accuracy (%) | Macro-F1 (%) |
|---|---:|---|---:|---:|
| weibo21 | 2021 | completed | 90.05 | 90.05 |
| weibo21 | 2022 | completed | 89.84 | 89.82 |
| weibo21 | 2023 | completed | 89.67 | 89.67 |
| en3 | 2021 | completed | 87.72 | 81.95 |
| en3 | 2022 | completed | 89.30 | 84.26 |
| en3 | 2023 | completed | 88.32 | 83.22 |

weibo21: accuracy 89.85%, Macro-F1 89.85 ± 0.19%; vs strongest text-only baseline textcnn: -1.09 percentage points.

en3: accuracy 88.44%, Macro-F1 83.14 ± 1.16%; vs strongest text-only baseline plain_moe: +0.11 percentage points.

The combined JSON includes all baseline rows and both CIRM-FND protocols. Native MDFEND/M3FEND have different input contracts.
Resume with START_CIRM_SEEN.cmd. Checkpoints and logs are retained.
