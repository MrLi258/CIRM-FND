# MDFEND / M3FEND reference experiment

State: completed. Completed 6/6; failed 0.

Official seen-domain splits, full datasets, seeds 2021/2022/2023. Models use known domain IDs; M3FEND additionally uses the original 222-dimensional features. Do not compare these results directly with the leave-one-domain-out leaderboard.

| Model | Dataset | Seed | Status | Test Macro-F1 (%) |
|---|---|---:|---|---:|
| MDFEND | weibo21 | 2021 | completed | 91.30 |
| MDFEND | weibo21 | 2022 | completed | 89.50 |
| MDFEND | weibo21 | 2023 | completed | 90.76 |
| M3FEND | en3 | 2021 | completed | 83.08 |
| M3FEND | en3 | 2022 | completed | 85.14 |
| M3FEND | en3 | 2023 | completed | 82.96 |

MDFEND: Macro-F1 90.52 ± 0.92% (3 seeds).

M3FEND: Macro-F1 83.72 ± 1.22% (3 seeds).

Runtime and checkpoints: `C:\Users\ljt\AppData\Local\FNDReference\20261112`.
Restart `START_REFERENCE_FULL.cmd` to skip completed jobs and resume saved work.
The original cache tolerance and checkpoint reload checks are retained.
These are local reference runs, without a paper-result reproduction claim.
