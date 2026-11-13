# Seen and unseen domain baseline experiments

State: completed. New runs: 90/90 complete; 0 failed.

Seen: fixed original known-domain split. Unseen: leave-one-domain-out. Scores are percentages. Seen is pooled test score averaged over seeds; unseen weights domains equally. Different split and preprocessing settings mean the seen-to-unseen difference is descriptive.

MDFEND and M3FEND use source-mean domain embedding in unseen inference; M3FEND keeps the real 222 auxiliary inputs on En-3. Adapted results are labeled and do not imply equal inputs.

| Dataset | Model | Protocol | Runs | Accuracy | Macro-F1 | Origin |
|---|---|---|---:|---:|---:|---|
| weibo21 | erm | seen | 3/3 | 82.33 | 82.32 | new |
| weibo21 | erm | unseen | 27/27 | 78.38 | 76.45 | reused |
| weibo21 | groupdro | seen | 3/3 | 82.39 | 82.38 | new |
| weibo21 | groupdro | unseen | 27/27 | 77.88 | 75.87 | reused |
| weibo21 | textcnn | seen | 3/3 | 90.95 | 90.94 | new |
| weibo21 | textcnn | unseen | 27/27 | 83.19 | 81.34 | reused |
| weibo21 | bigru | seen | 3/3 | 90.11 | 90.09 | new |
| weibo21 | bigru | unseen | 27/27 | 82.79 | 81.02 | reused |
| weibo21 | plain_moe | seen | 3/3 | 90.55 | 90.54 | new |
| weibo21 | plain_moe | unseen | 27/27 | 83.65 | 81.78 | reused |
| weibo21 | eann_text | seen | 3/3 | 90.09 | 90.09 | new |
| weibo21 | eann_text | unseen | 27/27 | 82.35 | 80.74 | reused |
| weibo21 | vrex | seen | 3/3 | 82.62 | 82.61 | new |
| weibo21 | vrex | unseen | 27/27 | 78.74 | 76.77 | reused |
| weibo21 | dear | seen | 3/3 | 88.11 | 88.10 | new |
| weibo21 | dear | unseen | 27/27 | 80.06 | 78.14 | reused |
| weibo21 | mermaid | seen | 3/3 | 84.74 | 84.73 | new |
| weibo21 | mermaid | unseen | 27/27 | 74.42 | 72.22 | reused |
| weibo21 | mdfend | seen | 3/3 | 90.53 | 90.52 | reused_native |
| weibo21 | mdfend | unseen | 27/27 | 82.86 | 80.92 | new_adapted |
| en3 | erm | seen | 3/3 | 82.28 | 73.27 | new |
| en3 | erm | unseen | 9/9 | 56.56 | 53.56 | reused |
| en3 | groupdro | seen | 3/3 | 82.89 | 70.92 | new |
| en3 | groupdro | unseen | 9/9 | 56.90 | 50.56 | reused |
| en3 | textcnn | seen | 3/3 | 88.30 | 82.82 | new |
| en3 | textcnn | unseen | 9/9 | 55.76 | 51.14 | reused |
| en3 | bigru | seen | 3/3 | 87.22 | 81.60 | new |
| en3 | bigru | unseen | 9/9 | 54.13 | 48.79 | reused |
| en3 | plain_moe | seen | 3/3 | 88.50 | 83.03 | new |
| en3 | plain_moe | unseen | 9/9 | 57.20 | 53.00 | reused |
| en3 | eann_text | seen | 3/3 | 86.89 | 81.64 | new |
| en3 | eann_text | unseen | 9/9 | 57.55 | 53.31 | reused |
| en3 | vrex | seen | 3/3 | 83.00 | 73.83 | new |
| en3 | vrex | unseen | 9/9 | 56.75 | 53.72 | reused |
| en3 | dear | seen | 3/3 | 88.17 | 82.00 | new |
| en3 | dear | unseen | 9/9 | 55.84 | 51.16 | reused |
| en3 | mermaid | seen | 3/3 | 64.05 | 62.02 | new |
| en3 | mermaid | unseen | 9/9 | 50.18 | 44.25 | reused |
| en3 | m3fend | seen | 3/3 | 88.87 | 83.72 | reused_native |
| en3 | m3fend | unseen | 9/9 | 55.66 | 48.12 | new_adapted |

Runtime: `C:\Users\ljt\AppData\Local\FNDDualDomain\20261112`. Resume via `START_DUAL_DOMAIN.cmd`.
