# Issue #3 mechanism review

This attempt is exploratory, single seed, and does not promote the default model.
Source-selected best checkpoints and fixed threshold 0.5 are the only allowed result source.

| Dataset / target | Screen | Reason |
|---|---|---|
| en3 / covid | inconclusive | missing source-selected best evaluation |
| weibo21 / disasters | inconclusive | missing source-selected best evaluation |

Full per-class domain probes and all representations are in probe_results.csv and per-run probe_results.json.
B−A, C−A, D−B, D−C and D−B−C+A are reported per fold in four_cell_contrasts.csv. Missing cells remain unavailable.

Independent dual maps add 1,082,623 parameters over the mask. Performance alone cannot identify disentanglement.
Source validation also selected CIRM weights; it is mechanism diagnosis, not independent confirmation.
Conditional probe summaries weight y=0/y=1 equally only when both are evaluable. Low probe scores do not prove independence.
Expert oracle analysis uses true labels and is not a deployable router. Routing balance does not establish semantic expertise.
No cross-seed standard deviation, significance claim, combined Chinese/English improvement, or causal conclusion is inferred.

No source-selected trained best checkpoint has been evaluated in this snapshot. No real probe fit or mechanism/performance evidence is claimed.
Empty probe/expert CSV tables are schemas only; the eight not-run records are not experiment results.
