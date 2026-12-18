# Issue 10 revision 4, Stage 2 Phase A

User selected option A on 2026-12-18. Computational AI exploratory run, seed 2021 only, nine Weibo21 and three En-3 held-out domains. Previously examined targets remain exploratory. No champion change. Parent cirm_v2_causal_ortho_v1 with frozen pretrained weights and Stage 1 anchored attention. This combination cannot isolate component effects.

Frozen embeddings and encoder, layers 4 through 11 receive rank 8 QKVO adapters and rank 12 FFN domain-agnostic reasoning experts (four, top two). Adapter bypass probability 0.10 per training bucket, relative output drift weight 0.01, source-only precision masking in quarter-batch second view, R-Drop, classifier orthogonality 0.5 after epoch one. No mixup, parity penalty or L2-SP. Independent windows, BF16 autocast, source-only validation including top-three soup comparison. Fixed 0.5 threshold for later target evaluation.

Initial 6144-token preflight at c29b886 stopped during English probe after observing 15943 MiB total device use. Charged 130 seconds including overhead. Second probe 142feaa stopped at English GBK output encoding error, charged another 100 seconds. Revised execution 46efe8fde77811aa95ccb20a5be15ab3c68c4cb5 uses UTF-8 and 4096/2048 tokens, logical batch 128/32, Chinese six epochs maximum, English five epochs up to 72 sampled updates each. These are budget-limited comparisons. See reports/issue-10/stage2a/run_plan.json for exact run IDs and hashes. Total cap 14400 seconds including probes. Stop on budget, retain partial evidence. No target evaluation before user resumes.

