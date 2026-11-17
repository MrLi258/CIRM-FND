# cirm_dual_cond_v1

Issue: https://github.com/MrLi258/CIRM-FND/issues/3; task_revision: 1; parent_variant: proposed_v1; implementation_revision: 1.

Cell D uses two independent Linear(768,768) + ReLU token projections (Kaiming uniform for ReLU, zero bias). Padding is zero before and after mapping. c/u are token-count means. Five independent TextCNN experts read Hc, the 768→128→5 router reads c, and the shared 320→1 head classifies their weighted sum.

The content domain adversary has two initially identical 768→128 affines, ReLU after selection, and one shared 128→D_s output. Source training selects the affine using true y (one-hot multiplicative interaction). GRL is identity forward, −1 on representation gradients. Inference takes only hidden text and its valid mask.

Loss: mean BCE + s(t) × (0.1 mean domain-specific CE + 0.1 mean content-adversary CE). No donor sampling, alpha RNG, perturbation, second forward, route/prediction consistency, specialization, or added regularization exists in this path. A is the simplified disentangled_moe control, not historical full.

All four methods share exact untrained common initialization per language; A/C share mask and B/D share projections. Double mapping has 1,181,184 parameters versus mask 98,561 (+1,082,623); common conditional-head containers do not imply identical effective capacity. No causal/semantic expertise claim follows from architecture alone.

Execution: cirm_attempts.loader explicitly imports model.py from this variant directory; cirm_attempts.components reuses only the locked archived common/modules.py tensor components. See reports/issue-3/run_plan.json, initialization_manifest.json and each run manifest for actual execution, inputs, selected checkpoint and asset status. Exploratory single-seed evidence only; no champion promotion.

Research hypotheses and predeclared support/refutation criteria are recorded in the [frozen Issue #3 task contract](../../../reports/issue-3/task_contract.md), sections 1 and 9. Final results and mechanism conclusions remain pending completion of the fixed matrix, best-checkpoint diagnostics and unified target evaluation.
