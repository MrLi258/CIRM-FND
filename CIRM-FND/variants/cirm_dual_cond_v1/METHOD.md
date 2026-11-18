# cirm_dual_cond_v1

Issue: https://github.com/MrLi258/CIRM-FND/issues/3; task_revision: 1; parent_variant: proposed_v1; implementation_revision: 1.

Cell D uses two independent Linear(768,768) + ReLU token projections (Kaiming uniform for ReLU, zero bias). Padding is zero before and after mapping. c/u are token-count means. Five independent TextCNN experts read Hc, the 768→128→5 router reads c, and the shared 320→1 head classifies their weighted sum.

The content domain adversary has two initially identical 768→128 affines, ReLU after selection, and one shared 128→D_s output. Source training selects the affine using true y (one-hot multiplicative interaction). GRL is identity forward, −1 on representation gradients. Inference takes only hidden text and its valid mask.

Loss: mean BCE + s(t) × (0.1 mean domain-specific CE + 0.1 mean content-adversary CE). No donor sampling, alpha RNG, perturbation, second forward, route/prediction consistency, specialization, or added regularization exists in this path. A is the simplified disentangled_moe control, not historical full.

All four methods share exact untrained common initialization per language; A/C share mask and B/D share projections. Double mapping has 1,181,184 parameters versus mask 98,561 (+1,082,623); common conditional-head containers do not imply identical effective capacity. No causal/semantic expertise claim follows from architecture alone.

Execution: cirm_attempts.loader explicitly imports model.py from this variant directory; cirm_attempts.components reuses only the locked archived common/modules.py tensor components. See reports/issue-3/run_plan.json, initialization_manifest.json and each run manifest for actual execution, inputs, selected checkpoint and asset status. Exploratory single-seed evidence only; no champion promotion.

Research hypotheses and predeclared support/refutation criteria are recorded in the [frozen Issue #3 task contract](../../../reports/issue-3/task_contract.md), sections 1 and 9.

Implementation and execution: both fixed folds completed training, selected-best diagnostics and the unified target evaluation with zero formal retries. The historical CPU checks and real-data smoke remain separate evidence; this documentation closeout did not rerun them. Source, diagnostic and target artifact audits passed. Implementation completion is separate from the scientific conclusion below.

Archive identity: implementation snapshot `24a074827142b07f5736f021a8289a01406a12d6`, tag `arch/cirm_dual_cond_v1-r1` (unchanged); formal execution `c6a344cc3f5f31b8232d6f1c739df8b1568a2fe0`. Actual imports, dependencies, configuration and checkpoint identities are recorded in the [Weibo21 manifest](../../../reports/issue-3/issue-3_weibo21_disasters_D_s2021_r01/run_manifest.json) and [En3 manifest](../../../reports/issue-3/issue-3_en3_covid_D_s2021_r01/run_manifest.json). Both source-selected best weights are retained locally, not backed up; see [asset status](../../../reports/issue-3/asset_status.json).

Scientific observation: The predeclared D-versus-A screen is not_supported on Weibo21/disasters and exploratory_support on En3/covid (e_concat and z, compatible fixed MLP challenge, task retained). D is below B on Chinese target Macro-F1; its English target point estimate is highest within this four-cell single-seed comparison. This is exploratory evidence, not causal identification or confirmation across seeds.

Diagnostic coverage: 444 probe slots across the full attempt returned status ok (408 linear, 36 MLP); 59 Chinese linear probes reached their fixed iteration cap with warnings. These are existing fitted slots, not extra fits, and status ok does not certify convergence to an optimum. Warnings and the single-seed, capacity, source-selection and numerical-trajectory limits remain part of interpretation. No automatic refit, default promotion or PR merge follows.

Results and explanation: [paired results](../../../reports/issue-3/paired_results.csv), [mechanism screen](../../../reports/issue-3/mechanism_screen.json), [mechanism result analysis](../../../reports/issue-3/mechanism_result_analysis.md), and the [execution response](../../../docs/research_handoff/rounds/20261117_issue-3_dual_conditional/response.md). Full scientific scores remain in the saved reports; final delivery identity is recorded after remote readback, separately from the execution commit.
