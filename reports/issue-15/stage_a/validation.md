# Issue 15 r1 · source-only gates, 2026-12-21

The first full python -B -m pytest -q --tb=short invocation had 153 passes and 7 failures.
The eight new gates passed. The final focused run of tests/test_issue15.py plus
tests/test_issue10_stage2b.py passed 20/20. The two archive import collisions
(common.io in Issue 6) cleared with tests/test_issue6_post_eval.py in its own process (3/3).
Four old path-dependent tests passed individually with the data roots in
common.data, scripts.run_suite and issue10.stage2c_runner.stage2c_roots
redirected in memory to the read-only asset root. These were queue scope, CIRM
campaign count, training seed isolation and target denial/seed invariance.
The unrelated test_multistage.py MERMAID merge test still lacks
third_party/MERMAID/utils/merging.py in this checkout. No dependencies changed.
No real target inference or target records were used. Synthetic tests only cover
the evaluator's locking and paired statistics, not an end-to-end target pass.

The historical Stage 2B plan hash, G1 configs, source identities, training
dependency hashes, encoder assets, completed manifests, zero drift and reload
markers were checked for all nine folds. Historical prediction identity and
sample pairing checks are deferred to the explicit evaluation phase.
See preflight.json for two updates per cell, all from fresh initializations
on the first two natural source batches, with the epoch-2 regularizer enabled
and unit LR multiplier for smoke. Each cell used the same 1,966,080 active
FFN LoRA coefficients per token. A0 has 7,840,523 trainable parameters compared
with 9,929,499 in A1–A3, of which 122,896 are router parameters in each MoE.
Top-2 describes nonzero gates. Dense expert tensor contractions still compute
all experts. Two steps cannot estimate steady throughput or maximum memory.
No smoke checkpoint is an input to the queue. Only one matched recipe was in scope.

Run the visible launcher scripts/start_issue15_from_explorer.ps1 once only.
After a separate user wake-up and verification of completion/ownership/budgets,
the manual evaluator entry is python -B -m issue15.eval_stage_a --after-user-resume.
An interrupted one-shot evaluation requires evidence review before any further action.
FineFake intake uses python -B -m issue15.finefake_intake, then --trusted-sha256
only for a trusted pickle. The six topic holdouts are for intake, with no training
or label-semantics assumption.
