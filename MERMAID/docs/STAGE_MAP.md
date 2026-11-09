# MERMAID-encoder-controlled, zero-shot

Paper: https://link.springer.com/article/10.1007/s10994-025-06827-9 ; author commit 575a7d4f0bb079904cbdd21acf722a15d0d0126f.

1. Stratify each source_train domain into disjoint base/adapt halves (replaces hard-coded 150 per class; no source_val/target rows).
2. Train each domain's 768→256→128→1 expert with ReLU/dropout .2, class-weighted BCE and L1=1e-5 (paper eq.1). Encoder is shared frozen mean token H; this replaces unspecified precomputed 1024-d DeBERTa assets.
3. Start each ordered source→destination adaptation from its saved base expert, train on destination adapt subset. Save IDs, parent and destination.
4. For destination j merge base_j with all i→j adaptations using author's get_models TIES task-vector routine, K=35%, dis-mean, lambda=1. No target-trained ancestors.
5. Freeze merged experts. Gate pre-network 768→1024→1024→64, domain and gate heads follow author dense MoE. Domain pretraining uses CE minus .1 confidence regularizer (paper eq.2).
6. Train gate joint BCE + L1(1e-5) + .5 expert selection loss + .1 domain CE (eq.3–7). Main inference is a convex probability mixture, represented as stable logits for common evaluation. Expert dropout disabled while frozen.

Source-only parameter choices are fixed for engineering validation; no target feedback, few-shot examples or original-paper result claims. Smoke performs 3 optimizer steps in every trainable phase, with separate 3-step resource probes. Formal configuration allocates 20 epochs per phase; budgets and stage-specific sampling remain visible. Resume checkpoints contain completed phases, optimizer, RNG and expert ancestry assets. The stage implementation is shared only at logging/checkpoint lifecycle, not reduced to ordinary MoE training.
