# DEAR-paper-reimplementation

Sources: TACL 2025 pp.345–348, equations (1–11); author commit dce8ec832c86076aec67b3f4dc60ea0dfa21cb77, model.py.

Paper branch: local token projection and trainable CLS pooler; global-to-local and local-to-local scaled dot-product attention with padding masks; mean-over-feature softmax attentive aggregation of three views (eq.1–3). One attention head is an explicit controlled choice. Sum over valid queries replaces the public file's hard-coded 512 repeated queries. All newly trained projections/pooler live in the downstream checkpoint.

Two generators (128→128 ReLU), authenticity 128→64→2 discriminator and event 128→64→Ds discriminator. Stage one retains all four cross-perturbation predictions and losses (5,7,8). AdaIN argument order follows printed equations (4,6): AdaIN(e',c) and AdaIN(c',e), uniform per-sample interpolation. This differs from the commented helper call in public code. Stage two fixes discriminators and semantic encoder/projections and updates only the two generators with correct-label retention plus opposite-discriminator uniformly sampled random-label CE (9–11), lambda1=.4 and lambda2=.6 (paper p351). The paper does not specify all optimizer details; fixed defaults are adaptation choices, not a claimed original reproduction.

Public Gaussian variant retains Gaussian cross-noise scaled by opposite branch batch standard deviation. It shares the complete two-phase trainer; the public repository itself does not supply the trainer. Named separately and excluded as an additional main-table row.

Frozen-token cache contract: the reimplementation consumes only final token H and CLS=H[:,0], with all newly trainable transformations downstream. Frozen encoder eval/no_grad therefore permits deterministic token caching without cutting any trainable gradient. Cache is not enabled for encoder finetuning. Cache rounding and output agreement must be validated before smoke acceptance. Original 512-token/BERT-finetuned experiments replaced by shared 128-token frozen HFL encoder and topic domains: encoder-controlled paper mechanism adaptation, not original event-data reproduction.
