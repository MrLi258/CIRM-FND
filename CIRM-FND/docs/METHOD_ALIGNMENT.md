# Method alignment — PDF preserved

Read all 9 pages and visually inspected formula pages 3, 5, 6. Original SHA-256 in reports/original_files.json.

| PDF | Implementation | Impact / explicit convention |
|---|---|---|
| p3 (2) | AutoModel H, padding zeroed | HFL Chinese RoBERTa weights use BERT config; no architecture substitution by name |
| p3 (3–5) | Tanh scalar mask; complementary Hc/Hs; valid-length denominator | No LayerNorm after mask |
| p4 (6–8) | Two 128-hidden heads; GRL=-1; positive loss weights; domain-blind router | External coefficient applied exactly once |
| p5 (9–13) | Five independent CNNs, [1,2,3,5,10], 64 channels, ReLU, 320 output, linear logits | Stable BCEWithLogits; explicit one padded window when valid length < kernel |
| p5 donor | Same-label, different source-domain, current training batch | Optional label condition in PDF made mandatory by plan; no val/target donors |
| p6 (14–15) | Detach entire construction then multiply attention mask | Necessary padding correction: otherwise donor vector enters padding |
| p6 (16–19) | Re-run shared mask/router/experts/classifier, no encoder rerun | Perturbed path keeps parameter gradients |
| p7 (20–21) | FP32 JS, eps=1e-8; clean probabilities detached | Average over valid donor anchors rather than all B; empty set gives zero |
| p7 (22–23) | mean sample entropy minus mean-gate entropy, may be negative | No sign flip of domain loss; auxiliary schedule saved |
| p4 sampling prose | Domain-balanced, natural within-domain labels | Plan 6.3 overrides suggested domain-class balancing in draft; fixed across matched models |

Smoke uses all auxiliary weights from step one. Pilot uses 10 classification steps and a 20-step ramp. Pure-text inference never requires domain IDs. Mechanisms are research hypotheses, not evidence of causal identification or generalization improvement.
