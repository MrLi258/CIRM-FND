"""Ragged document execution with one downstream objective per logical batch."""

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from .encoding import Documents, buckets


def grouped(docs, fn, budget=4096):
    outputs = [None] * len(docs.tokens)
    lengths = docs.lengths
    for ix in buckets(lengths, budget):
        h = pad_sequence([docs.tokens[i] for i in ix], batch_first=True)
        a = torch.arange(h.size(1), device=h.device)[None] < torch.tensor(
            [lengths[i] for i in ix], device=h.device
        )[:, None]
        values = (checkpoint(fn, h, a, use_reentrant=False)
                  if torch.is_grad_enabled() else fn(h, a))
        for j, i in enumerate(ix):
            outputs[i] = values, j, lengths[i]
    return outputs


class PackedHead:
    def __init__(self, head):
        self.head = head

    def __getattr__(self, name):
        return getattr(self.head, name)

    def forward_from_hidden(self, docs, unused, return_aux=False, **kw):
        from common.modules import ModelOutput

        # Domain arguments are used only by the two reference heads handled below.
        rows = grouped(docs, lambda h, a: self.head.forward_from_hidden(h, a, return_aux))
        return ModelOutput(
            torch.stack([o.logits[i] for o, i, _ in rows]),
            {k: torch.stack([o.aux[k][i] for o, i, _ in rows]) for k in rows[0][0].aux},
        )


def pool(docs):
    return torch.stack([x.mean(0) for x in docs.tokens])


def attention_pool(docs, layer):
    def run(h, a):
        weights = layer(h).squeeze(-1).masked_fill(~a, float("-inf")).softmax(-1)
        return (h * weights.unsqueeze(-1)).sum(1)
    return torch.stack([o[i] for o, i, _ in grouped(docs, run)])


def cnn_experts(docs, experts):
    def run(h, a):
        return torch.stack([m(h, a) for m in experts], 1)
    return torch.stack([o[i] for o, i, _ in grouped(docs, run)])


def reference(head, docs, domain, auxiliary=None):
    """Keep BatchNorm, routing, and domain memory on the complete logical batch."""
    from common.modules import ModelOutput

    pooled = attention_pool(docs, head.attention)
    if auxiliary is None:
        gates = head.router(torch.cat((head.domain_embedding(domain), pooled), -1)).softmax(-1)
        experts = cnn_experts(docs, head.experts)
        z = (gates.unsqueeze(-1) * experts).sum(1)
        return ModelOutput(head.classifier(z).squeeze(-1), {})
    f = F.normalize(torch.cat((pooled, auxiliary), -1), dim=-1, eps=1e-8)
    topic = (torch.einsum("bf,dmf->bdm", head.topic_fc(f), head.memory) * 32).softmax(-1)
    sep = torch.einsum("bdm,dmf->bdf", topic, head.memory)
    att = (torch.einsum("bdf,bf->bd", sep, head.domain_fc(f)) * 32).softmax(-1)
    general = att @ head.domain_embedder.weight
    gates = head.router(torch.cat((head.domain_embedding(domain), general), -1)).softmax(-1)
    e = torch.cat((
        cnn_experts(docs, head.content_experts),
        torch.stack([m(auxiliary[:, :190]) for m in head.emotion_experts]
                    + [m(auxiliary[:, 190:]) for m in head.style_experts], 1),
    ), 1)
    fused = torch.expm1(head.weight @ torch.log1p(e.abs() + 1e-7))
    z = (gates.unsqueeze(-1) * fused).sum(1)
    return ModelOutput(head.classifier(z).squeeze(-1), {"memory_feature": f})


def dear(head, docs):
    """Exact DEAR local attention formula, tiled over queries to bound memory."""
    from common.modules import ModelOutput

    globals_ = head.global_projection(torch.tanh(head.pooler(torch.stack([h[0] for h in docs.tokens]))))
    gl, ll = [], []
    for g, h in zip(globals_, docs.tokens):
        x = head.local(h)
        scale = x.size(-1) ** -0.5
        gl.append(((g @ x.T * scale).softmax(-1) @ x) * len(x))

        def attention_sum(q, kv):
            return ((q @ kv.T * scale).softmax(-1) @ kv).sum(0)

        if len(x) <= 512:
            ll.append(attention_sum(x, x))
        else:
            ll.append(torch.stack([
                checkpoint(attention_sum, q, x, use_reentrant=False)
                if torch.is_grad_enabled() else attention_sum(q, x)
                for q in x.split(256)
            ]).sum(0))
    views = torch.stack((globals_, torch.stack(gl), torch.stack(ll)), 1)
    representation = (views.mean(-1).softmax(-1).unsqueeze(-1) * views).sum(1)
    c = F.relu(head.content_generator(representation))
    e = F.relu(head.event_generator(representation))
    logits = head.content_discriminator(c)
    return ModelOutput(logits[:, 1] - logits[:, 0], {"c": c, "e": e})


def cirm_forward(head, docs):
    from common.modules import ModelOutput

    # Keep per-document masks for the CF path without retaining padded hc/hs.
    def run(h, a):
        o = head.forward_from_hidden(h, a, True)
        return o.logits, o.aux["mask"], o.aux["c"], o.aux["u"], o.aux["g"]
    rows = grouped(docs, run)
    return ModelOutput(
        torch.stack([o[0][i] for o, i, _ in rows]),
        {"mask": [o[1][i, :n] for o, i, n in rows],
         **{k: torch.stack([o[j][i] for o, i, _ in rows])
            for j, k in enumerate(("c", "u", "g"), 2)}},
    )


def cirm_loss(head, docs, y, d, cfg, donor_rng, alpha_rng, scale):
    from common.losses import scalar_statistics
    from common.modules import distribution, entropy, grl, js
    from common.objectives import donors

    clean = cirm_forward(head, docs)
    aux = clean.aux
    weights = cfg["loss"]
    loss = F.binary_cross_entropy_with_logits(clean.logits.float(), y.float())
    stats = {
        "cls": loss,
        "domain_specific": F.cross_entropy(head.specific(aux["u"]).float(), d),
        "domain_adv": F.cross_entropy(head.invariant(grl(aux["c"])).float(), d),
    }
    index, valid = donors(y, d, donor_rng)
    alpha = torch.rand((len(y), 1, 1), generator=alpha_rng).to(y.device) * cfg.get("alpha_max", 0.2)
    with torch.no_grad():
        cf = Documents([
            h * m + (1 - alpha[i]) * ((1 - m) * h) + alpha[i] * (1 - m) * v
            for i, (h, m, v) in enumerate(zip(docs.tokens, aux["mask"], aux["u"][index]))
        ])
    route = prediction = loss.new_zeros(())
    if valid.any() and (weights["route"] or weights["prediction"]):
        changed = cirm_forward(head, cf)
        route = js(aux["g"].detach(), changed.aux["g"])[valid].mean()
        prediction = js(distribution(clean.logits).detach(), distribution(changed.logits))[valid].mean()
        stats["prediction_delta"] = (clean.logits.sigmoid() - changed.logits.sigmoid()).abs().mean()
    mask = torch.cat(aux["mask"]).flatten()
    def total_norm(xs):
        return torch.stack([x.norm() for x in xs]).norm()
    with torch.no_grad():
        relative = total_norm([a - b for a, b in zip(cf.tokens, docs.tokens)]) / total_norm(docs.tokens).clamp_min(1e-8)
    stats.update(
        route=route, prediction=prediction,
        specialization=entropy(aux["g"]).mean() - entropy(aux["g"].mean(0)),
        donor_ratio=valid.float().mean(), perturb_relative=relative, mask_mean=mask.mean(),
        mask_quantiles=torch.quantile(mask.detach(), torch.tensor([0.1, 0.5, 0.9], device=y.device)).tolist(),
        expert_mean=aux["g"].mean(0).tolist(), sample_entropy=entropy(aux["g"]).mean(),
        batch_entropy=entropy(aux["g"].mean(0)),
    )
    for k in ("domain_specific", "domain_adv", "route", "prediction", "specialization"):
        stats["weighted_" + k] = scale * weights[k] * stats[k]
        loss = loss + stats["weighted_" + k]
    stats["total"] = loss
    return loss, scalar_statistics(stats)
