"""Compact bucket outputs and detached source geometry."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from issue10.model import (
    MultiLayerMix,
    QueryAttentionPool,
    CrossChunkAggregator,
    LinearClassifierHead,
    length_buckets,
)
from issue10.stage2b_model import CIRMv2Stage2BModel, Stage2BForwardOutput, is_adapter
from issue15.model import PlainLoRA, build_model as build_control, counts


def segments(x, mask):
    x = x.float()
    length = mask.sum(1, keepdim=True).clamp_min(1)
    pos = mask.long().cumsum(1) - 1
    ids = (4 * pos.clamp_min(0) // length).clamp_max(3)
    weights = F.one_hot(ids, 4).float() * mask.unsqueeze(-1)
    totals = weights.transpose(1, 2) @ x
    n = weights.sum(1).unsqueeze(-1)
    mean = totals.sum(1, keepdim=True) / length.unsqueeze(-1)
    return torch.where(n > 0, totals / n.clamp_min(1), mean)


def shifts(u):
    u = u.float().flatten(0, 1)
    return torch.cat(
        [u[0] - u[1:].mean(0), u.diff(dim=0).abs().mean(0), (u.var(dim=0, unbiased=False) + 1e-6).sqrt()]
    )


class Forensic(PlainLoRA):
    def __init__(self, enc, pad, cfg, cp):
        super().__init__(enc, pad, cfg, cp)
        h = self.hidden_size
        self.mid = MultiLayerMix(4, h)
        self.deep = MultiLayerMix(4, h)
        self.scorer = QueryAttentionPool(h).scorer
        self.lex_pool = QueryAttentionPool(h)
        self.residual = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h))
        self.disc = nn.Sequential(
            nn.LayerNorm(3 * h), nn.Linear(3 * h, 384), nn.GELU(), nn.Dropout(0.1), nn.Linear(384, h)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(h) for _ in range(3))
        self.gate = nn.Sequential(nn.Linear(3 * h, 192), nn.GELU(), nn.Dropout(0.1), nn.Linear(192, 3))
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.tensor([0.6931, 0.0, 0.0]))

    def _encode_chunk_bucket_core(self, ids, mask):
        with torch.no_grad():
            x = self.encoder.embeddings(input_ids=ids)
            ext = self.encoder.get_extended_attention_mask(mask.long(), ids.shape)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda and self.use_bf16):
            states = []
            for i, layer in enumerate(self.encoder.encoder.layer):
                z = layer(x, attention_mask=ext)
                x = z[0] if isinstance(z, tuple) else z
                if i >= 4:
                    states.append(x)
            sem = self.chunk_pool(self.layer_mix(states), mask)
        mid = self.mid(states[:4]).float()
        mid = mid - (mid * mask.unsqueeze(-1)).sum(1, keepdim=True) / mask.sum(1)[:, None, None].clamp_min(1)
        a = (self.scorer(mid).squeeze(-1) / 0.5).masked_fill(~mask, -1e9).softmax(-1)
        lex = (mid * a.unsqueeze(-1)).sum(1)
        u = segments(self.deep(states[4:]), mask)
        for mod in self.attn_adapters + self.ffn_adapters:
            mod._last_tr = None
        return sem, lex, u

    def forward_chunks(self, batch_doc_chunks, device):
        counts = [len(doc) for doc in batch_doc_chunks]
        if not counts or min(counts) < 1:
            raise ValueError("Empty document")
        flat = [c for doc in batch_doc_chunks for c in doc]
        lens = [len(c) for c in flat]
        buckets = list(length_buckets(lens, token_budget=self.encoder_token_budget))
        self._long_batch = sum(len(b) * lens[b[0]] for b in buckets) > self.long_checkpoint_tokens
        ordered = [None] * len(flat)
        for b in buckets:
            ids = pad_sequence(
                [torch.tensor(flat[i]) for i in b], batch_first=True, padding_value=self.pad_token_id
            ).to(device)
            mask = (
                torch.arange(ids.size(1), device=device)[None, :]
                < torch.tensor([lens[i] for i in b], device=device)[:, None]
            )
            sem, lex, u = self._encode_chunk_bucket(ids, mask)
            for j, i in enumerate(b):
                ordered[i] = (sem[j], lex[j], u[j])
        sem, lex, u = [torch.stack(parts).split(counts) for parts in zip(*ordered)]
        sem = self.doc_agg(list(sem))
        valid = (
            torch.arange(max(counts), device=device)[None, :] < torch.tensor(counts, device=device)[:, None]
        )
        lex = self.lex_pool(pad_sequence(lex, batch_first=True), valid)
        lex = lex + self.residual(lex)
        disc = self.disc(torch.stack([shifts(doc) for doc in u]))
        branches = [ln(z) for ln, z in zip(self.norms, (sem, lex, disc))]
        gates = self.gate(torch.cat(branches, dim=-1)).softmax(-1)
        z = (torch.stack(branches, 1) * gates.unsqueeze(-1)).sum(1)
        h = self.classifier.norm(z.float())
        logits = self.classifier.linear(self.classifier.drop(h)).squeeze(-1)
        zero = h.new_zeros(())
        out = Stage2BForwardOutput(logits, z, h, zero, zero, zero, gates, h.new_empty((0, 0)))
        mean = gates.mean(0)
        out.floor = F.relu(math.log(2.1) + (mean * (mean + 1e-8).log()).sum())
        out.decor = F.cosine_similarity(lex - lex.mean(0), disc - disc.mean(0)).square().mean()
        return out


class FullTextERM(CIRMv2Stage2BModel):
    def __init__(self, enc, pad, cfg, cp):
        nn.Module.__init__(self)
        self.encoder = enc.requires_grad_(True)
        self.pad_token_id = pad
        self.hidden_size = h = enc.config.hidden_size
        self.grad_checkpointing = cp
        self.num_encoder_layers = 12
        self.attn_adapters, self.ffn_adapters, self.moe_adapters = [], [], []
        self._l2sp_refs, self._l2sp_names = {}, []
        for k in (
            "encoder_token_budget",
            "long_checkpoint_tokens",
            "use_bf16",
            "unfreeze_top_layers",
            "tr_weight",
        ):
            setattr(self, k, cfg[k])
        self.layer_mix = MultiLayerMix(8, h)
        self.chunk_pool = QueryAttentionPool(h)
        self.doc_agg = CrossChunkAggregator(h)
        self.classifier = LinearClassifierHead(h)
        self.set_drop_adapters(False)

    def train(self, mode=True):
        return nn.Module.train(self, mode)

    def _encode_chunk_bucket_core(self, ids, mask):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda and self.use_bf16):
            x = self.encoder.embeddings(input_ids=ids)
            ext = self.encoder.get_extended_attention_mask(mask.long(), ids.shape)
            states = []
            for i, layer in enumerate(self.encoder.encoder.layer):
                z = layer(x, attention_mask=ext)
                x = z[0] if isinstance(z, tuple) else z
                if i >= 4:
                    states.append(x)
            pooled = self.chunk_pool(self.layer_mix(states), mask)
        zero = pooled.new_zeros(())
        return pooled, zero, zero, zero.new_empty((len(ids), 0)), zero.new_empty((0, 0))

    def build_llrd_param_groups(self, *, base_top_lr, adapter_lr, weight_decay, **kwargs):
        return [
            dict(
                params=[p for n, p in self.named_parameters() if n.startswith("encoder.") == encoder],
                lr=lr,
                base_lr=lr,
                weight_decay=weight_decay,
            )
            for encoder, lr in ((True, base_top_lr), (False, adapter_lr))
        ]

    def trainable_state_dict(self):
        return {
            n: p.detach().to(device="cpu", dtype=torch.bfloat16, copy=True)
            for n, p in self.named_parameters()
            if p.requires_grad
        }


def build_model(enc, tok, cfg, device, *, grad_checkpointing=None):
    if len(enc.encoder.layer) != 12:
        raise ValueError("Require 12 layers")
    cp = cfg["grad_checkpointing"] if grad_checkpointing is None else grad_checkpointing
    if cfg["cell"] == "FT_ERM":
        return FullTextERM(enc, tok.pad_token_id, cfg, cp).to(device)
    if not cfg["hetero"]:
        return build_control(enc, tok, cfg, device, grad_checkpointing=cp)
    model = Forensic(enc, tok.pad_token_id, cfg, cp).to(device)
    if any(p.requires_grad != is_adapter(n) for n, p in enc.named_parameters()):
        raise RuntimeError("Backbone drift")
    return model


def boundary(head, h, y, d, tracker):
    """Update the EMA on detached full-batch features. Only w and b enter autograd."""
    w = head.weight.flatten().float()
    b = head.bias.squeeze().float()
    with torch.no_grad():
        h = h.detach().float()
        # Update each observed cell once. Keep the tiny table on device between steps.
        cells = d.long() * 2 + y.long()
        n = 2 * tracker.num_domains
        hot = (cells[:, None] == torch.arange(n, device=d.device)).float()
        means = (hot.T @ h) / hot.sum(0).clamp_min(1)[:, None]
        table = tracker.centroids
        for i in hot.any(0).nonzero().flatten().tolist():
            key = divmod(i, 2)
            table[key] = (
                table[key].to(w).lerp(means[i], 1 - tracker.momentum) if key in table else means[i].clone()
            )
        delta = []
        for cls in (0, 1):
            vals = [v.to(w) for (domain, k), v in sorted(table.items()) if k == cls]
            if len(vals) >= 2:
                x = torch.stack(vals)
                delta.append(x - x.mean(0))
        if delta:
            m = torch.cat(delta)
            eig, vec = torch.linalg.eigh(m @ m.T)
            eig, vec = eig[-3:], vec[:, -3:]
            keep = eig > 1e-6
            eig = eig[keep]
            axes = (m.T @ vec[:, keep]) / eig.sqrt()
        pairs = [
            (table[i, 0].to(w) + table[i, 1].to(w)) / 2
            for i in range(tracker.num_domains)
            if (i, 0) in table and (i, 1) in table
        ]
        if pairs:
            mid = torch.stack(pairs).mean(0)
    norm = w.norm().clamp_min(1e-6)
    ps = (eig * ((w / norm) @ axes).square()).sum() / (eig.sum() + 1e-6) if delta else w.sum() * 0
    anchor = ((w @ mid + b) / norm).square() if pairs else b * 0
    return ps, anchor
