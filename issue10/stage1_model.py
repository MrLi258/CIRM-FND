"""Stage 1 Scheme B: Pretrained-Anchored Internal GMoE LoRA-MoE + Counterfactual & VREx Loss."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from .model import (
    CrossChunkAggregator,
    LinearClassifierHead,
    MultiLayerMix,
    QueryAttentionPool,
    length_buckets,
)


class AnchoredLoRALinear(nn.Module):
    """Zero-init LoRA wrapper supporting Stochastic Adapter DropPath & scale-invariant trust-region drift."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Linear(base.in_features, r, bias=False)
        self.lora_b = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self._drop_adapters: bool = False
        self._last_tr: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self._drop_adapters:
            self._last_tr = base_out.new_zeros((), dtype=torch.float32)
            return base_out
        delta = self.lora_b(self.lora_a(self.drop(x))) * self.scaling
        # Relative output drift ||delta||^2 / (||sg(base)||^2 + eps)
        num = delta.float().pow(2).mean(dim=-1)
        den = base_out.detach().float().pow(2).mean(dim=-1) + 1e-4
        self._last_tr = (num / den)  # [B, T]
        return base_out + delta


class LoRAMoELinear(nn.Module):
    """Scheme B: Transformer-internal GMoE-style Domain-Agnostic Reasoning LoRA-MoE FFN adapter.

    Vectorized BF16 implementation with E reasoning experts, Cosine Router, Noisy Top-K,
    optional DropExpert during training, Switch load-balance loss, relative trust-region drift,
    and subspace orthogonality regularizer across expert A matrices.
    """

    def __init__(
        self,
        base: nn.Linear,
        num_experts: int = 4,
        top_k: int = 2,
        r: int = 12,
        alpha: float = 24.0,
        dropout: float = 0.1,
        router_noise_std: float = 0.1,
        drop_expert_prob: float = 0.10,
    ):
        super().__init__()
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"Invalid top_k={top_k} for num_experts={num_experts}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout)
        self.router_noise_std = float(router_noise_std)
        self.drop_expert_prob = float(drop_expert_prob)

        d_in, d_out = base.in_features, base.out_features
        self.lora_a = nn.Parameter(torch.empty(self.num_experts, self.r, d_in))
        self.lora_b = nn.Parameter(torch.zeros(self.num_experts, d_out, self.r))
        for e in range(self.num_experts):
            nn.init.kaiming_uniform_(self.lora_a[e], a=math.sqrt(5))

        # Cosine Router (GMoE style) with bounded temperature scale in [1, 20], init 8.0
        self.router_weight = nn.Parameter(torch.empty(self.num_experts, d_in))
        nn.init.normal_(self.router_weight, std=0.02)
        ratio = (8.0 - 1.0) / 19.0
        self.router_scale_logit = nn.Parameter(torch.tensor(math.log(ratio / (1.0 - ratio))))

        self._drop_adapters: bool = False
        self._last_tr: torch.Tensor | None = None
        self._last_probs: torch.Tensor | None = None
        self._last_gates: torch.Tensor | None = None

    def effective_router_scale(self) -> torch.Tensor:
        return 1.0 + 19.0 * torch.sigmoid(self.router_scale_logit)

    def orthogonality_loss(self) -> torch.Tensor:
        """Encourage the E reasoning experts to span diverse input feature subspaces."""
        flat = self.lora_a.float().reshape(self.num_experts, -1)
        u = F.normalize(flat, dim=-1, eps=1e-8)
        gram = u @ u.t()
        eye = torch.eye(self.num_experts, device=gram.device, dtype=gram.dtype)
        off = gram * (1.0 - eye)
        return off.pow(2).sum() / float(max(1, self.num_experts * (self.num_experts - 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self._drop_adapters:
            b, t, _ = base_out.shape
            self._last_tr = base_out.new_zeros((b, t), dtype=torch.float32)
            uni = base_out.new_full((b, t, self.num_experts), 1.0 / self.num_experts, dtype=torch.float32)
            self._last_probs = uni
            self._last_gates = uni
            return base_out

        # Cosine routing in FP32 for numerical stability
        x_f = x.float()
        x_norm = F.normalize(x_f, dim=-1, eps=1e-8)
        w_norm = F.normalize(self.router_weight.float(), dim=-1, eps=1e-8)
        logits = self.effective_router_scale() * F.linear(x_norm, w_norm)  # [B, T, E]

        if self.training and self.router_noise_std > 0.0:
            logits = logits + torch.randn_like(logits) * self.router_noise_std

        probs = F.softmax(logits, dim=-1)  # Full soft probs for Switch balance

        # Optional DropExpert during training (mask 1 random expert so none becomes a permanent crutch)
        sel_logits = logits
        if self.training and self.drop_expert_prob > 0.0 and self.num_experts > self.top_k:
            if torch.rand((), device=x.device).item() < self.drop_expert_prob:
                dropped = int(torch.randint(0, self.num_experts, (1,), device=x.device).item())
                mask_e = torch.zeros(self.num_experts, device=x.device, dtype=sel_logits.dtype)
                mask_e[dropped] = -1e4
                sel_logits = sel_logits + mask_e

        top_vals, top_idx = sel_logits.topk(self.top_k, dim=-1)
        top_w = F.softmax(top_vals, dim=-1)
        gates = torch.zeros_like(probs).scatter(-1, top_idx, top_w)

        # Vectorized BF16/FP32 LoRA-MoE projection: two compact GEMMs across E*r channels
        xd = self.drop(x)
        h = torch.einsum("btd,erd->bter", xd, self.lora_a.to(xd.dtype))
        h = h * gates.to(xd.dtype).unsqueeze(-1)
        delta = torch.einsum("bter,eor->bto", h, self.lora_b.to(xd.dtype)) * self.scaling

        num = delta.float().pow(2).mean(dim=-1)
        den = base_out.detach().float().pow(2).mean(dim=-1) + 1e-4
        self._last_tr = num / den  # [B, T]
        self._last_probs = probs
        self._last_gates = gates
        return base_out + delta


def inject_roberta_stage1_loramoe(
    encoder: nn.Module,
    *,
    start_layer: int = 6,
    r_attn: int = 8,
    alpha_attn: float = 16.0,
    num_experts: int = 4,
    top_k: int = 2,
    r_expert: int = 12,
    alpha_expert: float = 24.0,
    dropout: float = 0.1,
    router_noise_std: float = 0.1,
    drop_expert_prob: float = 0.10,
) -> tuple[list[AnchoredLoRALinear], list[LoRAMoELinear]]:
    """Freeze entire backbone; inject AnchoredLoRA on upper (q,v) and LoRA-MoE on upper FFN (in,out)."""
    for p in encoder.parameters():
        p.requires_grad_(False)
    attn_mods: list[AnchoredLoRALinear] = []
    moe_mods: list[LoRAMoELinear] = []
    for idx, layer in enumerate(encoder.encoder.layer):
        if idx < start_layer:
            continue
        # Only adapt query & value in attention (preserve pretrained key & output projection geometry)
        for attr in ("query", "value"):
            wrapped = AnchoredLoRALinear(getattr(layer.attention.self, attr), r=r_attn, alpha=alpha_attn, dropout=dropout)
            setattr(layer.attention.self, attr, wrapped)
            attn_mods.append(wrapped)
        # Scheme B: Domain-agnostic reasoning LoRA-MoE on upper FFN layers
        moe_in = LoRAMoELinear(
            layer.intermediate.dense,
            num_experts=num_experts,
            top_k=top_k,
            r=r_expert,
            alpha=alpha_expert,
            dropout=dropout,
            router_noise_std=router_noise_std,
            drop_expert_prob=drop_expert_prob,
        )
        layer.intermediate.dense = moe_in
        moe_mods.append(moe_in)

        moe_out = LoRAMoELinear(
            layer.output.dense,
            num_experts=num_experts,
            top_k=top_k,
            r=r_expert,
            alpha=alpha_expert,
            dropout=dropout,
            router_noise_std=router_noise_std,
            drop_expert_prob=drop_expert_prob,
        )
        layer.output.dense = moe_out
        moe_mods.append(moe_out)
    return attn_mods, moe_mods


@dataclass
class Stage1ForwardOutput:
    logits: torch.Tensor
    z_inv: torch.Tensor
    bal_loss: torch.Tensor
    tr_loss: torch.Tensor
    orth_loss: torch.Tensor
    doc_gates: torch.Tensor      # [B_docs, E]
    layer_gates: torch.Tensor    # [num_moe_modules, E]
    adapters_dropped: bool


class CIRMv2Stage1Model(nn.Module):
    """CIRM-FND v2 Stage 1 model (Scheme B: Pretrained-Anchored Internal GMoE LoRA-MoE).

    Strictly single-text zero-shot inference (do(D), fixed 0.5 threshold, no domain ID input).
    """

    def __init__(
        self,
        encoder: nn.Module,
        pad_token_id: int,
        *,
        lora_start_layer: int = 6,
        r_attn: int = 8,
        alpha_attn: float = 16.0,
        num_experts: int = 4,
        top_k: int = 2,
        r_expert: int = 12,
        alpha_expert: float = 24.0,
        lora_dropout: float = 0.1,
        router_noise_std: float = 0.1,
        drop_expert_prob: float = 0.10,
        mix_layers: int = 6,
        dropout: float = 0.1,
        encoder_token_budget: int = 8192,
        use_bf16: bool = True,
        grad_checkpointing: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.pad_token_id = int(pad_token_id)
        self.hidden_size = int(encoder.config.hidden_size)
        self.num_encoder_layers = len(encoder.encoder.layer)
        self.lora_start_layer = int(lora_start_layer)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.mix_layers = int(mix_layers)
        if self.num_encoder_layers - self.lora_start_layer < self.mix_layers:
            raise ValueError("mix_layers cannot exceed number of upper layers")
        self.encoder_token_budget = int(encoder_token_budget)
        self.use_bf16 = bool(use_bf16)
        self.grad_checkpointing = bool(grad_checkpointing)

        self.attn_adapters, self.moe_adapters = inject_roberta_stage1_loramoe(
            self.encoder,
            start_layer=self.lora_start_layer,
            r_attn=r_attn,
            alpha_attn=alpha_attn,
            num_experts=num_experts,
            top_k=top_k,
            r_expert=r_expert,
            alpha_expert=alpha_expert,
            dropout=lora_dropout,
            router_noise_std=router_noise_std,
            drop_expert_prob=drop_expert_prob,
        )
        self.layer_mix = MultiLayerMix(num_layers=self.mix_layers, hidden_size=self.hidden_size)
        self.chunk_pool = QueryAttentionPool(hidden_size=self.hidden_size, dropout=dropout)
        self.doc_agg = CrossChunkAggregator(hidden_size=self.hidden_size, num_heads=8, dropout=dropout)
        self.classifier = LinearClassifierHead(hidden_size=self.hidden_size, dropout=dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.lora_start_layer > 0:
            self.encoder.embeddings.eval()
            for i in range(self.lora_start_layer):
                self.encoder.encoder.layer[i].eval()
        return self

    def _set_drop_adapters(self, flag: bool) -> None:
        for m in self.attn_adapters:
            m._drop_adapters = flag
        for m in self.moe_adapters:
            m._drop_adapters = flag

    def _encode_lower_frozen(self, ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda and self.use_bf16):
                x = self.encoder.embeddings(input_ids=ids)
                ext_mask = self.encoder.get_extended_attention_mask(mask.long(), ids.shape)
                for i in range(self.lora_start_layer):
                    out = self.encoder.encoder.layer[i](x, attention_mask=ext_mask)
                    x = out[0] if isinstance(out, tuple) else out
        return x, ext_mask

    def _encode_upper_and_pool(
        self, lower_h: torch.Tensor, ext_mask: torch.Tensor, mask: torch.Tensor, drop_adapters: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Explicitly return (pooled, bal_loss, tr_loss, chunk_gates, layer_gates) for exact grad checkpointing."""
        self._set_drop_adapters(drop_adapters)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=lower_h.is_cuda and self.use_bf16):
                x = lower_h
                top_states: list[torch.Tensor] = []
                for i in range(self.lora_start_layer, self.num_encoder_layers):
                    out = self.encoder.encoder.layer[i](x, attention_mask=ext_mask)
                    x = out[0] if isinstance(out, tuple) else out
                    top_states.append(x)
                mixed = self.layer_mix(top_states)
                pooled = self.chunk_pool(mixed, mask)

            # Aggregate MoE balance, relative trust-region drift, and routing stats strictly over real tokens
            m_f = mask.float()  # [B_c, T]
            tok_total = m_f.sum().clamp_min(1.0)
            tok_per_chunk = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B_c, 1]

            tr_terms: list[torch.Tensor] = []
            for mod in self.attn_adapters:
                if mod._last_tr is not None and mod._last_tr.ndim == 2:
                    tr_terms.append((mod._last_tr * m_f).sum() / tok_total)

            bal_terms: list[torch.Tensor] = []
            chunk_gate_acc = lower_h.new_zeros((lower_h.size(0), self.num_experts), dtype=torch.float32)
            layer_gate_rows: list[torch.Tensor] = []
            for mod in self.moe_adapters:
                assert mod._last_probs is not None and mod._last_gates is not None and mod._last_tr is not None
                tr_terms.append((mod._last_tr * m_f).sum() / tok_total)
                probs_m = mod._last_probs * m_f.unsqueeze(-1)  # [B_c, T, E]
                gates_m = mod._last_gates * m_f.unsqueeze(-1)
                mean_p = probs_m.sum(dim=(0, 1)) / tok_total
                frac_f = (gates_m > 0).float().sum(dim=(0, 1)) / (tok_total * float(self.top_k))
                bal_terms.append(float(self.num_experts) * (frac_f.detach() * mean_p).sum())
                chunk_g = gates_m.sum(dim=1) / tok_per_chunk  # [B_c, E]
                chunk_gate_acc = chunk_gate_acc + chunk_g
                layer_gate_rows.append(gates_m.sum(dim=(0, 1)) / tok_total)

            bal_loss = torch.stack(bal_terms).mean() if bal_terms else lower_h.new_zeros((), dtype=torch.float32)
            tr_loss = torch.stack(tr_terms).mean() if tr_terms else lower_h.new_zeros((), dtype=torch.float32)
            chunk_gates = chunk_gate_acc / float(max(1, len(self.moe_adapters)))
            layer_gates = torch.stack(layer_gate_rows, dim=0) if layer_gate_rows else lower_h.new_zeros((1, self.num_experts), dtype=torch.float32)
            return pooled, bal_loss, tr_loss, chunk_gates, layer_gates
        finally:
            self._set_drop_adapters(False)

    def orthogonality_loss(self) -> torch.Tensor:
        if not self.moe_adapters:
            return next(self.parameters()).new_zeros((), dtype=torch.float32)
        return torch.stack([m.orthogonality_loss() for m in self.moe_adapters]).mean()

    def forward_chunks(
        self,
        batch_doc_chunks: list[list[list[int]]],
        device: torch.device,
        *,
        drop_adapters: bool = False,
    ) -> Stage1ForwardOutput:
        flat_chunks: list[list[int]] = []
        counts: list[int] = []
        for chunks in batch_doc_chunks:
            if not chunks:
                raise ValueError("Document must contain at least one chunk")
            counts.append(len(chunks))
            flat_chunks.extend(chunks)

        chunk_embs: list[torch.Tensor | None] = [None] * len(flat_chunks)
        chunk_gates_all: list[torch.Tensor | None] = [None] * len(flat_chunks)
        chunk_lens = [len(c) for c in flat_chunks]
        bal_list: list[torch.Tensor] = []
        tr_list: list[torch.Tensor] = []
        lg_list: list[torch.Tensor] = []
        weights_tok: list[float] = []

        for indices in length_buckets(chunk_lens, token_budget=self.encoder_token_budget):
            seqs = [torch.tensor(flat_chunks[i], dtype=torch.long) for i in indices]
            lens = torch.tensor([len(s) for s in seqs], device=device)
            ids = pad_sequence(seqs, batch_first=True, padding_value=self.pad_token_id).to(device, non_blocking=True)
            mask = torch.arange(ids.size(1), device=device)[None, :] < lens[:, None]
            lower_h, ext_mask = self._encode_lower_frozen(ids, mask)
            if self.training and torch.is_grad_enabled() and self.grad_checkpointing:
                pooled, b_loss, t_loss, c_gates, l_gates = checkpoint(
                    self._encode_upper_and_pool,
                    lower_h,
                    ext_mask,
                    mask,
                    drop_adapters,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                pooled, b_loss, t_loss, c_gates, l_gates = self._encode_upper_and_pool(lower_h, ext_mask, mask, drop_adapters)

            for j, orig_idx in enumerate(indices):
                chunk_embs[orig_idx] = pooled[j]
                chunk_gates_all[orig_idx] = c_gates[j]
            bal_list.append(b_loss)
            tr_list.append(t_loss)
            lg_list.append(l_gates)
            weights_tok.append(float(lens.sum().item()))

        doc_chunk_tensors: list[torch.Tensor] = []
        doc_gate_tensors: list[torch.Tensor] = []
        pos = 0
        for cnt in counts:
            doc_chunk_tensors.append(torch.stack(chunk_embs[pos : pos + cnt], dim=0))
            doc_gate_tensors.append(torch.stack(chunk_gates_all[pos : pos + cnt], dim=0).mean(dim=0))
            pos += cnt

        z_inv = self.doc_agg(doc_chunk_tensors)
        logits = self.classifier(z_inv)
        doc_gates = torch.stack(doc_gate_tensors, dim=0)

        w_sum = max(1.0, sum(weights_tok))
        w_norm = [w / w_sum for w in weights_tok]
        bal_loss = sum(w * b for w, b in zip(w_norm, bal_list, strict=True))
        tr_loss = sum(w * t for w, t in zip(w_norm, tr_list, strict=True))
        layer_gates = sum(w * g for w, g in zip(w_norm, lg_list, strict=True))
        orth_loss = logits.new_zeros((), dtype=torch.float32) if drop_adapters else self.orthogonality_loss()

        return Stage1ForwardOutput(
            logits=logits,
            z_inv=z_inv,
            bal_loss=bal_loss,
            tr_loss=tr_loss,
            orth_loss=orth_loss,
            doc_gates=doc_gates,
            layer_gates=layer_gates,
            adapters_dropped=drop_adapters,
        )

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        expected = {name for name, p in self.named_parameters() if p.requires_grad}
        actual = set(state.keys())
        if expected != actual:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise RuntimeError(f"Trainable state mismatch: missing={missing[:5]}, extra={extra[:5]}")
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.requires_grad:
                    p.copy_(state[name].to(device=p.device, dtype=p.dtype))

    def parameter_counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        return {"total": total, "trainable": trainable, "frozen": frozen, "trainable_pct": 100.0 * trainable / max(1, total)}


def symmetric_binary_kl(logits_a: torch.Tensor, logits_b: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    """Symmetric temperature-scaled Bernoulli KL for prediction invariance (gradient through both branches)."""
    la = logits_a.float() / float(temperature)
    lb = logits_b.float() / float(temperature)
    pa = torch.sigmoid(la).clamp(1e-6, 1.0 - 1e-6)
    pb = torch.sigmoid(lb).clamp(1e-6, 1.0 - 1e-6)
    kl_ab = pa * (torch.log(pa) - torch.log(pb)) + (1.0 - pa) * (torch.log(1.0 - pa) - torch.log(1.0 - pb))
    kl_ba = pb * (torch.log(pb) - torch.log(pa)) + (1.0 - pb) * (torch.log(1.0 - pb) - torch.log(1.0 - pa))
    return 0.5 * (kl_ab + kl_ba).mean() * (float(temperature) ** 2)


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence between routing probability distributions [B, E]."""
    p_c = p.float().clamp_min(1e-6)
    p_c = p_c / p_c.sum(dim=-1, keepdim=True)
    q_c = q.float().clamp_min(1e-6)
    q_c = q_c / q_c.sum(dim=-1, keepdim=True)
    m = 0.5 * (p_c + q_c)
    kl_pm = (p_c * (torch.log(p_c) - torch.log(m))).sum(dim=-1)
    kl_qm = (q_c * (torch.log(q_c) - torch.log(m))).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm).mean()


def compute_stage1_loss(
    out: Stage1ForwardOutput,
    y: torch.Tensor,
    d: torch.Tensor,
    num_domains: int,
    *,
    label_smoothing: float = 0.0,
    logit_l2: float = 0.0,
    bal_weight: float = 0.01,
    orth_weight: float = 0.01,
    tr_weight: float = 0.05,
    vrex_weight: float = 0.0,
    cf_out: Stage1ForwardOutput | None = None,
    cf_subset_idx: torch.Tensor | None = None,
    cf_pred_weight: float = 0.0,
    cf_route_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage 1 objective: balanced BCE + Scheme B MoE/anchor regs + optional CF-Mask invariance + VREx."""
    y_f = y.float()
    y_target = (1.0 - label_smoothing) * y_f + 0.5 * label_smoothing if label_smoothing > 0.0 else y_f
    logits = out.logits.float()

    per_sample = F.binary_cross_entropy_with_logits(logits, y_target, reduction="none")
    dom_losses = []
    for dom_id in range(num_domains):
        m = d == dom_id
        if m.any():
            dom_losses.append(per_sample[m].mean())
    if not dom_losses:
        raise RuntimeError("No valid source domains in batch")

    dom_stack = torch.stack(dom_losses)
    task_loss = dom_stack.mean()

    vrex_term = logits.new_zeros(())
    if vrex_weight > 0.0 and dom_stack.numel() >= 2:
        vrex_term = dom_stack.var(unbiased=False)

    l2_term = logits.pow(2).mean() if logit_l2 > 0.0 else logits.new_zeros(())
    bal_term = out.bal_loss if (not out.adapters_dropped and bal_weight > 0.0) else logits.new_zeros(())
    orth_term = out.orth_loss if (not out.adapters_dropped and orth_weight > 0.0) else logits.new_zeros(())
    tr_term = out.tr_loss if (not out.adapters_dropped and tr_weight > 0.0) else logits.new_zeros(())

    cf_pred_term = logits.new_zeros(())
    cf_route_term = logits.new_zeros(())
    if cf_out is not None and cf_subset_idx is not None and cf_subset_idx.numel() > 0:
        if cf_pred_weight > 0.0:
            cf_pred_term = symmetric_binary_kl(logits[cf_subset_idx], cf_out.logits.float(), temperature=2.0)
        if cf_route_weight > 0.0 and not out.adapters_dropped:
            cf_route_term = js_divergence(out.doc_gates[cf_subset_idx], cf_out.doc_gates)

    total = (
        task_loss
        + float(vrex_weight) * vrex_term
        + float(logit_l2) * l2_term
        + float(bal_weight) * bal_term
        + float(orth_weight) * orth_term
        + float(tr_weight) * tr_term
        + float(cf_pred_weight) * cf_pred_term
        + float(cf_route_weight) * cf_route_term
    )
    with torch.no_grad():
        raw_bce = F.binary_cross_entropy_with_logits(logits, y_f).item()
    return total, {
        "loss": float(total.detach().item()),
        "task_loss": float(task_loss.detach().item()),
        "raw_bce": float(raw_bce),
        "vrex": float(vrex_term.detach().item()),
        "bal": float(bal_term.detach().item()),
        "orth": float(orth_term.detach().item()),
        "tr": float(tr_term.detach().item()),
        "cf_pred": float(cf_pred_term.detach().item()),
        "cf_route": float(cf_route_term.detach().item()),
        "logit_std": float(logits.detach().std(unbiased=False).item()),
        "adapters_dropped": int(out.adapters_dropped),
    }


def routing_health_summary(layer_gates_sum: torch.Tensor, n_batches: int) -> dict:
    """Compute per-layer effective expert count exp(H(g)) and max single-expert dominance."""
    avg = (layer_gates_sum.float() / float(max(1, n_batches))).clamp_min(1e-8)
    avg = avg / avg.sum(dim=-1, keepdim=True)
    entropy = -(avg * torch.log(avg)).sum(dim=-1)
    eff_experts = torch.exp(entropy)
    max_dom = avg.max(dim=-1).values
    return {
        "num_moe_modules": int(avg.size(0)),
        "num_experts": int(avg.size(1)),
        "mean_effective_experts": float(eff_experts.mean().item()),
        "min_effective_experts": float(eff_experts.min().item()),
        "max_single_expert_share": float(max_dom.max().item()),
        "per_module_effective_experts": [round(float(x), 3) for x in eff_experts.tolist()],
        "per_module_mean_gates": [[round(float(v), 4) for v in row] for row in avg.tolist()],
    }
