"""Stage 2A: All-12-Layer LLRD + L2-SP Anchor + Upper-8 Scheme B LoRA-MoE + Ortho-w + LISA Mixup."""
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
from .stage1_model import LoRAMoELinear, js_divergence, symmetric_binary_kl


class Stage2ALoRAMoELinear(LoRAMoELinear):
    """Memory-lean Scheme B LoRA-MoE FFN adapter for Stage 2A (omits unused FP32 trust-region scratch)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self._drop_adapters:
            b, t, _ = base_out.shape
            uni = base_out.new_full((b, t, self.num_experts), 1.0 / self.num_experts, dtype=torch.float32)
            self._last_probs = uni
            self._last_gates = uni
            return base_out

        x_f = x.float()
        x_norm = F.normalize(x_f, dim=-1, eps=1e-8)
        w_norm = F.normalize(self.router_weight.float(), dim=-1, eps=1e-8)
        logits = self.effective_router_scale() * F.linear(x_norm, w_norm)

        if self.training and self.router_noise_std > 0.0:
            logits = logits + torch.randn_like(logits) * self.router_noise_std

        probs = F.softmax(logits, dim=-1)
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

        xd = self.drop(x)
        h = torch.einsum("btd,erd->bter", xd, self.lora_a.to(xd.dtype))
        h = h * gates.to(xd.dtype).unsqueeze(-1)
        delta = torch.einsum("bter,eor->bto", h, self.lora_b.to(xd.dtype)) * self.scaling

        self._last_tr = delta.float().square().mean(-1) / (base_out.detach().float().square().mean(-1) + 1e-4)
        self._last_probs = probs
        self._last_gates = gates
        return base_out + delta


def inject_stage2a_llrd_loramoe(
    encoder: nn.Module,
    *,
    moe_start_layer: int = 4,
    num_experts: int = 4,
    top_k: int = 2,
    r_expert: int = 12,
    alpha_expert: float = 24.0,
    lora_dropout: float = 0.1,
    router_noise_std: float = 0.1,
    drop_expert_prob: float = 0.10,
) -> list[LoRAMoELinear]:
    """Keep embeddings frozen; unfreeze all 12 encoder layer base weights (for LLRD + L2-SP),
    and inject Scheme B Domain-Agnostic Reasoning LoRA-MoE into upper FFN layers [moe_start_layer..11].
    """
    for p in encoder.embeddings.parameters():
        p.requires_grad_(False)

    moe_mods: list[LoRAMoELinear] = []
    for idx, layer in enumerate(encoder.encoder.layer):
        # Unfreeze all base weights of layer idx (LLRD + L2-SP will protect pretrained geometry)
        for p in layer.parameters():
            p.requires_grad_(False)
        if idx < moe_start_layer:
            continue
        from .stage1_model import AnchoredLoRALinear
        for owner, attr in [(layer.attention.self, a) for a in ("query","key","value")] + [(layer.attention.output,"dense")]:
            setattr(owner, attr, AnchoredLoRALinear(getattr(owner, attr), r=8, alpha=16, dropout=lora_dropout))
        moe_in = Stage2ALoRAMoELinear(
            layer.intermediate.dense,
            num_experts=num_experts,
            top_k=top_k,
            r=r_expert,
            alpha=alpha_expert,
            dropout=lora_dropout,
            router_noise_std=router_noise_std,
            drop_expert_prob=drop_expert_prob,
        )
        for p in moe_in.base.parameters():
            p.requires_grad_(False)
        layer.intermediate.dense = moe_in
        moe_mods.append(moe_in)

        moe_out = Stage2ALoRAMoELinear(
            layer.output.dense,
            num_experts=num_experts,
            top_k=top_k,
            r=r_expert,
            alpha=alpha_expert,
            dropout=lora_dropout,
            router_noise_std=router_noise_std,
            drop_expert_prob=drop_expert_prob,
        )
        for p in moe_out.base.parameters():
            p.requires_grad_(False)
        layer.output.dense = moe_out
        moe_mods.append(moe_out)
    return moe_mods


@dataclass
class Stage2AForwardOutput:
    logits: torch.Tensor
    z_inv: torch.Tensor
    h_norm: torch.Tensor        # LayerNorm(z_inv) entering linear classifier (for ortho-w)
    drift: torch.Tensor
    bal_loss: torch.Tensor
    orth_loss: torch.Tensor
    doc_gates: torch.Tensor     # [B_docs, E]
    layer_gates: torch.Tensor   # [num_moe_modules, E]


class CIRMv2Stage2AModel(nn.Module):
    """CIRM-FND v2 Stage 2A: All-12-Layer LLRD + L2-SP + Upper-8 Scheme B LoRA-MoE.

    Strictly single-text zero-shot inference (do(D), fixed 0.5 threshold, no domain ID input).
    """

    def __init__(
        self,
        encoder: nn.Module,
        pad_token_id: int,
        *,
        moe_start_layer: int = 4,
        num_experts: int = 4,
        top_k: int = 2,
        r_expert: int = 12,
        alpha_expert: float = 24.0,
        lora_dropout: float = 0.1,
        router_noise_std: float = 0.1,
        drop_expert_prob: float = 0.10,
        mix_layers: int = 8,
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
        self.moe_start_layer = int(moe_start_layer)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.mix_layers = int(mix_layers)
        if self.mix_layers > self.num_encoder_layers:
            raise ValueError("mix_layers cannot exceed encoder layers")
        self.encoder_token_budget = int(encoder_token_budget)
        self.use_bf16 = bool(use_bf16)
        self.grad_checkpointing = bool(grad_checkpointing)

        self.moe_adapters = inject_stage2a_llrd_loramoe(
            self.encoder,
            moe_start_layer=self.moe_start_layer,
            num_experts=num_experts,
            top_k=top_k,
            r_expert=r_expert,
            alpha_expert=alpha_expert,
            lora_dropout=lora_dropout,
            router_noise_std=router_noise_std,
            drop_expert_prob=drop_expert_prob,
        )
        self.layer_mix = MultiLayerMix(num_layers=self.mix_layers, hidden_size=self.hidden_size)
        self.chunk_pool = QueryAttentionPool(hidden_size=self.hidden_size, dropout=dropout)
        self.doc_agg = CrossChunkAggregator(hidden_size=self.hidden_size, num_heads=8, dropout=dropout)
        self.classifier = LinearClassifierHead(hidden_size=self.hidden_size, dropout=dropout)

        # Snapshot initial pretrained encoder weights in BF16 for fast L2-SP anchor penalty
        self._l2sp_names: list[str] = []
        self._l2sp_refs: dict[str, torch.Tensor] = {}
        from .stage1_model import AnchoredLoRALinear
        self.attn_adapters = [m for m in self.encoder.modules() if isinstance(m, AnchoredLoRALinear)]
        assert all("lora_" in n or "router_" in n for n,p in self.encoder.named_parameters() if p.requires_grad)
        self.capture_l2sp_anchor()

    def capture_l2sp_anchor(self) -> None:
        self._l2sp_names.clear()
        self._l2sp_refs.clear()
        for name, p in self.encoder.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in name or "router_" in name:
                continue
            self._l2sp_names.append(name)
            self._l2sp_refs[name] = p.detach().float().clone()

    def to(self, *args, **kwargs):
        res = super().to(*args, **kwargs)
        dev = next(self.parameters()).device
        for k in list(self._l2sp_refs):
            self._l2sp_refs[k] = self._l2sp_refs[k].to(device=dev)
        return res

    def l2sp_loss(self) -> torch.Tensor:
        """L2-SP anchor: mean squared drift of unfrozen pretrained encoder base weights from theta_0."""
        dev = next(self.parameters()).device
        if not self._l2sp_names:
            return torch.zeros((), device=dev, dtype=torch.float32)
        param_map = dict(self.encoder.named_parameters())
        acc = torch.zeros((), device=dev, dtype=torch.float32)
        n_el = 0
        for name in self._l2sp_names:
            p = param_map[name]
            ref = self._l2sp_refs[name]
            diff = p.float() - ref.float()
            acc = acc + diff.pow(2).sum()
            n_el += p.numel()
        # Scale by 1e4 so mean squared drift (~1e-6 to 1e-4) lives on a clean O(0.01-1.0) scale
        return (acc / float(max(1, n_el))) * 1e4

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.embeddings.eval()
        return self

    def _encode_chunk_bucket_core(
        self, ids: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single non-nested per-bucket forward: frozen embeddings + all 12 layers + MultiLayerMix + QueryAttentionPool.
        Only compact chunk-level outputs [B_c, 768] survive across buckets (zero token-level [L, B_c, T, H] cross-bucket VRAM!).
        """
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda and self.use_bf16):
                x = self.encoder.embeddings(input_ids=ids)
                ext_mask = self.encoder.get_extended_attention_mask(mask.long(), ids.shape)
        x = x.detach()
        dropped = self.training and torch.rand(()).item() < 0.10
        for mod in self.attn_adapters + self.moe_adapters:
            mod._drop_adapters = dropped

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda and self.use_bf16):
            states: list[torch.Tensor] = []
            for i in range(self.num_encoder_layers):
                out = self.encoder.encoder.layer[i](x, attention_mask=ext_mask)
                x = out[0] if isinstance(out, tuple) else out
                if i >= self.num_encoder_layers - self.mix_layers:
                    states.append(x)
            mixed = self.layer_mix(states)
            pooled = self.chunk_pool(mixed, mask)

        m_f = mask.float()
        tok_total = m_f.sum().clamp_min(1.0)
        tok_per_chunk = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)

        bal_terms: list[torch.Tensor] = []
        chunk_gate_acc = x.new_zeros((x.size(0), self.num_experts), dtype=torch.float32)
        layer_gate_rows: list[torch.Tensor] = []
        for mod in self.moe_adapters:
            assert mod._last_probs is not None and mod._last_gates is not None
            probs_m = mod._last_probs * m_f.unsqueeze(-1)
            gates_m = mod._last_gates * m_f.unsqueeze(-1)
            mean_p = probs_m.sum(dim=(0, 1)) / tok_total
            frac_f = (gates_m > 0).float().sum(dim=(0, 1)) / (tok_total * float(self.top_k))
            bal_terms.append(float(self.num_experts) * (frac_f.detach() * mean_p).sum())
            chunk_gate_acc = chunk_gate_acc + (gates_m.sum(dim=1) / tok_per_chunk)
            layer_gate_rows.append(gates_m.sum(dim=(0, 1)) / tok_total)
            mod._last_probs = None
            mod._last_gates = None


        bal_loss = torch.stack(bal_terms).mean()
        chunk_gates = chunk_gate_acc / float(max(1, len(self.moe_adapters)))
        layer_gates = torch.stack(layer_gate_rows, dim=0)
        drift = bal_loss.new_zeros(()) if dropped else torch.stack([
            (mod._last_tr * m_f).sum() / tok_total for mod in self.attn_adapters + self.moe_adapters
        ]).mean()
        for mod in self.attn_adapters + self.moe_adapters:
            mod._last_tr = None
        return pooled, bal_loss, drift, chunk_gates, layer_gates

    def _encode_chunk_bucket(
        self, ids: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and torch.is_grad_enabled() and self.grad_checkpointing:
            return checkpoint(
                self._encode_chunk_bucket_core,
                ids,
                mask,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        return self._encode_chunk_bucket_core(ids, mask)

    def orthogonality_loss(self) -> torch.Tensor:
        if not self.moe_adapters:
            return next(self.parameters()).new_zeros((), dtype=torch.float32)
        return torch.stack([m.orthogonality_loss() for m in self.moe_adapters]).mean()

    def forward_chunks(self, batch_doc_chunks: list[list[list[int]]], device: torch.device) -> Stage2AForwardOutput:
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
        drifts = []
        bal_list: list[torch.Tensor] = []
        lg_list: list[torch.Tensor] = []
        weights_tok: list[float] = []

        for indices in length_buckets(chunk_lens, token_budget=self.encoder_token_budget):
            seqs = [torch.tensor(flat_chunks[i], dtype=torch.long) for i in indices]
            lens = torch.tensor([len(s) for s in seqs], device=device)
            ids = pad_sequence(seqs, batch_first=True, padding_value=self.pad_token_id).to(device, non_blocking=True)
            mask = torch.arange(ids.size(1), device=device)[None, :] < lens[:, None]
            pooled, b_loss, drift, c_gates, l_gates = self._encode_chunk_bucket(ids, mask)
            for j, orig_idx in enumerate(indices):
                chunk_embs[orig_idx] = pooled[j]
                chunk_gates_all[orig_idx] = c_gates[j]
            bal_list.append(b_loss)
            drifts.append(drift)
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
        h_norm = self.classifier.norm(z_inv.float())
        logits = self.classifier.linear(self.classifier.drop(h_norm)).squeeze(-1)
        doc_gates = torch.stack(doc_gate_tensors, dim=0)

        w_sum = max(1.0, sum(weights_tok))
        w_norm = [w / w_sum for w in weights_tok]
        bal_loss = sum(w * b for w, b in zip(w_norm, bal_list, strict=True))
        layer_gates = sum(w * g for w, g in zip(w_norm, lg_list, strict=True))
        orth_loss = self.orthogonality_loss()

        return Stage2AForwardOutput(
            logits=logits,
            z_inv=z_inv,
            h_norm=h_norm,
            drift=sum(w*d for w,d in zip(w_norm, drifts, strict=True)),
            bal_loss=bal_loss,
            orth_loss=orth_loss,
            doc_gates=doc_gates,
            layer_gates=layer_gates,
        )

    def build_llrd_param_groups(
        self,
        *,
        base_top_lr: float = 2e-5,
        llrd_decay: float = 0.85,
        adapter_lr: float = 1.5e-4,
        weight_decay: float = 0.01,
    ) -> list[dict]:
        """Build Layer-Wise LR Decay parameter groups: gentle LLRD on base layers 0..11, higher LR on LoRA-MoE & head."""
        groups: dict[tuple[float, float], list[nn.Parameter]] = {}

        def _is_nodecay(name: str, p: nn.Parameter) -> bool:
            return (
                p.ndim < 2
                or name.endswith("bias")
                or "norm" in name.lower()
                or "logits" in name
                or "scale_logit" in name
                or "gamma" in name
            )

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            wd = 0.0 if _is_nodecay(name, p) else float(weight_decay)
            if name.startswith("encoder.encoder.layer.") and ("lora_" not in name and "router_" not in name):
                layer_idx = int(name.split(".")[3])
                depth_from_top = (self.num_encoder_layers - 1) - layer_idx
                lr = float(base_top_lr) * (float(llrd_decay) ** depth_from_top)
            else:
                lr = float(adapter_lr)
            groups.setdefault((lr, wd), []).append(p)

        return [{"params": params, "lr": lr, "base_lr": lr, "weight_decay": wd} for (lr, wd), params in sorted(groups.items())]

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Store 2D unfrozen encoder linear weights in BF16 (matching BF16 autocast) and all 1D/norm/adapter/head params in FP32."""
        out: dict[str, torch.Tensor] = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_enc_2d = (
                self.use_bf16
                and p.ndim >= 2
                and name.startswith("encoder.encoder.layer.")
                and ("lora_" not in name and "router_" not in name)
                and ("norm" not in name.lower())
            )
            if is_enc_2d:
                out[name] = p.detach().to(device="cpu", dtype=torch.bfloat16).clone()
            else:
                out[name] = p.detach().cpu().clone()
        return out

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        expected = {name for name, p in self.named_parameters() if p.requires_grad}
        actual = set(state.keys())
        if expected != actual:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise RuntimeError(f"Stage 2A trainable state mismatch: missing={missing[:5]}, extra={extra[:5]}")
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.requires_grad:
                    p.copy_(state[name].to(device=p.device, dtype=p.dtype))

    def parameter_counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        moe_params = sum(p.numel() for m in self.moe_adapters for p in (m.lora_a, m.lora_b, m.router_weight, m.router_scale_logit))
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "moe_adapter_params": moe_params,
            "trainable_pct": 100.0 * trainable / max(1, total),
        }


class ClassDomainCentroidTracker:
    """EMA tracker of per-(domain, class) representation centroids strictly from source_train."""

    def __init__(self, num_domains: int, hidden_size: int = 768, momentum: float = 0.9):
        self.num_domains = int(num_domains)
        self.hidden_size = int(hidden_size)
        self.momentum = float(momentum)
        self.centroids: dict[tuple[int, int], torch.Tensor] = {}

    def get_blended(self, h_norm: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> dict[tuple[int, int], torch.Tensor]:
        """Return differentiable class-domain centroids blended 50/50 with EMA history for low variance."""
        blended: dict[tuple[int, int], torch.Tensor] = {}
        dev = h_norm.device
        for di in range(self.num_domains):
            for yi in (0, 1):
                m = (d == di) & (y == yi)
                if not m.any():
                    if (di, yi) in self.centroids:
                        blended[(di, yi)] = self.centroids[(di, yi)].to(dev)
                    continue
                cur = h_norm[m].mean(dim=0)
                if (di, yi) in self.centroids:
                    ema_prev = self.centroids[(di, yi)].to(dev)
                    blended[(di, yi)] = 0.5 * cur + 0.5 * ema_prev.detach()
                    with torch.no_grad():
                        self.centroids[(di, yi)] = (self.momentum * ema_prev + (1.0 - self.momentum) * cur.detach()).cpu()
                else:
                    blended[(di, yi)] = cur
                    with torch.no_grad():
                        self.centroids[(di, yi)] = cur.detach().cpu().clone()
        return blended

    def state_dict(self) -> dict:
        return {f"{d}_{y}": v.cpu() for (d, y), v in self.centroids.items()}

    def load_state_dict(self, state: dict) -> None:
        self.centroids = {}
        for k, v in state.items():
            d_s, y_s = k.split("_")
            self.centroids[(int(d_s), int(y_s))] = v.float().clone()


def compute_stage2a_loss(
    model: CIRMv2Stage2AModel,
    out: Stage2AForwardOutput,
    y: torch.Tensor,
    d: torch.Tensor,
    num_domains: int,
    *,
    view2_out: Stage2AForwardOutput | None = None,
    view2_idx: torch.Tensor | None = None,
    centroid_tracker: ClassDomainCentroidTracker | None = None,
    l2sp_weight: float = 0.01,
    bal_weight: float = 0.01,
    orth_weight: float = 0.01,
    rdrop_pred_weight: float = 0.40,
    rdrop_route_weight: float = 0.10,
    ortho_w_weight: float = 0.0,
    logit_parity_weight: float = 0.0,
    mixup_weight: float = 0.0,
    mixup_alpha: float = 0.4,
    label_smoothing: float = 0.01,
    logit_l2: float = 5e-5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage 2A objective:
    - V1: Balanced BCE + L2-SP anchor + MoE balance/orth + R-Drop consistency (clean second view)
    - V2: V1 + Precision CF-Mask (on second view) + Classifier Ortho-w & Logit-Parity + LISA Cross-Domain Mixup
    """
    y_f = y.float()
    y_target = (1.0 - label_smoothing) * y_f + 0.5 * label_smoothing if label_smoothing > 0.0 else y_f
    logits = out.logits.float()

    per_sample = F.binary_cross_entropy_with_logits(logits, y_target, reduction="none")
    dom_losses = [per_sample[d == di].mean() for di in range(num_domains) if (d == di).any()]
    if not dom_losses:
        raise RuntimeError("No valid source domains in batch")
    task_loss = torch.stack(dom_losses).mean()

    l2sp_term = model.l2sp_loss() if l2sp_weight > 0.0 else logits.new_zeros(())
    l2_term = logits.pow(2).mean() if logit_l2 > 0.0 else logits.new_zeros(())
    bal_term = out.bal_loss if bal_weight > 0.0 else logits.new_zeros(())
    orth_term = out.orth_loss if orth_weight > 0.0 else logits.new_zeros(())

    # Second-view consistency (R-Drop in V1; joint R-Drop + Precision CF-Mask in V2)
    cons_pred = logits.new_zeros(())
    cons_route = logits.new_zeros(())
    if view2_out is not None and view2_idx is not None and view2_idx.numel() > 0:
        # Also include view2 supervised task loss (0.5x) like standard R-Drop so view2 is actively supervised!
        v2_bce = F.binary_cross_entropy_with_logits(view2_out.logits.float(), y_target[view2_idx])
        task_loss = 0.75 * task_loss + 0.25 * v2_bce
        if rdrop_pred_weight > 0.0:
            cons_pred = symmetric_binary_kl(logits[view2_idx], view2_out.logits.float(), temperature=1.5)
        if rdrop_route_weight > 0.0:
            cons_route = js_divergence(out.doc_gates[view2_idx], view2_out.doc_gates)

    # Classifier-hyperplane domain-shift orthogonalization (zero-mean, single-direction, no z collapse!)
    ortho_w_term = logits.new_zeros(())
    if ortho_w_weight > 0.0 and centroid_tracker is not None:
        w = model.classifier.linear.weight.float().squeeze(0)  # [768]
        w_norm = w.norm().clamp_min(1e-6)
        cents = centroid_tracker.get_blended(out.h_norm, y, d)
        penalties = []
        for yi in (0, 1):
            avail_d = [di for di in range(num_domains) if (di, yi) in cents]
            for a_i in range(len(avail_d)):
                for b_i in range(a_i + 1, len(avail_d)):
                    delta = cents[(avail_d[a_i], yi)] - cents[(avail_d[b_i], yi)]
                    d_norm = delta.norm().clamp_min(1e-6)
                    cos_val = torch.dot(w, delta) / (w_norm * d_norm)
                    penalties.append(cos_val.pow(2))
        if penalties:
            ortho_w_term = torch.stack(penalties).mean()

    # Class-conditional logit-mean parity across source domains (zero global threshold shift!)
    parity_term = logits.new_zeros(())
    if logit_parity_weight > 0.0:
        var_list = []
        for yi in (0, 1):
            dom_means = [logits[(d == di) & (y == yi)].mean() for di in range(num_domains) if ((d == di) & (y == yi)).any()]
            if len(dom_means) >= 2:
                var_list.append(torch.stack(dom_means).var(unbiased=False))
        if var_list:
            parity_term = torch.stack(var_list).mean()

    # LISA Same-Label Cross-Domain Manifold Mixup (expands narrow source-real convex hull!)
    mixup_term = logits.new_zeros(())
    if mixup_weight > 0.0:
        z_a, z_b, y_m = [], [], []
        b_sz = y.size(0)
        for i in range(b_sz):
            cand = torch.where((y == y[i]) & (d != d[i]))[0]
            if cand.numel() > 0:
                j = cand[int(torch.randint(0, cand.numel(), (1,), device=y.device).item())]
                z_a.append(out.z_inv[i])
                z_b.append(out.z_inv[j])
                y_m.append(y_target[i])
        if z_a:
            za_t = torch.stack(z_a, dim=0)
            zb_t = torch.stack(z_b, dim=0)
            ym_t = torch.stack(y_m, dim=0)
            beta_dist = torch.distributions.Beta(mixup_alpha, mixup_alpha)
            lam = beta_dist.sample((za_t.size(0), 1)).to(za_t.device, dtype=za_t.dtype)
            z_mix = lam * za_t + (1.0 - lam) * zb_t
            l_mix = model.classifier(z_mix).float()
            mixup_term = F.binary_cross_entropy_with_logits(l_mix, ym_t)

    total = (
        task_loss
        + float(l2sp_weight) * l2sp_term
        + float(logit_l2) * l2_term
        + 0.01 * out.drift
        + float(bal_weight) * bal_term
        + float(orth_weight) * orth_term
        + float(rdrop_pred_weight) * cons_pred
        + float(rdrop_route_weight) * cons_route
        + float(ortho_w_weight) * ortho_w_term
        + float(logit_parity_weight) * parity_term
        + float(mixup_weight) * mixup_term
    )
    with torch.no_grad():
        raw_bce = F.binary_cross_entropy_with_logits(logits, y_f).item()
    return total, {
        "loss": float(total.detach().item()),
        "task_loss": float(task_loss.detach().item()),
        "raw_bce": float(raw_bce),
        "l2sp": float(l2sp_term.detach().item()),
        "bal": float(bal_term.detach().item()),
        "orth": float(orth_term.detach().item()),
        "cons_pred": float(cons_pred.detach().item()),
        "cons_route": float(cons_route.detach().item()),
        "ortho_w": float(ortho_w_term.detach().item()),
        "parity": float(parity_term.detach().item()),
        "mixup": float(mixup_term.detach().item()),
        "logit_std": float(logits.detach().std(unbiased=False).item()),
    }
