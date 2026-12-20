"""CIRM-FND v2 Stage 0 model: Frozen RoBERTa (L0-5 no_grad, L6-11 LoRA) + MultiLayerMix + Hierarchical Chunk-Attention + LogitNorm."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint


def length_buckets(lengths: list[int], token_budget: int = 8192, max_batch: int = 64):
    """Pack chunks by descending length to minimize padding while restoring exact order."""
    current: list[int] = []
    for idx in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if current and (len(current) >= max_batch or lengths[current[0]] * (len(current) + 1) > token_budget):
            yield current
            current = []
        current.append(idx)
    if current:
        yield current


class LoRALinear(nn.Module):
    """Zero-initialized low-rank adapter wrapping a strictly frozen nn.Linear."""

    def __init__(self, base: nn.Linear, r: int = 24, alpha: float = 48.0, dropout: float = 0.1):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base)}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, self.r)
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(base.in_features, self.r, bias=False)
        self.lora_b = nn.Linear(self.r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.lora_b(self.lora_a(self.dropout(x))) * self.scale
        return out + delta.to(out.dtype)


def inject_roberta_lora(
    encoder: nn.Module,
    start_layer: int = 6,
    r: int = 24,
    alpha: float = 48.0,
    dropout: float = 0.1,
) -> int:
    """Freeze all base weights; inject LoRA into upper layers [start_layer..N-1] attention + FFN."""
    for p in encoder.parameters():
        p.requires_grad_(False)
    n_layers = len(encoder.encoder.layer)
    if not 0 <= start_layer < n_layers:
        raise ValueError(f"Invalid lora start_layer={start_layer} for {n_layers} layers")
    replaced = 0
    for layer in encoder.encoder.layer[start_layer:]:
        layer.attention.self.query = LoRALinear(layer.attention.self.query, r=r, alpha=alpha, dropout=dropout)
        layer.attention.self.key = LoRALinear(layer.attention.self.key, r=r, alpha=alpha, dropout=dropout)
        layer.attention.self.value = LoRALinear(layer.attention.self.value, r=r, alpha=alpha, dropout=dropout)
        layer.attention.output.dense = LoRALinear(layer.attention.output.dense, r=r, alpha=alpha, dropout=dropout)
        layer.intermediate.dense = LoRALinear(layer.intermediate.dense, r=r, alpha=alpha, dropout=dropout)
        layer.output.dense = LoRALinear(layer.output.dense, r=r, alpha=alpha, dropout=dropout)
        replaced += 6
    return replaced


class MultiLayerMix(nn.Module):
    """Per-layer LayerNorm + learnable softmax scalar mixing over top-M Transformer layers."""

    def __init__(self, num_layers: int = 6, hidden_size: int = 768):
        super().__init__()
        self.num_layers = int(num_layers)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(self.num_layers)])
        self.logits = nn.Parameter(torch.zeros(self.num_layers))

    def forward(self, hidden_states: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        selected = hidden_states[-self.num_layers :]
        weights = self.logits.float().softmax(dim=0)
        mixed = None
        for i, (norm, h) in enumerate(zip(self.norms, selected, strict=True)):
            term = norm(h) * weights[i].to(h.dtype)
            mixed = term if mixed is None else mixed + term
        return mixed


class QueryAttentionPool(nn.Module):
    """Length-invariant attention pooling over valid positions (weights sum to 1 regardless of length)."""

    def __init__(self, hidden_size: int = 768, dropout: float = 0.1):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not mask.any(dim=1).all():
            raise ValueError("Every item in attention pooling must have at least one valid position")
        scores = self.scorer(x).float().squeeze(-1)
        scores = scores.masked_fill(~mask.bool(), -1e9)
        attn = scores.softmax(dim=-1)
        return (x.float() * attn.unsqueeze(-1)).sum(dim=1)


class CrossChunkAggregator(nn.Module):
    """Cross-chunk global self-attention + document-level attention pooling (length-invariant)."""

    def __init__(self, hidden_size: int = 768, num_heads: int = 8, max_chunks: int = 64, dropout: float = 0.1):
        super().__init__()
        self.max_chunks = int(max_chunks)
        self.pos_emb = nn.Embedding(self.max_chunks, hidden_size)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.gamma1 = nn.Parameter(torch.full((hidden_size,), 0.1))
        self.ln2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Dropout(dropout),
        )
        self.gamma2 = nn.Parameter(torch.full((hidden_size,), 0.1))
        self.doc_pool = QueryAttentionPool(hidden_size, dropout=dropout)

    def forward(self, chunk_list: list[torch.Tensor]) -> torch.Tensor:
        device = chunk_list[0].device
        lengths = [len(c) for c in chunk_list]
        padded = pad_sequence(chunk_list, batch_first=True)
        c_max = padded.size(1)
        mask = torch.arange(c_max, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
        pos_ids = torch.arange(c_max, device=device).clamp_max(self.max_chunks - 1)
        x = padded.float() + self.pos_emb(pos_ids)[None, :, :]
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=~mask, need_weights=False)
        x = x + self.gamma1 * attn_out
        x = x + self.gamma2 * self.ffn(self.ln2(x))
        return self.doc_pool(x, mask)


class LinearClassifierHead(nn.Module):
    def __init__(self, hidden_size: int = 768, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(self.drop(self.norm(z.float()))).squeeze(-1)


class LogitNormClassifierHead(nn.Module):
    """Cosine-normalized bounded-temperature classifier eliminating OOD logit explosion."""

    def __init__(self, hidden_size: int = 768, init_scale: float = 8.0, min_scale: float = 1.0, max_scale: float = 20.0, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.empty(1, hidden_size))
        nn.init.normal_(self.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(1))
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        ratio = (float(init_scale) - self.min_scale) / max(1e-6, self.max_scale - self.min_scale)
        ratio = min(max(ratio, 1e-4), 1.0 - 1e-4)
        self.scale_logit = nn.Parameter(torch.tensor(math.log(ratio / (1.0 - ratio))))

    def effective_scale(self) -> torch.Tensor:
        return self.min_scale + (self.max_scale - self.min_scale) * torch.sigmoid(self.scale_logit)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_norm = F.normalize(self.drop(self.norm(z.float())), dim=-1, eps=1e-8)
        w_norm = F.normalize(self.weight.float(), dim=-1, eps=1e-8)
        cos = F.linear(z_norm, w_norm).squeeze(-1)
        return self.effective_scale() * cos + self.bias.float()


@dataclass
class ForwardOutput:
    logits: torch.Tensor
    z_inv: torch.Tensor


class CIRMv2Model(nn.Module):
    """CIRM-FND v2 Stage 0 model (strictly single-text zero-shot inference; no domain ID input).

    Lower layers [0..lora_start_layer-1] stay frozen and run under torch.no_grad() in eval mode
    (zero backward/recomputation cost, preserves low-level pretrained lexical/syntactic OOD geometry).
    Upper layers [lora_start_layer..N-1] carry trainable LoRA adapters and feed MultiLayerMix.
    """

    def __init__(
        self,
        encoder: nn.Module,
        pad_token_id: int,
        lora_start_layer: int = 6,
        lora_r: int = 24,
        lora_alpha: float = 48.0,
        lora_dropout: float = 0.1,
        mix_layers: int = 6,
        head_type: str = "logit_norm",
        logit_init_scale: float = 8.0,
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
        self.mix_layers = int(mix_layers)
        if self.num_encoder_layers - self.lora_start_layer < self.mix_layers:
            raise ValueError("mix_layers cannot exceed number of trainable upper layers")
        self.encoder_token_budget = int(encoder_token_budget)
        self.use_bf16 = bool(use_bf16)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.head_type = head_type

        self.lora_modules_count = inject_roberta_lora(
            self.encoder, start_layer=self.lora_start_layer, r=lora_r, alpha=lora_alpha, dropout=lora_dropout
        )
        self.layer_mix = MultiLayerMix(num_layers=self.mix_layers, hidden_size=self.hidden_size)
        self.chunk_pool = QueryAttentionPool(hidden_size=self.hidden_size, dropout=dropout)
        self.doc_agg = CrossChunkAggregator(hidden_size=self.hidden_size, num_heads=8, dropout=dropout)
        if head_type == "logit_norm":
            self.classifier = LogitNormClassifierHead(hidden_size=self.hidden_size, init_scale=logit_init_scale, dropout=dropout)
        elif head_type == "linear":
            self.classifier = LinearClassifierHead(hidden_size=self.hidden_size, dropout=dropout)
        else:
            raise ValueError(f"Unsupported head_type: {head_type}")

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen embeddings and lower layers deterministically in eval mode (no bottom dropout noise).
        if self.lora_start_layer > 0:
            self.encoder.embeddings.eval()
            for i in range(self.lora_start_layer):
                self.encoder.encoder.layer[i].eval()
        return self

    def _encode_lower_frozen(self, ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda and self.use_bf16):
                x = self.encoder.embeddings(input_ids=ids)
                ext_mask = self.encoder.get_extended_attention_mask(mask.long(), ids.shape)
                for i in range(self.lora_start_layer):
                    out = self.encoder.encoder.layer[i](x, attention_mask=ext_mask)
                    x = out[0] if isinstance(out, tuple) else out
        return x, ext_mask

    def _encode_upper_and_pool(self, lower_h: torch.Tensor, ext_mask: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=lower_h.is_cuda and self.use_bf16):
            x = lower_h
            top_states: list[torch.Tensor] = []
            for i in range(self.lora_start_layer, self.num_encoder_layers):
                out = self.encoder.encoder.layer[i](x, attention_mask=ext_mask)
                x = out[0] if isinstance(out, tuple) else out
                top_states.append(x)
            mixed = self.layer_mix(top_states)
            return self.chunk_pool(mixed, mask)

    def forward_chunks(self, batch_doc_chunks: list[list[list[int]]], device: torch.device) -> ForwardOutput:
        flat_chunks: list[list[int]] = []
        counts: list[int] = []
        for chunks in batch_doc_chunks:
            if not chunks:
                raise ValueError("Document must contain at least one chunk")
            counts.append(len(chunks))
            flat_chunks.extend(chunks)

        chunk_embs: list[torch.Tensor | None] = [None] * len(flat_chunks)
        chunk_lens = [len(c) for c in flat_chunks]
        for indices in length_buckets(chunk_lens, token_budget=self.encoder_token_budget):
            seqs = [torch.tensor(flat_chunks[i], dtype=torch.long) for i in indices]
            lens = torch.tensor([len(s) for s in seqs], device=device)
            ids = pad_sequence(seqs, batch_first=True, padding_value=self.pad_token_id).to(device, non_blocking=True)
            mask = torch.arange(ids.size(1), device=device)[None, :] < lens[:, None]
            lower_h, ext_mask = self._encode_lower_frozen(ids, mask)
            if self.training and torch.is_grad_enabled() and self.grad_checkpointing:
                pooled = checkpoint(self._encode_upper_and_pool, lower_h, ext_mask, mask, use_reentrant=False, preserve_rng_state=True)
            else:
                pooled = self._encode_upper_and_pool(lower_h, ext_mask, mask)
            for j, orig_idx in enumerate(indices):
                chunk_embs[orig_idx] = pooled[j]

        doc_chunk_tensors: list[torch.Tensor] = []
        pos = 0
        for cnt in counts:
            doc_chunk_tensors.append(torch.stack(chunk_embs[pos : pos + cnt], dim=0))
            pos += cnt

        z_inv = self.doc_agg(doc_chunk_tensors)
        logits = self.classifier(z_inv)
        return ForwardOutput(logits=logits, z_inv=z_inv)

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


def compute_stage0_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    d: torch.Tensor,
    num_domains: int,
    *,
    prior_adjust: bool = False,
    tau_prior: float = 1.0,
    domain_logit_offsets: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    equal_domain_loss: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage 0 objective: plain BCE vs exact de-confounded prior-adjusted equal-domain BCE."""
    y_f = y.float()
    if label_smoothing > 0.0:
        y_target = (1.0 - label_smoothing) * y_f + 0.5 * label_smoothing
    else:
        y_target = y_f

    train_logits = logits.float()
    if prior_adjust:
        if domain_logit_offsets is None:
            raise ValueError("domain_logit_offsets required when prior_adjust=True")
        train_logits = train_logits + float(tau_prior) * domain_logit_offsets[d.long()].float()

    per_sample = F.binary_cross_entropy_with_logits(train_logits, y_target, reduction="none")
    if equal_domain_loss:
        dom_losses = []
        for dom_id in range(num_domains):
            m = d == dom_id
            if m.any():
                dom_losses.append(per_sample[m].mean())
        if not dom_losses:
            raise RuntimeError("No valid source domains in batch")
        loss = torch.stack(dom_losses).mean()
        active_domains = len(dom_losses)
    else:
        loss = per_sample.mean()
        active_domains = int(torch.unique(d).numel())

    with torch.no_grad():
        raw_bce = F.binary_cross_entropy_with_logits(logits.float(), y_f).item()
    return loss, {
        "loss": float(loss.detach().item()),
        "raw_inv_bce": float(raw_bce),
        "inv_logit_std": float(logits.detach().float().std(unbiased=False).item()),
        "inv_logit_mean": float(logits.detach().float().mean().item()),
        "active_domains": active_domains,
    }


class TrainableEMA:
    """EMA over trainable parameters only (~25 MB) with step warmup."""

    def __init__(self, model: CIRMv2Model, decay: float = 0.995):
        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().clone().float() for name, p in model.named_parameters() if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: CIRMv2Model) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def cpu_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def state_dict(self) -> dict:
        return {"decay": self.decay, "updates": self.updates, "shadow": self.cpu_state_dict()}

    def load_state_dict(self, state: dict, device: torch.device) -> None:
        self.decay = float(state["decay"])
        self.updates = int(state["updates"])
        self.shadow = {k: v.to(device=device, dtype=torch.float32).clone() for k, v in state["shadow"].items()}


def average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not states:
        raise ValueError("Cannot average empty state list")
    keys = list(states[0].keys())
    out = {}
    for k in keys:
        acc = states[0][k].detach().float().clone()
        for s in states[1:]:
            acc.add_(s[k].detach().float())
        out[k] = acc.div_(len(states)).to(states[0][k].dtype)
    return out


def load_base_encoder(encoder_path, local_files_only: bool = True):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(encoder_path, local_files_only=local_files_only)
    encoder = AutoModel.from_pretrained(
        encoder_path, local_files_only=local_files_only, add_pooling_layer=False, attn_implementation="sdpa"
    )
    cfg = encoder.config
    offset = cfg.pad_token_id + 1 if cfg.model_type == "roberta" else 0
    if cfg.model_type not in {"bert", "roberta"}:
        raise ValueError(f"Unsupported encoder model_type: {cfg.model_type}")
    window = cfg.max_position_embeddings - offset
    special = tokenizer.num_special_tokens_to_add(pair=False)
    capacity = window - special
    if capacity != 510:
        raise ValueError(f"Expected 510 body-token capacity, got {capacity}")
    return encoder, tokenizer, window, capacity
