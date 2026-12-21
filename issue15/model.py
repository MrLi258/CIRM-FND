"""A0 uses the G1 document path with a router-free encoder bucket."""

import torch
from torch import nn
from issue10.stage1_model import AnchoredLoRALinear
from issue10.model import CrossChunkAggregator, LinearClassifierHead, MultiLayerMix, QueryAttentionPool
from issue10.stage2b_model import CIRMv2Stage2BModel, is_adapter
from issue10.stage2b_runner import build_stage2b_model


class PlainLoRA(CIRMv2Stage2BModel):
    def __init__(self, enc, pad, cfg, grad_checkpointing):
        # Initialize the common pooling modules directly so no MoE is constructed.
        nn.Module.__init__(self)
        self.encoder = enc.requires_grad_(False)
        enc.embeddings.eval()
        self.pad_token_id = pad
        self.hidden_size = h = enc.config.hidden_size
        self.num_encoder_layers = len(enc.encoder.layer)
        self.grad_checkpointing = grad_checkpointing
        for key in (
            "unfreeze_top_layers",
            "long_checkpoint_tokens",
            "tr_weight",
            "mix_layers",
            "moe_start_layer",
            "encoder_token_budget",
            "use_bf16",
            "top_k",
            "num_experts",
        ):
            setattr(self, key, cfg[key])
        self._l2sp_names, self._l2sp_refs = [], {}
        self.moe_adapters, self.attn_adapters, self.ffn_adapters = [], [], []
        for layer in enc.encoder.layer[self.moe_start_layer :]:
            for owner, name in [(layer.attention.self, n) for n in ("query", "key", "value")] + [
                (layer.attention.output, "dense")
            ]:
                mod = AnchoredLoRALinear(
                    getattr(owner, name), cfg["r_attn"], cfg["alpha_attn"], cfg["lora_dropout"]
                )
                setattr(owner, name, mod)
                self.attn_adapters.append(mod)
            for owner in (layer.intermediate, layer.output):
                owner.dense = AnchoredLoRALinear(
                    owner.dense, cfg["r_ffn"], cfg["alpha_ffn"], cfg["lora_dropout"]
                )
                self.ffn_adapters.append(owner.dense)
        self.layer_mix = MultiLayerMix(num_layers=self.mix_layers, hidden_size=h)
        self.chunk_pool = QueryAttentionPool(hidden_size=h, dropout=cfg["dropout"])
        self.doc_agg = CrossChunkAggregator(hidden_size=h, num_heads=8, dropout=cfg["dropout"])
        self.classifier = LinearClassifierHead(hidden_size=h, dropout=cfg["dropout"])
        self.set_drop_adapters(False)

    def set_drop_adapters(self, drop):
        super().set_drop_adapters(drop)
        for mod in self.ffn_adapters:
            mod._drop_adapters = drop

    def _encode_chunk_bucket_core(self, ids, mask):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda and self.use_bf16):
            with torch.no_grad():
                x = self.encoder.embeddings(input_ids=ids)
                ext = self.encoder.get_extended_attention_mask(mask.long(), ids.shape)
            states = []
            for i, layer in enumerate(self.encoder.encoder.layer):
                out = layer(x, attention_mask=ext)
                x = out[0] if isinstance(out, tuple) else out
                if i >= self.num_encoder_layers - self.mix_layers:
                    states.append(x)
            pooled = self.chunk_pool(self.layer_mix(states), mask)
        for mod in self.attn_adapters + self.ffn_adapters:
            mod._last_tr = None
        zero = x.new_zeros((), dtype=torch.float32)
        return pooled, zero, zero, zero.new_empty((len(ids), 0)), zero.new_empty((0, 0))


def build_model(enc, tok, cfg, device, *, grad_checkpointing=False):
    if len(enc.encoder.layer) != 12 or cfg["unfreeze_top_layers"] != 0:
        raise ValueError("Expected twelve frozen layers")
    if cfg["ffn_mode"] == "single_lora_r32":
        model = PlainLoRA(enc, tok.pad_token_id, cfg, grad_checkpointing).to(device)
    elif cfg["ffn_mode"] == "moe":
        model = build_stage2b_model(enc, tok, cfg, device, grad_checkpointing=grad_checkpointing)
    else:
        raise ValueError("Unsupported FFN mode")
    if any(p.requires_grad != is_adapter(n) for n, p in model.encoder.named_parameters()):
        raise RuntimeError("Backbone freeze mismatch")
    return model


def counts(model):
    result = model.parameter_counts()
    if model.moe_adapters:
        all_ffn = sum(m.lora_a.numel() + m.lora_b.numel() for m in model.moe_adapters)
        router = result["moe_adapter_params"] - all_ffn
        active = all_ffn * model.top_k // model.num_experts
    else:
        active = all_ffn = sum(m.lora_a.weight.numel() + m.lora_b.weight.numel() for m in model.ffn_adapters)
        router = 0
    return dict(
        **result,
        ffn_lora_total=all_ffn,
        ffn_lora_active_per_token=active,
        router_params=router,
        active_trainable_including_router=result["trainable"] - all_ffn + active,
    )
