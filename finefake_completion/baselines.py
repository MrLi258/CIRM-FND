"""Full-text baselines. Preserve the archived ragged execution and complete-batch losses."""

from itertools import chain
import math
import torch
from torch import nn

from finetune_fulltext.runtime import load_archive
from finetune_fulltext.encoding import OnlineEncoder
from finetune_fulltext.heads import PackedHead
from finetune_fulltext.train import Model
from issue10.data import compute_metrics

load_archive()
from common.registry import build
from common.objectives import objective
from common.data import BalancedSampler


def tensors(model):
    # Includes non-persistent position IDs and token type IDs, unlike state_dict().
    return dict(chain(model.named_parameters(), model.named_buffers()))


def snapshot_state_dict(model, *, masters=False):
    params = dict(model.named_parameters())
    return {
        name: x.detach().to(
            device="cpu",
            copy=True,
            dtype=(
                torch.bfloat16
                if not masters and name.startswith("encoder.") and name in params and x.is_floating_point()
                else x.dtype
            ),
        )
        for name, x in tensors(model).items()
    }


@torch.no_grad()
def restore(model, state):
    dest = tensors(model)
    if dest.keys() != state.keys():
        raise ValueError("Incomplete parameter/buffer inventory")
    for name, x in dest.items():
        if state[name].shape != x.shape:
            raise ValueError(name)
        x.copy_(state[name])


class Baseline(nn.Module):
    output = Model.output
    trainable_state_dict = snapshot_state_dict
    load_trainable_state_dict = restore

    def __init__(self, cfg, encoder):
        super().__init__()
        self.kind = cfg["model_id"]
        self.cfg = cfg
        self.head = build(cfg)
        self.encoder = encoder

    def encode(self, chunks):
        # Undo only the temporary boundary tokens. OnlineEncoder rebuilds every window.
        return self.encoder([[token for piece in doc for token in piece[1:-1]] for doc in chunks])

    def loss(self, docs, y, d, scale):
        if set(d.tolist()) != set(range(5)):
            raise ValueError("Incomplete source domains")
        if self.kind == "mdfend":
            logits = self.output(docs, d).logits
            return nn.functional.binary_cross_entropy_with_logits(logits.float(), y.float()), {}
        return objective(PackedHead(self.head), docs, None, y, d, self.cfg, None, None, scale)


def make_encoder(path):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    enc = OnlineEncoder(path, dtype="bfloat16", token_budget=2048)
    return enc, enc.tokenizer, enc.window, enc.capacity


def optimizer(model, cfg):
    groups = {}
    for name, p in model.named_parameters():
        lr = cfg["encoder_lr"] if name.startswith("encoder.") else cfg["lr"]
        decay = 0.0 if p.ndim < 2 or name.endswith("bias") or "norm" in name.lower() else cfg["weight_decay"]
        groups.setdefault((lr, decay), []).append(p)
    return torch.optim.AdamW(
        [dict(params=p, lr=lr, weight_decay=wd) for (lr, wd), p in groups.items()], fused=True
    )


def step(model, opt, tr, ix, device, epoch_fraction):
    cfg = model.cfg
    model.train()
    opt.zero_grad(set_to_none=True)
    docs = model.encode([tr.doc_chunks[i] for i in ix])
    y = torch.tensor([tr.y[i] for i in ix], device=device)
    d = torch.tensor([tr.d[i] for i in ix], device=device)
    scale = min(1.0, max(0.0, (epoch_fraction - cfg["warmup_epochs"]) / cfg["ramp_epochs"]))
    loss, stats = model.loss(docs, y, d, scale)
    if not torch.isfinite(loss):
        raise FloatingPointError("Invalid baseline loss")
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
    opt.step()
    return dict(stats, loss=float(loss.detach()), scale=scale, grad_norm=float(norm))


@torch.no_grad()
def evaluate(model, data, device, *, split="source_val"):
    model.eval()
    logits = []
    for i in range(0, len(data.records), 16):
        d = torch.tensor(data.d[i : i + 16], device=device)
        if (split == "target_test" and not (d == -1).all()) or (split == "source_val" and (d < 0).any()):
            raise ValueError("Bad evaluation domain")
        docs = model.encode(data.doc_chunks[i : i + 16])
        logits.extend(model.output(docs, d).logits.float().cpu().tolist())
    if not all(map(math.isfinite, logits)):
        raise FloatingPointError("Nonfinite evaluation")
    rows = [
        dict(
            sample_id=r["sample_id"],
            domain=r["domain"],
            label=int(r["class_id"]),
            logit=z,
            p_fake=1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z)),
            prediction=int(z >= 0),
            body_tokens=n,
            split=split,
            doc_gates=None,
            **{k: r[k] for k in ("platform", "fine_grained_label") if k in r},
        )
        for r, z, n in zip(data.records, logits, data.body_lengths, strict=True)
    ]
    return compute_metrics(data.records, logits), rows, {}
