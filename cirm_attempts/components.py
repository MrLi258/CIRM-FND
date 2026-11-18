"""Issue #3 heads and loss; no counterfactual path or label-dependent inference."""

import copy
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


# Load this dependency by its actual file, without mutating the legacy common
# package or binding data paths. It contains only tensor modules.
ARCHIVED_MODULES_PATH = (Path(__file__).resolve().parents[1] /
                         "reports/dual_domain_20261112/runtime_source/common/modules.py")
_name = "cirm_attempts._locked_tensor_modules"
if _name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_name, ARCHIVED_MODULES_PATH)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_name] = _module
    _spec.loader.exec_module(_module)
else:
    _module = sys.modules[_name]
ModelOutput, TextCNN, mean_pool, mlp, grl = (
    _module.ModelOutput, _module.TextCNN, _module.mean_pool, _module.mlp, _module.grl)

VARIANTS = {
    "cirm_mask_uncond_v1": (False, False),
    "cirm_dual_uncond_v1": (True, False),
    "cirm_mask_cond_v1": (False, True),
    "cirm_dual_cond_v1": (True, True),
}


class ConditionalDomainHead(nn.Module):
    """Two cloned input affines and one shared output; one CE over the batch."""

    def __init__(self, legacy, conditional):
        super().__init__()
        self.domain_input_layers = nn.ModuleList([copy.deepcopy(legacy[0]), copy.deepcopy(legacy[0])])
        self.domain_output_layer = copy.deepcopy(legacy[2])
        self.conditional = conditional

    def forward(self, c, y=None, reverse=True):
        if self.conditional:
            if y is None or y.shape != (len(c),) or not ((y == 0) | (y == 1)).all():
                raise ValueError("Conditional source adversary requires binary source labels [B]")
            condition = F.one_hot(y.long(), num_classes=2).to(c.dtype)
        else:
            condition = c.new_tensor([1.0, 0.0]).expand(len(c), -1)
        rho = grl(c) if reverse else c
        h0, h1 = [layer(rho) for layer in self.domain_input_layers]
        hidden = F.relu(condition[:, :1] * h0 + condition[:, 1:] * h1)
        return self.domain_output_layer(hidden)


class CIRMHead(nn.Module):
    def __init__(self, variant_id, num_domains=8, h=768, counterfactual=False, **kwargs):
        super().__init__()
        if variant_id not in VARIANTS:
            raise ValueError(f"Unknown Issue #3 variant: {variant_id}")
        if counterfactual or any(kwargs.get(k, 0) for k in ("route", "prediction", "specialization")):
            raise ValueError("Issue #3 disables counterfactual/consistency/specialization; dual+legacy CF is invalid")
        if kwargs:
            raise ValueError(f"Unsupported head options: {sorted(kwargs)}")
        dual, conditional = VARIANTS[variant_id]
        self.variant_id, self.num_domains, self.h = variant_id, num_domains, h
        self.dual, self.conditional = dual, conditional
        # Preserve the legacy construction order for the common initialization.
        self.mask_net = nn.Sequential(nn.Linear(h, 128), nn.Tanh(), nn.Linear(128, 1))
        self.router = mlp(h, 128, 5)
        self.experts = nn.ModuleList(TextCNN(h) for _ in range(5))
        self.classifier = nn.Linear(320, 1)
        self.specific = mlp(h, 128, num_domains)
        legacy_invariant = mlp(h, 128, num_domains)
        self.invariant = ConditionalDomainHead(legacy_invariant, conditional)
        if dual:
            del self.mask_net
            self.content_mapping, self.domain_mapping = nn.Linear(h, h), nn.Linear(h, h)
            for layer in (self.content_mapping, self.domain_mapping):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def token_views(self, h, attention_mask):
        if h.ndim != 3 or attention_mask.shape != h.shape[:2] or h.shape[-1] != self.h:
            raise ValueError("Expected H [B,L,h] and attention_mask [B,L]")
        if len(h) == 0 or h.shape[1] == 0:
            raise ValueError("No valid document group")
        a = attention_mask.bool()
        if not (a[:, 1:] <= a[:, :-1]).all():
            raise ValueError("Right padding required")
        if not a.any(1).all():
            raise ValueError("Every document must contain at least one valid token")
        h = h * a.unsqueeze(-1)
        if self.dual:
            hc = F.relu(self.content_mapping(h)) * a.unsqueeze(-1)
            hs = F.relu(self.domain_mapping(h)) * a.unsqueeze(-1)
        else:
            mask = self.mask_net(h).sigmoid() * a.unsqueeze(-1)
            hc, hs = mask * h, (1 - mask) * h
        return hc, hs

    def forward_from_hidden(self, h, attention_mask, return_aux=False):
        a = attention_mask.bool()
        hc, hs = self.token_views(h, a)
        c, u = mean_pool(hc, a), mean_pool(hs, a)
        g = self.router(c).softmax(-1)
        e = torch.stack([expert(hc, a) for expert in self.experts], 1)
        z = (g.unsqueeze(-1) * e).sum(1)
        aux = {}
        if return_aux:
            maximum = hc.masked_fill(~a.unsqueeze(-1), float("-inf")).amax(1)
            aux = dict(c=c, u=u, g=g, e=e, z=z, hc_summary=torch.cat((c, maximum), -1))
        return ModelOutput(self.classifier(z).squeeze(-1), aux)

    def forward(self, h, attention_mask, return_aux=False):
        return self.forward_from_hidden(h, attention_mask, return_aux)


def objective(head, output, y, d, scale=1.0):
    """One mean objective over an entire logical batch; no random draws."""
    if len(y) == 0 or y.shape != output.logits.shape or d.shape != y.shape:
        raise ValueError("Nonempty matching logical batch required")
    if not ((y == 0) | (y == 1)).all() or not ((d >= 0) & (d < head.num_domains)).all():
        raise ValueError("Only binary labels and mapped source domains may enter training")
    if not 0 <= float(scale) <= 1:
        raise ValueError("Auxiliary scale must be in [0,1]")
    cls = F.binary_cross_entropy_with_logits(output.logits.float(), y.float())
    specific = F.cross_entropy(head.specific(output.aux["u"]).float(), d.long())
    adversary = F.cross_entropy(head.invariant(output.aux["c"], y).float(), d.long())
    ws, wa = scale * 0.1 * specific, scale * 0.1 * adversary
    total = cls + ws + wa
    return total, dict(cls=cls, domain_specific=specific, domain_adv=adversary,
                       weighted_domain_specific=ws, weighted_domain_adv=wa, total=total)
