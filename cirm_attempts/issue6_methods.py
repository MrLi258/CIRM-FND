"""Issue #6 task revision 1. All groups and losses refer to a complete source batch."""

import hashlib
import importlib.util
import itertools
import math
from collections import defaultdict

import torch
from torch.nn import functional as F

from .components import CIRMHead
from .loader import CODE_ROOT, initialization_summary, load_variant, make_initialization


VARIANTS = {
    "R0": "cirm_dual_noalign_v1",
    "R1": "cirm_dual_cond_v1",
    "R2": "cirm_dual_cmmd_c_v1",
    "R3": "cirm_dual_cmmd_cez_v1",
}
LOCATIONS = {"R0": (), "R1": (), "R2": ("c",), "R3": ("c", "e_all", "z")}
ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0)


class AlignmentHead(CIRMHead):
    """Keep D's exact initialization keys, including its dormant adversary."""

    def __init__(self, cell, num_domains=8, h=768, **kwargs):
        super().__init__(VARIANTS["R1"], num_domains=num_domains, h=h, **kwargs)
        self.cell = cell
        self.variant_id = VARIANTS[cell]


def load_head(cell, num_domains, initialization=None, h=768, seed=2021):
    if cell == "R1":
        head = load_variant(VARIANTS[cell], num_domains, initialization, h, seed)
        head.cell = cell
        return head
    path = CODE_ROOT / "CIRM-FND/variants" / VARIANTS[cell] / "model.py"
    spec = importlib.util.spec_from_file_location("cirm_attempts._issue6_" + cell, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = module.Model(num_domains=num_domains, h=h)
    if initialization is None:
        initialization = make_initialization(num_domains, seed, h)
    if (initialization["num_domains"], initialization["h"]) != (num_domains, h):
        raise ValueError("Incompatible untrained D initialization")
    head.load_state_dict({**initialization["common"], **initialization["dual"]}, strict=True)
    head.actual_module_file = str(path.resolve())
    head.initialization_identity = initialization_summary(initialization)
    return head


def representations(output):
    return dict(c=output.aux["c"], e_all=output.aux["e"].flatten(1), z=output.aux["z"])


def calibration_indices(sample_ids, labels, domains):
    groups = defaultdict(dict)
    for i, (sid, label, domain) in enumerate(zip(sample_ids, labels, domains, strict=True)):
        if label not in (0, 1):
            raise ValueError("Expected binary source labels in calibration")
        groups[domain, int(label)].setdefault(str(sid), i)
    def key(sid):
        return hashlib.sha256(("2021|mmd-calibration|" + sid).encode("utf-8")).digest(), sid
    return [members[sid] for _, members in sorted(groups.items()) for sid in sorted(members, key=key)[:16]]


def _squared_distances(x):
    if x.ndim != 2 or not 1 <= len(x) <= 256:
        raise ValueError("Expected one logical batch/calibration block of up to 256 vectors")
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite representation before kernel computation")
    # Direct FP32 Euclidean differences avoid TF32 matmul and cancellation in
    # norms-minus-dot Gram formulas. torch.cdist does not materialize B x B x dim.
    x = x.float()
    distances = torch.cdist(x, x, p=2, compute_mode="donot_use_mm_for_euclid_dist").square()
    if not torch.isfinite(distances).all():
        raise FloatingPointError("Nonfinite squared Euclidean distance")
    return distances


def _off_diagonal(matrix):
    lower = torch.tril_indices(len(matrix), len(matrix), offset=-1, device=matrix.device)
    return matrix[lower[0], lower[1]]


@torch.no_grad()
def kernel_scales(representations):
    result = {}
    for name in ("c", "e_all", "z"):
        values = _off_diagonal(_squared_distances(representations[name]))
        positive = values[values > 0]
        if not len(positive):
            raise ValueError(f"Calibration has no positive off-diagonal distance for {name}")
        quantiles = torch.quantile(positive, positive.new_tensor([0., .25, .5, .75, 1.])).tolist()
        q = quantiles[2]
        if q <= 1e-12 or not math.isfinite(q):
            raise ValueError(f"Invalid frozen scale for {name}: {q}")
        result[name] = dict(q=q, positive_fraction=len(positive)/len(values),
                            zero_fraction=1-len(positive)/len(values), unordered_pairs=len(values),
                            positive_quantiles=dict(zip(("min","p25","median","p75","max"), quantiles)),
                            alphas=list(ALPHAS), sigma_squared=[alpha*q for alpha in ALPHAS])
    return result


def group_plan(labels, domains, sample_ids, num_domains):
    """Build group membership once for all three representations and expose coverage."""
    groups = defaultdict(list)
    for i, (y, d, sid) in enumerate(zip(labels, domains, sample_ids, strict=True)):
        if y not in (0, 1) or d not in range(num_domains):
            raise ValueError("Logical batch requires binary labels and valid mapped source domains")
        groups[int(y), int(d)].append(sid)
    valid = [[], []]
    counts = {}
    for y in range(2):
        for d in range(num_domains):
            ids = groups[y, d]
            unique = len(set(ids))
            counts[f"{y}:{d}"] = dict(positions=len(ids), unique_ids=unique,
                                       duplicate_rate=(1 - unique/len(ids)) if ids else None)
            if unique >= 2:
                valid[y].append(d)
    pairs = [list(itertools.combinations(v, 2)) for v in valid]
    return dict(groups=counts, valid_domains=valid, valid_pairs=pairs,
                valid_pair_count=[len(p) for p in pairs],
                missing_pair_count=[math.comb(num_domains, 2)-len(p) for p in pairs],
                positions=len(sample_ids), unique_ids=len(set(sample_ids)),
                duplicate_rate=1-len(set(sample_ids))/len(sample_ids), zero_step=not any(pairs))


def _kernel(distances, q):
    q = float(q)
    if not math.isfinite(q) or q <= 1e-12:
        raise ValueError("Expected positive calibrated q > 1e-12")
    widths = distances.new_tensor(ALPHAS).view(-1, 1, 1)
    bands = torch.exp((-0.5 / q) * distances.unsqueeze(0) / widths)
    return bands.mean(0), bands


@torch.no_grad()
def _kernel_stats(distances, kernel, bands, q):
    positive = _off_diagonal(distances)
    positive = positive[positive > 0]
    ratio = (float(torch.quantile(positive, .5)) / q) if len(positive) else 0.
    def extremes(k):
        values = _off_diagonal(k)
        if not len(values):
            return dict(low=None, high=None, either=None)
        low, high = (values < 1e-4).float().mean().item(), (values > .9999).float().mean().item()
        return dict(low=low, high=high, either=low+high)
    mean = extremes(kernel)
    return dict(scale_ratio=ratio, scale_drift=ratio < 1e-3 or ratio > 1e3,
                constant_representation=not len(positive), kernel_mean=mean,
                saturated=mean["either"] is not None and mean["either"] > .95,
                kernels={str(a): extremes(k) for a, k in zip(ALPHAS, bands, strict=True)})


def _conditional_mmd(kernel, rep, plan, membership, n_domains):
    # Sum by row and column group, dividing by both empirical group sizes.
    n_groups = 2 * n_domains
    sums = kernel.new_zeros(n_groups, len(kernel)).index_add(0, membership, kernel)
    sums = kernel.new_zeros(n_groups, n_groups).index_add(1, membership, sums)
    counts = torch.bincount(membership, minlength=n_groups).to(kernel.dtype).clamp_min(1)
    means = sums / counts[:, None] / counts[None, :]
    label_values = []
    raw_values = []
    for label, pairs in enumerate(plan["valid_pairs"]):
        if not pairs:
            continue
        idx = torch.tensor(pairs, device=kernel.device) + label * n_domains
        a, b = idx.unbind(1)
        raw = means[a, a] + means[b, b] - 2 * means[a, b]
        if not torch.isfinite(raw).all() or (raw < -1e-6).any():
            raise FloatingPointError(f"Invalid raw MMD for label {label}: {raw.detach().tolist()}")
        raw_values.append(raw.detach().mean())
        label_values.append(raw.clamp_min(0).mean())
    if not label_values:
        zero = rep.sum() * 0
        return zero, zero.detach()
    return torch.stack(label_values).mean(), torch.stack(raw_values).mean()


def objective(head, output, y, d, sample_ids, scale, q, epoch_end=False):
    if not len(y) or y.shape != output.logits.shape or y.shape != d.shape or len(y) != len(sample_ids):
        raise ValueError("Expected matching nonempty complete logical batch")
    if not 0 <= scale <= 1:
        raise ValueError("Invalid auxiliary warmup")
    cell = head.cell
    plan = group_plan(y.detach().tolist(), d.detach().tolist(), list(sample_ids), head.num_domains)
    parts = {"cls": F.binary_cross_entropy_with_logits(output.logits.float(), y.float()),
             "domain_specific": F.cross_entropy(head.specific(output.aux["u"]).float(), d.long())}
    weighted_s = .1 * scale * parts["domain_specific"]
    parts["weighted_domain_specific"] = weighted_s
    total = parts["cls"] + weighted_s
    if cell == "R1":
        parts["domain_adv"] = F.cross_entropy(head.invariant(output.aux["c"], y).float(), d.long())
        parts["weighted_domain_adv"] = .1 * scale * parts["domain_adv"]
        total = total + parts["weighted_domain_adv"]
    reps = representations(output)
    active = LOCATIONS[cell]
    membership = y.long() * head.num_domains + d.long()
    for name in reps if epoch_end else active:
        rep = reps[name] if name in active else reps[name].detach()
        distances = _squared_distances(rep)
        kernel, bands = _kernel(distances, q[name])
        if name in active:
            val, raw = _conditional_mmd(kernel, rep, plan, membership, head.num_domains)
            parts["mmd_" + name] = val
            parts["raw_mmd_" + name] = raw
        if epoch_end:
            plan.setdefault("kernel", {})[name] = _kernel_stats(distances, kernel, bands, q[name])
    if active:
        parts["mmd"] = torch.stack([parts["mmd_" + name] for name in active]).mean()
        parts["weighted_mmd"] = .1 * scale * parts["mmd"]
        total = total + parts["weighted_mmd"]
    parts["total"] = total
    return total, parts, plan


def _gradient_blocks(model):
    head = model.head
    blocks = {"encoder_last": model.encoder.encoder.encoder.layer[-1],
              "content_mapping": head.content_mapping, "domain_mapping": head.domain_mapping,
              "router": head.router, "specific": head.specific,
              "invariant": head.invariant, "classifier": head.classifier}
    blocks.update({f"expert_{i}": expert for i, expert in enumerate(head.experts)})
    return blocks


def _audit_fingerprint(output, parts):
    # Byte equality of every main-chain quantity (including per-expert outputs)
    # detects accidental resampling or advance of the encoder's dropout stream.
    tensors = {"logits":output.logits, **output.aux}
    hashes = {k: hashlib.sha256(v.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
              for k,v in tensors.items()}
    return {"tensor_sha256":hashes, "loss_parts":{k:float(v.detach()) for k,v in parts.items()}}


def compare_audit_forward(output, parts, reference):
    actual = _audit_fingerprint(output, parts)
    if actual["tensor_sha256"] != reference["tensor_sha256"]:
        raise RuntimeError("Smoke gradient replay changed dropout, logits or main-chain representations")
    differences = {}
    for key, value in actual["loss_parts"].items():
        expected = reference["loss_parts"][key]
        difference = abs(value-expected)
        if difference == 0:
            continue
        # CUDA group index_add uses unordered FP32 sums. Keep the unchanged
        # section 6 FP32 bound only for quantities derived from that sum; BCE,
        # domain CE, weights and every representation must agree bit-for-bit.
        kernel_dependent = "mmd" in key or key=="total" and "mmd" in parts
        if not kernel_dependent or not math.isclose(value, expected, rel_tol=1e-4, abs_tol=1e-5):
            raise RuntimeError(f"Smoke gradient replay changed {key}: {value} vs {expected}")
        differences[key] = difference
    return differences


def replay_gradient_audit(model, forward_parts):
    """Measure gradients of the same counted logical batch without retaining its graph.

    Recreate the graph per loss with the current pre-step torch RNG. Each ordinary
    backward frees checkpointed activations as in training. No optimizer step,
    sampler draw, parameter update or advancement of training RNG occurs here.
    """
    blocks = _gradient_blocks(model)
    device = next(model.parameters()).device
    fork_devices = [device.index] if device.type=="cuda" else []
    keys = ["cls", "domain_specific"]
    if model.head.cell == "R1":
        keys.append("domain_adv")
    keys.extend("mmd_"+name for name in LOCATIONS[model.head.cell])
    keys.append("weighted_aux")
    reference = {}
    result = {}

    def measure_component(key):
        # This local scope drops the entire per-component graph before the next
        # replay. An unused branch may otherwise keep checkpoint closures live.
        output, parts = forward_parts()
        if not reference:
            reference.update(_audit_fingerprint(output, parts))
            reference["replays"] = {}
        reference["replays"][key] = compare_audit_forward(output, parts, reference)
        value = (sum(v for k,v in parts.items() if k.startswith("weighted_"))
                 if key=="weighted_aux" else parts[key])
        value.backward()
        norms = {}
        for name, block in blocks.items():
            grads = [p.grad.detach().float().norm() for p in block.parameters() if p.grad is not None]
            if grads:
                norms[name] = torch.stack(grads).norm().item()
        return norms

    for key in keys:
        model.zero_grad(set_to_none=True)
        try:
            # The source records, frozen sampler indices and tokenizer are fixed.
            # Train-mode stochasticity in this network is exclusively torch RNG.
            with torch.random.fork_rng(devices=fork_devices):
                result[key] = measure_component(key)
        finally:
            model.zero_grad(set_to_none=True)
    result["weighted_aux_to_bce_norm_ratio"] = {
        name: result["weighted_aux"].get(name, 0.)/base if base > 0 else None
        for name, base in result["cls"].items()}
    return result, reference


def _reference_alignment(rep, y, d, sample_ids, n_domains, q):
    """Independent CPU FP64 scalar and analytic gradient, just for real smoke evidence."""
    x = rep.detach().cpu().reshape(len(rep), -1).double()
    squared = x.square().sum(1)
    distance = (squared[:, None] + squared[None, :] - 2 * (x @ x.T)).clamp_min_(0)
    distance.fill_diagonal_(0)
    bands = torch.stack([torch.exp(-distance / (2*a*q)) for a in ALPHAS])
    kernel = bands.mean(0)
    # K_ij' = -mean_alpha(K_ij^(alpha)/(2*alpha*q)) w.r.t. squared distance.
    derivative = -torch.stack([k/(2*a*q) for a,k in zip(ALPHAS,bands,strict=True)]).mean(0)
    values, matrices = [], []
    for label in (0,1):
        idx = [[i for i in range(len(x)) if y[i] == label and d[i] == domain] for domain in range(n_domains)]
        idx = [ix for ix in idx if len({sample_ids[i] for i in ix}) >= 2]
        pairs = list(itertools.combinations(idx,2))
        if not pairs:
            continue
        matrix = torch.zeros_like(distance)
        cls_total = 0.
        for a,b in pairs:
            # Biased empirical kernel means evaluated directly by indexing each block.
            raw = kernel[a][:,a].mean() + kernel[b][:,b].mean() - 2*kernel[a][:,b].mean()
            if raw.item() < -1e-8:
                raise FloatingPointError(f"Negative empirical MMD in FP64 reference: {raw.item()}")
            if raw >= 0:
                coeff = x.new_zeros(len(x))
                coeff[a], coeff[b] = 1/len(a), -1/len(b)
                matrix += torch.outer(coeff,coeff)
                cls_total += raw.item()
        values.append(cls_total/len(pairs))
        matrices.append(matrix/len(pairs))
    if not values:
        return 0., torch.zeros_like(x)
    pair_derivative = torch.stack(matrices).mean(0) * derivative
    gradient = 4 * (x * pair_derivative.sum(1,keepdim=True) - pair_derivative @ x)
    return sum(values)/len(values), gradient


def _error(observed, expected):
    expected = expected.detach().double().cpu()
    observed = observed.detach().double().cpu()
    difference = observed - expected
    torch.testing.assert_close(observed, expected, rtol=1e-4, atol=1e-5)
    return {"max_abs": difference.abs().max().item(), "l2": difference.norm().item(),
            "reference_l2": expected.norm().item()}


def smoke_equivalence(model, docs, output, parts, y, d, sample_ids, q):
    """One already-counted s=1 batch. No new encoder calls, RNG draws or optimizer steps."""
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.checkpoint import checkpoint

    head = model.head
    count = len(y)
    result = {"source_batch_size": count, "backend": str(output.logits.device),
              "atol": 1e-5, "rtol": 1e-4, "full_logical_mmd": {},
              "scope": "BF16-encoder-origin activations, FP32 downstream; identical already-encoded hidden states and dropout realization; separate CPU regression checks full-batch assembly. No second encoder pass."}
    labels, domains = y.tolist(), d.tolist()
    for name in LOCATIONS[head.cell]:
        rep = output.aux["e" if name == "e_all" else name]
        actual = parts["mmd_"+name]
        grad, = torch.autograd.grad(actual, rep, retain_graph=True)
        ref, ref_grad = _reference_alignment(rep, labels, domains, sample_ids, head.num_domains, q[name])
        result["full_logical_mmd"][name] = {
            "objective": _error(actual, torch.tensor(ref,dtype=torch.float64)),
            "representation_gradient": _error(grad.reshape(count,-1), ref_grad)}
    # Direct and checkpointed copies of the same small downstream block share the
    # very same source activations. Shortest whole documents keep this comparison
    # bounded even when the real logical batch contains a very long document.
    rows = sorted(range(count), key=lambda i: (len(docs.tokens[i]),i))[:2]
    hidden = pad_sequence([docs.tokens[i].detach() for i in rows], batch_first=True).requires_grad_()
    mask = torch.arange(hidden.shape[1],device=hidden.device)[None] < torch.tensor(
        [len(docs.tokens[i]) for i in rows], device=hidden.device)[:,None]
    def logits(x,m):
        return head.forward_from_hidden(x,m).logits
    plain = logits(hidden,mask)
    checked = checkpoint(logits,hidden,mask,use_reentrant=False,preserve_rng_state=True)
    labels_subset = y[rows].float()
    inputs = (hidden, *head.parameters())
    plain_loss = F.binary_cross_entropy_with_logits(plain,labels_subset)
    recomputed_loss = F.binary_cross_entropy_with_logits(checked,labels_subset)
    direct_grads = torch.autograd.grad(plain_loss,inputs,allow_unused=True)
    replay_grads = torch.autograd.grad(recomputed_loss,inputs,allow_unused=True)
    errors = {}
    keys = ["encoder_output", *(key for key,_ in head.named_parameters())]
    for key, a, b in zip(keys,replay_grads,direct_grads,strict=True):
        if (a is None) != (b is None):
            raise RuntimeError("Recomputation changed the direct gradient path to " + key)
        if a is not None:
            errors[key] = _error(a,b)
    result["downstream_checkpoint_replay"] = {
        "whole_document_ids":[sample_ids[i] for i in rows], "lengths":[len(docs.tokens[i]) for i in rows],
        "logits":_error(checked,plain), "bce":_error(recomputed_loss,plain_loss), "gradient_errors":errors}
    return result
