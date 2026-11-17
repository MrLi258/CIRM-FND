"""Explicit method loader, paired initialization and strict checkpoint identity."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

from .components import ARCHIVED_MODULES_PATH, CIRMHead, VARIANTS

CODE_ROOT = Path(__file__).resolve().parents[1]


def tensor_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def make_initialization(num_domains, seed=2021, h=768):
    # Local initialization RNG cannot advance the separate training/sampler RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        mask = CIRMHead("cirm_mask_uncond_v1", num_domains, h)
        torch.random.default_generator.manual_seed(seed)
        dual = CIRMHead("cirm_dual_uncond_v1", num_domains, h)
        mask_state = {k: v.detach().cpu().clone() for k, v in mask.state_dict().items()}
        dual_state = {k: v.detach().cpu().clone() for k, v in dual.state_dict().items()}
    common = {k: v for k, v in mask_state.items() if not k.startswith("mask_net.")}
    if any(not torch.equal(v, dual_state[k]) for k, v in common.items()):
        raise RuntimeError("Common initialization mismatch")
    return dict(seed=seed, num_domains=num_domains, h=h, common=common,
                mask={k: v for k, v in mask_state.items() if k.startswith("mask_net.")},
                dual={k: v for k, v in dual_state.items() if k.startswith(("content_mapping.", "domain_mapping."))})


def initialization_summary(initialization):
    return {**{k: initialization[k] for k in ("seed", "num_domains", "h")},
            "sha256": {k: tensor_digest(initialization[k]) for k in ("common", "mask", "dual")},
            "shared_domain_input_affines": True, "trained": False}


def load_variant(variant_id, num_domains, initialization=None, h=768, seed=2021):
    if variant_id not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant_id}")
    path = CODE_ROOT / "CIRM-FND/variants" / variant_id / "model.py"
    name = "cirm_attempts._variant_" + variant_id
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = module.Model(num_domains=num_domains, h=h)
    initialization = initialization or make_initialization(num_domains, seed, h)
    if initialization["num_domains"] != num_domains or initialization["h"] != h:
        raise ValueError("Initialization dimensions do not match configuration")
    part = "dual" if VARIANTS[variant_id][0] else "mask"
    head.load_state_dict({**initialization["common"], **initialization[part]}, strict=True)
    head.actual_module_file = str(path.resolve())
    head.initialization_identity = initialization_summary(initialization)
    return head


def source_identity(variant_id):
    paths = [CODE_ROOT / "CIRM-FND/variants" / variant_id / f for f in ("model.py", "loss.py")]
    paths += [CODE_ROOT / "cirm_attempts" / f for f in ("components.py", "loader.py", "adapter.py")]
    paths += [ARCHIVED_MODULES_PATH, CODE_ROOT / "finetune_fulltext/encoding.py"]
    return {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def checkpoint_identity(variant_id, config, source=None):
    return dict(variant_id=variant_id,
                config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                source=source if source is not None else source_identity(variant_id))


def load_checked_state(head, payload, expected_identity):
    if payload.get("identity") != expected_identity:
        raise ValueError("Checkpoint variant/config/source identity mismatch")
    if expected_identity.get("variant_id") != head.variant_id:
        raise ValueError("Checkpoint variant does not match destination head")
    head.load_state_dict(payload["head"], strict=True)
    return head
