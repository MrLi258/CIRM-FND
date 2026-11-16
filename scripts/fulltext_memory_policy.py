"""Execution-only activation retention; keep the sealed encoder batch shapes."""

from contextlib import contextmanager

import torch

GIB = 2**30


@contextmanager
def retain_activations(token_limit, reserve_gib, counters):
    from finetune_fulltext import encoding

    original = encoding.checkpoint
    remaining = token_limit

    def dispatch(fn, ids, mask, **kw):
        nonlocal remaining
        size = ids.numel()
        if size <= remaining and ids.is_cuda:
            free, _ = torch.cuda.mem_get_info(ids.device)
            allocated = torch.cuda.memory_allocated(ids.device)
            reserved = torch.cuda.memory_reserved(ids.device)
            reusable = max(0, reserved - allocated - GIB)
            if free + reusable >= reserve_gib * GIB:
                remaining -= size
                counters["retained_tokens"] += size
                return fn(ids, mask)
        counters["recomputed_tokens"] += size
        return original(fn, ids, mask, **kw)

    encoding.checkpoint = dispatch
    try:
        yield
    finally:
        encoding.checkpoint = original
