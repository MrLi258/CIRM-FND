"""Ragged full-text groups, restored before computing a single batch loss."""

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from finetune_fulltext.encoding import Documents, buckets
from .components import ModelOutput


def forward_documents(head, docs, token_budget=4096, return_aux=True):
    tokens = docs.tokens
    if not tokens or any(len(x) == 0 for x in tokens):
        raise ValueError("No valid document group")
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    rows = [None] * len(tokens)
    for ix in buckets([len(x) for x in tokens], token_budget):
        h = pad_sequence([tokens[i] for i in ix], batch_first=True)
        a = torch.arange(h.shape[1], device=h.device)[None] < torch.tensor(
            [len(tokens[i]) for i in ix], device=h.device)[:, None]
        fn = lambda hidden, mask: head.forward_from_hidden(hidden, mask, return_aux)
        output = checkpoint(fn, h, a, use_reentrant=False) if torch.is_grad_enabled() else fn(h, a)
        for j, i in enumerate(ix):
            rows[i] = output, j
    return ModelOutput(torch.stack([o.logits[j] for o, j in rows]),
                       {key: torch.stack([o.aux[key][j] for o, j in rows]) for key in rows[0][0].aux})
