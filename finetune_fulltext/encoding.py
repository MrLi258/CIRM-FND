"""Encode every body token with the original pretrained positional window."""

from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint


@dataclass
class Documents:
    tokens: list

    @property
    def lengths(self):
        return [len(t) for t in self.tokens]

    def packed(self):
        return torch.cat(self.tokens)


def buckets(lengths, token_budget=4096, max_batch=32):
    """Length-aware execution only; restore the logical batch order before loss."""
    current = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if current and (len(current) >= max_batch or lengths[current[0]] * (len(current) + 1) > token_budget):
            yield current
            current = []
        current.append(i)
    if current:
        yield current


class OnlineEncoder(torch.nn.Module):
    def __init__(self, path, dtype="bfloat16", token_budget=2048):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(
            path, local_files_only=True, add_pooling_layer=False, attn_implementation="sdpa"
        )
        config = self.encoder.config
        # RoBERTa starts valid position indices at pad_token_id + 1.
        offset = config.pad_token_id + 1 if config.model_type == "roberta" else 0
        if config.model_type not in {"bert", "roberta"}:
            raise ValueError(f"Unsupported position convention: {config.model_type}")
        self.window = config.max_position_embeddings - offset
        self.special = self.tokenizer.num_special_tokens_to_add(pair=False)
        self.capacity = self.window - self.special
        self.token_budget = token_budget
        self.dtype = dtype

    def tokenize(self, texts):
        ids = []
        for i in range(0, len(texts), 128):
            ids.extend(self.tokenizer(
                texts[i:i + 128], add_special_tokens=False, truncation=False, verbose=False,
            )["input_ids"])
        return ids

    def windows(self, document):
        """Preserve one document BOS/EOS; use temporary boundaries in internal chunks."""
        chunks = [document[i:i + self.capacity] for i in range(0, len(document), self.capacity)] or [[]]
        result = []
        for i, chunk in enumerate(chunks):
            ids = self.tokenizer.build_inputs_with_special_tokens(chunk)
            if self.special != 2 or len(ids) != len(chunk) + 2 or ids[1:-1] != chunk:
                raise ValueError("Unexpected single-sequence tokenizer boundary format")
            result.append((ids, int(i != 0), len(ids) - int(i != len(chunks) - 1)))
        return result

    def _encode(self, ids, mask):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda and self.dtype == "bfloat16"):
            return self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state

    def forward(self, documents):
        device = next(self.encoder.parameters()).device
        pieces = [piece for doc in documents for piece in self.windows(doc)]
        counts = [max(1, (len(doc) + self.capacity - 1) // self.capacity) for doc in documents]
        out = [None] * len(pieces)
        for indices in buckets([len(p[0]) for p in pieces], self.token_budget):
            seq = [torch.tensor(pieces[i][0], dtype=torch.long) for i in indices]
            lengths = torch.tensor([len(ids) for ids in seq], device=device)
            ids = pad_sequence(seq, batch_first=True, padding_value=self.tokenizer.pad_token_id).to(device)
            mask = torch.arange(ids.shape[1], device=device)[None, :] < lengths[:, None]
            # Recompute each encoder microbatch in backward. No gradient accumulation
            # over losses: all tokens still belong to a single downstream logical batch.
            hidden = (checkpoint(self._encode, ids, mask, use_reentrant=False)
                      if self.training and torch.is_grad_enabled() else self._encode(ids, mask))
            for j, i in enumerate(indices):
                _, start, end = pieces[i]
                out[i] = hidden[j, start:end]
        docs = []
        pos = 0
        for count in counts:
            docs.append(torch.cat(out[pos:pos + count]).float())
            pos += count
        if [len(v) for v in docs] != [len(doc) + self.special for doc in documents]:
            raise RuntimeError("Full-text token coverage mismatch")
        return Documents(docs)
