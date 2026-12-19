"""Source-only label-stratified domain-distinctive token lexicon & counterfactual masking for Stage 1."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict

from .data import TokenizedSplit


def build_source_domain_lexicon(
    tr_split: TokenizedSplit,
    tokenizer,
    *,
    top_k: int = 400,
    min_df: int = 15,
    max_global_df_frac: float = 0.55,
) -> dict:
    """Select domain-identifying vocabulary token IDs strictly from source_train.

    Uses label-stratified within-class domain log-odds:
        score(t) = 0.5 * score_within(t | y=0) + 0.5 * score_within(t | y=1)
    so tokens that distinguish source domains *within the same veracity class*
    (e.g., medical/political/celebrity topic nouns) rank highest while universal
    veracity cues (correlated with y across domains) are preserved.
    """
    if tr_split.split_info.get("split") not in (None, "source_train"):
        raise ValueError(f"Domain lexicon must be built strictly from source_train, got {tr_split.split_info.get('split')!r}")
    if "split_dir" in tr_split.split_info and "ids_sha256" in tr_split.split_info:
        from pathlib import Path
        from .status_io import sha

        tr_ids = Path(tr_split.split_info["split_dir"]) / "source_train.ids"
        if not tr_ids.is_file() or sha(tr_ids) != tr_split.split_info["ids_sha256"]:
            raise ValueError("Domain lexicon ids_sha256 does not match source_train.ids; non-train split forbidden")
    if any(r["domain"] not in tr_split.domain_mapping for r in tr_split.records):
        raise ValueError("Target or unknown domain detected in domain lexicon input")

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    num_domains = len(tr_split.domain_mapping)
    if num_domains < 2:
        raise ValueError("Need at least 2 source domains to compute domain-distinctive lexicon")

    n_docs = len(tr_split.records)
    global_df: Counter[int] = Counter()
    # df_by_yd[(y, d)][tid] = number of docs in (y, d) containing tid
    df_by_yd: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    n_by_yd: Counter[tuple[int, int]] = Counter()

    for chunks, yi, di in zip(tr_split.doc_chunks, tr_split.y, tr_split.d, strict=True):
        n_by_yd[(yi, di)] += 1
        uniq: set[int] = set()
        for ch in chunks:
            for tid in ch:
                if tid not in special_ids:
                    uniq.add(tid)
        for tid in uniq:
            global_df[tid] += 1
            df_by_yd[(yi, di)][tid] += 1

    max_df = int(n_docs * max_global_df_frac)
    scored: list[tuple[float, int]] = []

    for tid, gdf in global_df.items():
        if gdf < min_df or gdf > max_df:
            continue
        # Skip single-character pure ASCII/CJK punctuation tokens
        tok_str = tokenizer.convert_ids_to_tokens(tid)
        clean_tok = (tok_str or "").replace("Ġ", "").replace("##", "").strip()
        if not clean_tok or all(not ch.isalnum() for ch in clean_tok):
            continue

        class_scores = []
        for yi in (0, 1):
            dom_rates = []
            for di in range(num_domains):
                nd = n_by_yd[(yi, di)]
                if nd <= 0:
                    continue
                cnt = df_by_yd[(yi, di)].get(tid, 0)
                dom_rates.append((cnt, nd))
            if len(dom_rates) < 2:
                continue
            tot_cnt = sum(c for c, _ in dom_rates)
            tot_n = sum(n for _, n in dom_rates)
            best_odds = 0.0
            for c, n in dom_rates:
                other_c = tot_cnt - c
                other_n = max(1, tot_n - n)
                p_in = (c + 1.0) / (n + 2.0)
                p_out = (other_c + 1.0) / (other_n + 2.0)
                odds = abs(math.log(p_in / p_out))
                if odds > best_odds:
                    best_odds = odds
            class_scores.append(best_odds)

        if not class_scores:
            continue
        support_w = math.sqrt(min(gdf, 500) / 500.0)
        score = (sum(class_scores) / len(class_scores)) * support_w
        if score > 0.0:
            scored.append((score, tid))

    scored.sort(key=lambda x: (-x[0], x[1]))
    selected = scored[:top_k]
    token_ids = [tid for _, tid in selected]
    preview = [
        {"id": tid, "token": tokenizer.convert_ids_to_tokens(tid), "score": round(sc, 4), "df": int(global_df[tid])}
        for sc, tid in selected[:40]
    ]
    lex_sha = hashlib.sha256(json.dumps(token_ids).encode("utf-8")).hexdigest()
    return {
        "source_split": "source_train",
        "source_manifest_sha256": tr_split.split_info["manifest_sha256"],
        "top_k_requested": int(top_k),
        "selected_count": len(token_ids),
        "min_df": int(min_df),
        "max_global_df_frac": float(max_global_df_frac),
        "lexicon_sha256": lex_sha,
        "token_ids": token_ids,
        "top40_preview": preview,
    }


def mask_domain_tokens(
    doc_chunks: list[list[list[int]]],
    domain_token_set: set[int],
    *,
    mask_token_id: int,
    special_ids: set[int],
    p_mask: float = 0.45,
    max_frac: float = 0.35,
    rng: random.Random | None = None,
) -> tuple[list[list[list[int]]], list[bool], dict[str, float]]:
    """Replace domain-distinctive token IDs with mask_token_id without touching special tokens."""
    if not domain_token_set or p_mask <= 0.0:
        return doc_chunks, [False] * len(doc_chunks), {"masked_doc_frac": 0.0, "masked_tok_frac": 0.0}
    gen = rng if rng is not None else random
    out_docs: list[list[list[int]]] = []
    was_masked: list[bool] = []
    total_body = 0
    total_masked = 0

    for chunks in doc_chunks:
        new_chunks: list[list[int]] = []
        doc_hit = False
        for ch in chunks:
            body_positions = [idx for idx, tid in enumerate(ch) if tid not in special_ids]
            total_body += len(body_positions)
            cand = [idx for idx in body_positions if ch[idx] in domain_token_set]
            if not cand:
                new_chunks.append(ch)
                continue
            cap = max(1, int(len(body_positions) * max_frac)) if body_positions else 0
            chosen = [idx for idx in cand if gen.random() < p_mask]
            if not chosen and p_mask >= 0.35:
                # Guarantee at least one intervention on counterfactual view when domain tokens exist
                chosen = [cand[int(gen.random() * len(cand))]]
            if len(chosen) > cap:
                chosen = chosen[:cap]
            if not chosen:
                new_chunks.append(ch)
                continue
            doc_hit = True
            total_masked += len(chosen)
            chosen_set = set(chosen)
            new_chunks.append([mask_token_id if idx in chosen_set else tid for idx, tid in enumerate(ch)])
        out_docs.append(new_chunks)
        was_masked.append(doc_hit)

    stats = {
        "masked_doc_frac": sum(was_masked) / max(1, len(was_masked)),
        "masked_tok_frac": total_masked / max(1, total_body),
    }
    return out_docs, was_masked, stats
