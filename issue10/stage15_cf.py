"""Stage 1.5 precision source-only domain lexicon: Chinese 2-char bigrams & high-precision English tokens."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from .data import TokenizedSplit
from .status_io import sha


def _guard_source_train(tr_split: TokenizedSplit) -> None:
    if tr_split.split_info.get("split") not in (None, "source_train"):
        raise ValueError(f"Precision domain lexicon requires source_train, got {tr_split.split_info.get('split')!r}")
    if "split_dir" in tr_split.split_info and "ids_sha256" in tr_split.split_info:
        tr_ids = Path(tr_split.split_info["split_dir"]) / "source_train.ids"
        if not tr_ids.is_file() or sha(tr_ids) != tr_split.split_info["ids_sha256"]:
            raise ValueError("ids_sha256 does not match source_train.ids; non-train split forbidden")
    if any(r["domain"] not in tr_split.domain_mapping for r in tr_split.records):
        raise ValueError("Target or unknown domain detected in lexicon input")


def _clean_tok(tokenizer, tid: int) -> str:
    s = tokenizer.convert_ids_to_tokens(tid)
    return (s or "").replace("Ġ", "").replace("##", "").strip()


_EN_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "have", "was", "are", "were", "been",
        "has", "had", "not", "but", "his", "her", "him", "she", "they", "them", "their", "who",
        "what", "when", "where", "why", "how", "you", "your", "our", "its", "all", "any", "can",
        "will", "just", "more", "also", "into", "out", "about", "than", "then", "over", "some",
        "only", "very", "did", "does", "would", "could", "should", "there", "here", "one", "two",
        "said", "says", "after", "before", "while", "because", "through", "between", "under", "still",
    }
)


def _is_cjk_char(s: str) -> bool:
    return len(s) == 1 and "\u4e00" <= s <= "\u9fff"


def _score_items(
    global_df: Counter,
    df_by_yd: dict[tuple[int, int], Counter],
    n_by_yd: Counter,
    num_domains: int,
    *,
    n_docs: int,
    min_df: int,
    max_global_df_frac: float,
    min_log_odds: float,
    top_k: int,
) -> list[tuple[float, object]]:
    max_df = int(n_docs * max_global_df_frac)
    scored: list[tuple[float, object]] = []
    for item, gdf in global_df.items():
        if gdf < min_df or gdf > max_df:
            continue
        class_scores = []
        for yi in (0, 1):
            dom_rates = []
            for di in range(num_domains):
                nd = n_by_yd[(yi, di)]
                if nd > 0:
                    dom_rates.append((df_by_yd[(yi, di)].get(item, 0), nd))
            if len(dom_rates) < 2:
                continue
            tot_c = sum(c for c, _ in dom_rates)
            tot_n = sum(n for _, n in dom_rates)
            best_odds = 0.0
            for c, n in dom_rates:
                p_in = (c + 1.0) / (n + 2.0)
                p_out = (tot_c - c + 1.0) / (max(1, tot_n - n) + 2.0)
                odds = abs(math.log(p_in / p_out))
                if odds > best_odds:
                    best_odds = odds
            class_scores.append(best_odds)
        if not class_scores:
            continue
        mean_odds = sum(class_scores) / len(class_scores)
        if mean_odds < min_log_odds:
            continue
        support_w = math.sqrt(min(gdf, 300) / 300.0)
        scored.append((mean_odds * support_w, item))
    scored.sort(key=lambda x: (-x[0], str(x[1])))
    return scored[:top_k]


def build_precision_domain_lexicon(
    tr_split: TokenizedSplit,
    tokenizer,
    *,
    dataset: str,
    top_k: int | None = None,
    min_df: int = 12,
    max_global_df_frac: float = 0.45,
    min_log_odds: float = 1.2,
) -> dict:
    """Build precision source-only domain lexicon:
    - Chinese (weibo21): adjacent 2-CJK-character domain bigrams (e.g. 地震/股市/医保/导弹),
      eliminating collateral damage to generic single characters (市/工/女/车).
    - English (en3): high-precision BPE domain entities/topic subwords (top_k=200, min_log_odds=1.2).
    """
    _guard_source_train(tr_split)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    num_domains = len(tr_split.domain_mapping)
    if num_domains < 2:
        raise ValueError("Need at least 2 source domains")

    use_bigrams = dataset == "weibo21"
    k_eff = int(top_k) if top_k is not None else (150 if use_bigrams else 200)
    n_docs = len(tr_split.records)
    global_df: Counter = Counter()
    df_by_yd: dict[tuple[int, int], Counter] = defaultdict(Counter)
    n_by_yd: Counter[tuple[int, int]] = Counter()

    # Cache CJK/alnum checks per token ID
    tok_clean_cache: dict[int, str] = {}

    def get_clean(tid: int) -> str:
        if tid not in tok_clean_cache:
            tok_clean_cache[tid] = _clean_tok(tokenizer, tid)
        return tok_clean_cache[tid]

    for chunks, yi, di in zip(tr_split.doc_chunks, tr_split.y, tr_split.d, strict=True):
        n_by_yd[(yi, di)] += 1
        uniq: set = set()
        if use_bigrams:
            for ch in chunks:
                for pos in range(len(ch) - 1):
                    a, b = ch[pos], ch[pos + 1]
                    if a in special_ids or b in special_ids:
                        continue
                    ca, cb = get_clean(a), get_clean(b)
                    if _is_cjk_char(ca) and _is_cjk_char(cb):
                        uniq.add((a, b))
        else:
            for ch in chunks:
                for tid in ch:
                    if tid in special_ids:
                        continue
                    c = get_clean(tid)
                    if len(c) >= 3 and c.lower() not in _EN_STOPWORDS and any(ch_.isalpha() for ch_ in c):
                        uniq.add(tid)
        for item in uniq:
            global_df[item] += 1
            df_by_yd[(yi, di)][item] += 1

    selected = _score_items(
        global_df,
        df_by_yd,
        n_by_yd,
        num_domains,
        n_docs=n_docs,
        min_df=min_df,
        max_global_df_frac=max_global_df_frac,
        min_log_odds=min_log_odds,
        top_k=k_eff,
    )

    if use_bigrams:
        items_ser = [[int(a), int(b)] for _, (a, b) in selected]
        preview = [
            {"ids": [int(a), int(b)], "term": get_clean(a) + get_clean(b), "score": round(sc, 4), "df": int(global_df[(a, b)])}
            for sc, (a, b) in selected[:40]
        ]
    else:
        items_ser = [int(tid) for _, tid in selected]
        preview = [
            {"id": int(tid), "term": tokenizer.convert_ids_to_tokens(int(tid)), "score": round(sc, 4), "df": int(global_df[tid])}
            for sc, tid in selected[:40]
        ]

    lex_sha = hashlib.sha256(json.dumps(items_ser).encode("utf-8")).hexdigest()
    return {
        "mode": "cjk_bigram" if use_bigrams else "en_subword",
        "source_split": "source_train",
        "source_manifest_sha256": tr_split.split_info["manifest_sha256"],
        "top_k_requested": k_eff,
        "selected_count": len(items_ser),
        "min_df": int(min_df),
        "min_log_odds": float(min_log_odds),
        "lexicon_sha256": lex_sha,
        "items": items_ser,
        "top40_preview": preview,
    }


def mask_precision_domain_spans(
    doc_chunks: list[list[list[int]]],
    lexicon: dict,
    *,
    mask_token_id: int,
    special_ids: set[int],
    p_mask: float = 0.50,
    max_frac: float = 0.25,
    rng: random.Random | None = None,
) -> tuple[list[list[list[int]]], list[bool], dict[str, float]]:
    """Mask precision domain bigrams (zh) or subwords (en) without touching special tokens or generic chars."""
    gen = rng if rng is not None else random
    mode = lexicon.get("mode")
    items = lexicon.get("items") or []
    if not items or p_mask <= 0.0:
        return doc_chunks, [False] * len(doc_chunks), {"masked_doc_frac": 0.0, "masked_tok_frac": 0.0}

    bigram_set = {(int(a), int(b)) for a, b in items} if mode == "cjk_bigram" else set()
    uni_set = {int(t) for t in items} if mode != "cjk_bigram" else set()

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
            cap = max(2 if mode == "cjk_bigram" else 1, int(len(body_positions) * max_frac)) if body_positions else 0
            chosen_pos: set[int] = set()

            if mode == "cjk_bigram":
                cand_starts = [
                    idx
                    for idx in range(len(ch) - 1)
                    if ch[idx] not in special_ids and ch[idx + 1] not in special_ids and (ch[idx], ch[idx + 1]) in bigram_set
                ]
                picked = [idx for idx in cand_starts if gen.random() < p_mask]
                if not picked and cand_starts and p_mask >= 0.35:
                    picked = [cand_starts[int(gen.random() * len(cand_starts))]]
                for st in picked:
                    if len(chosen_pos) + 2 > cap:
                        break
                    chosen_pos.add(st)
                    chosen_pos.add(st + 1)
            else:
                cand = [idx for idx in body_positions if ch[idx] in uni_set]
                picked = [idx for idx in cand if gen.random() < p_mask]
                if not picked and cand and p_mask >= 0.35:
                    picked = [cand[int(gen.random() * len(cand))]]
                for idx in picked[:cap]:
                    chosen_pos.add(idx)

            if not chosen_pos:
                new_chunks.append(ch)
                continue
            doc_hit = True
            total_masked += len(chosen_pos)
            new_chunks.append([mask_token_id if idx in chosen_pos else tid for idx, tid in enumerate(ch)])
        out_docs.append(new_chunks)
        was_masked.append(doc_hit)

    return out_docs, was_masked, {
        "masked_doc_frac": sum(was_masked) / max(1, len(was_masked)),
        "masked_tok_frac": total_masked / max(1, total_body),
    }
