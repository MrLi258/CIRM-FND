"""Read-only split/encoder loading, damped domain sampling, and source-only prior estimation."""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

from .status_io import read_json, read_jsonl, sha


def split_dir(asset_root: Path, dataset: str, protocol: str, target_domain: str) -> Path:
    return asset_root / "data/splits" / dataset / protocol / target_domain


def verify_encoder_lock(asset_root: Path, dataset: str) -> dict:
    lang = "zh" if dataset == "weibo21" else "en"
    lock = read_json(asset_root / "pretrained/encoders.lock.json")[lang]
    enc_dir = asset_root / lock["path"]
    for name, expected in lock["assets"].items():
        actual = sha(enc_dir / name)
        if actual != expected:
            raise ValueError(f"Locked encoder file mismatch: {enc_dir / name}")
    return lock


def load_split_records(
    asset_root: Path,
    dataset: str,
    protocol: str,
    target_domain: str,
    split: str,
    allow_target: bool = False,
) -> tuple[list[dict], dict[str, int], dict]:
    """Load locked LODO split strictly guarding target isolation."""
    if split == "target_test" and not allow_target:
        raise ValueError("target_test access forbidden during training/selection/preflight")
    if split not in {"source_train", "source_val", "target_test"}:
        raise ValueError(f"Unsupported split: {split}")
    sdir = split_dir(asset_root, dataset, protocol, target_domain)
    manifest = read_json(sdir / "manifest.json")
    if manifest["protocol"] != protocol or manifest["target"] != target_domain:
        raise ValueError(f"Split manifest mismatch at {sdir}")
    ids_hash = sha(sdir / f"{split}.ids")
    if manifest.get("id_hashes", {}).get(split) != ids_hash:
        raise ValueError(f"Split ids SHA-256 mismatch in {sdir / split}")
    records = read_jsonl(sdir / f"{split}.jsonl")
    allowed_ids = [line.strip() for line in (sdir / f"{split}.ids").read_text(encoding="utf-8").splitlines() if line.strip()]
    if [r["sample_id"] for r in records] != allowed_ids or len(allowed_ids) != len(set(allowed_ids)):
        raise ValueError(f"Split ID coverage or uniqueness mismatch in {sdir / split}")
    if split != "target_test":
        if any(r["domain"] == target_domain for r in records):
            raise ValueError(f"Target domain {target_domain} leaked into {split}")
    else:
        if any(r["domain"] != target_domain for r in records):
            raise ValueError(f"Non-target domain found in target_test for {target_domain}")
    mapping = read_json(sdir / "source_domain_mapping.json")
    if target_domain in mapping:
        raise ValueError(f"Target domain {target_domain} present in source_domain_mapping")
    info = {
        "split_dir": str(sdir),
        "manifest_sha256": sha(sdir / "manifest.json"),
        "ids_sha256": sha(sdir / f"{split}.ids"),
        "jsonl_sha256": sha(sdir / f"{split}.jsonl"),
        "mapping_sha256": sha(sdir / "source_domain_mapping.json"),
        "n": len(records),
    }
    return records, mapping, info


def compute_source_priors(
    records: list[dict],
    domain_mapping: dict[str, int],
    label_smoothing: float = 0.0,
) -> dict:
    """Compute exact per-domain class prior and smoothed Bayes logit offset strictly from source_train."""
    if not 0.0 <= label_smoothing < 0.5:
        raise ValueError("label_smoothing must be in [0, 0.5)")
    num_domains = len(domain_mapping)
    counts = [0] * num_domains
    fakes = [0] * num_domains
    for r in records:
        if r["domain"] not in domain_mapping:
            raise ValueError(f"Unexpected domain in source_train: {r['domain']}")
        d = int(domain_mapping[r["domain"]])
        y = int(r["class_id"])
        if y not in (0, 1):
            raise ValueError(f"Non-binary label: {y}")
        counts[d] += 1
        fakes[d] += y
    raw_pi, smoothed_pi, logit_offsets = [], [], []
    for d in range(num_domains):
        if counts[d] == 0:
            raise ValueError(f"Empty source domain index {d}")
        p_raw = fakes[d] / counts[d]
        p_sm = (1.0 - label_smoothing) * p_raw + 0.5 * label_smoothing
        p_clamped = min(max(p_sm, 1e-6), 1.0 - 1e-6)
        raw_pi.append(p_raw)
        smoothed_pi.append(p_sm)
        logit_offsets.append(math.log(p_clamped / (1.0 - p_clamped)))
    return {
        "counts": counts,
        "fakes": fakes,
        "raw_pi": raw_pi,
        "smoothed_pi": smoothed_pi,
        "logit_offsets": logit_offsets,
        "label_smoothing": label_smoothing,
    }


def allocate_domain_counts(domain_sizes: dict[int, int], batch_size: int, gamma: float, min_per_domain: int = 2) -> dict[int, int]:
    """Allocate integer per-domain sample counts summing to batch_size proportional to N_d^gamma."""
    domains = sorted(domain_sizes)
    k = len(domains)
    if batch_size < k * min_per_domain:
        raise ValueError(f"batch_size={batch_size} too small for {k} domains with min_per_domain={min_per_domain}")
    if gamma == 0.0 and batch_size % k == 0:
        return {d: batch_size // k for d in domains}
    weights = {d: float(domain_sizes[d]) ** gamma for d in domains}
    total_w = sum(weights.values())
    alloc = {d: min_per_domain for d in domains}
    remaining = batch_size - k * min_per_domain
    if remaining == 0:
        return alloc
    exact = {d: remaining * weights[d] / total_w for d in domains}
    for d in domains:
        alloc[d] += int(math.floor(exact[d]))
    leftover = batch_size - sum(alloc.values())
    remainders = sorted(domains, key=lambda d: (exact[d] - math.floor(exact[d]), -d), reverse=True)
    for d in remainders[:leftover]:
        alloc[d] += 1
    assert sum(alloc.values()) == batch_size
    return alloc


class DampedDomainSampler:
    """Deterministic per-domain cyclic-shuffle sampler supporting gamma=0 (uniform) or gamma=0.5 (damped)."""

    def __init__(self, records: list[dict], domain_mapping: dict[str, int], batch_size: int, seed: int, gamma: float = 0.0, min_per_domain: int = 2):
        self.rng = random.Random(seed)
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.groups: dict[int, list[int]] = {int(v): [] for v in domain_mapping.values()}
        for idx, r in enumerate(records):
            self.groups[int(domain_mapping[r["domain"]])].append(idx)
        for d, idxs in self.groups.items():
            if not idxs:
                raise ValueError(f"Empty domain pool {d}")
        self.allocation = allocate_domain_counts({d: len(v) for d, v in self.groups.items()}, self.batch_size, self.gamma, min_per_domain=min_per_domain)
        self.queues: dict[int, list[int]] = {d: [] for d in sorted(self.groups)}
        self.cursor = 0

    def next(self) -> list[int]:
        batch = []
        for d in sorted(self.groups):
            pool = self.groups[d]
            for _ in range(self.allocation[d]):
                if not self.queues[d]:
                    self.queues[d] = pool.copy()
                    self.rng.shuffle(self.queues[d])
                batch.append(self.queues[d].pop())
        self.cursor += 1
        return batch

    def state_dict(self) -> dict:
        return {
            "random": self.rng.getstate(),
            "queues": {str(k): list(v) for k, v in self.queues.items()},
            "cursor": self.cursor,
            "allocation": {str(k): int(v) for k, v in self.allocation.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.rng.setstate(state["random"])
        self.queues = {int(k): list(v) for k, v in state["queues"].items()}
        self.cursor = int(state["cursor"])


@dataclass
class TokenizedSplit:
    records: list[dict]
    doc_chunks: list[list[list[int]]]  # per doc: list of chunk input_id sequences (each <= 512 incl BOS/EOS)
    body_lengths: list[int]
    y: list[int]
    d: list[int]
    domain_mapping: dict[str, int]
    split_info: dict

    def coverage_stats(self, window: int) -> dict:
        n = len(self.records)
        total_chunks = sum(len(c) for c in self.doc_chunks)
        max_chunks = max(len(c) for c in self.doc_chunks)
        longest = max(self.body_lengths) + 2
        return {
            "n": n,
            "body_tokens": sum(self.body_lengths),
            "longest_total_tokens": longest,
            "over_window_docs": sum((L + 2) > window for L in self.body_lengths),
            "total_chunks": total_chunks,
            "max_chunks": max_chunks,
            "truncated": 0,
        }


def tokenize_fulltext_chunks(tokenizer, texts: list[str], capacity: int = 510) -> tuple[list[list[list[int]]], list[int]]:
    """Tokenize full body without truncation into non-overlapping <=510 body-token windows with BOS/EOS."""
    raw_ids: list[list[int]] = []
    for pos in range(0, len(texts), 128):
        enc = tokenizer(texts[pos : pos + 128], add_special_tokens=False, truncation=False, verbose=False)
        raw_ids.extend(enc["input_ids"])
    doc_chunks: list[list[list[int]]] = []
    body_lengths: list[int] = []
    for ids in raw_ids:
        body_lengths.append(len(ids))
        slices = [ids[i : i + capacity] for i in range(0, len(ids), capacity)] or [[]]
        chunks = []
        for sl in slices:
            built = tokenizer.build_inputs_with_special_tokens(sl)
            if len(built) != len(sl) + 2 or built[1:-1] != sl:
                raise ValueError("Unexpected tokenizer special token boundary layout")
            chunks.append(built)
        doc_chunks.append(chunks)
    return doc_chunks, body_lengths


def build_tokenized_split(
    asset_root: Path,
    dataset: str,
    protocol: str,
    target_domain: str,
    split: str,
    tokenizer,
    capacity: int = 510,
    allow_target: bool = False,
) -> TokenizedSplit:
    records, mapping, info = load_split_records(asset_root, dataset, protocol, target_domain, split, allow_target=allow_target)
    doc_chunks, body_lengths = tokenize_fulltext_chunks(tokenizer, [r["text"] for r in records], capacity=capacity)
    y = [int(r["class_id"]) for r in records]
    d = [int(mapping.get(r["domain"], -1)) for r in records]
    return TokenizedSplit(records=records, doc_chunks=doc_chunks, body_lengths=body_lengths, y=y, d=d, domain_mapping=mapping, split_info=info)


def compute_metrics(records: list[dict], logits: list[float]) -> dict:
    """Compute exact project metrics (equal-domain Macro-F1, pooled Macro-F1, AUROC, BCE, ECE, FPR/Recall)."""
    import numpy as np
    from sklearn.metrics import f1_score, roc_auc_score

    y = np.asarray([int(r["class_id"]) for r in records], dtype=np.int64)
    l = np.asarray(logits, dtype=np.float64)
    # Stable BCE & probabilities
    p = np.where(l >= 0, 1.0 / (1.0 + np.exp(-l)), np.exp(l) / (1.0 + np.exp(l)))
    bce = float(np.mean(np.maximum(l, 0) - l * y + np.log1p(np.exp(-np.abs(l)))))
    pred = (l >= 0.0).astype(np.int64)
    acc = float(np.mean(pred == y))
    pooled_f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    auroc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")

    # Per-domain Macro-F1 (equal-domain average = formal selection criterion)
    by_dom: dict[str, list[int]] = {}
    for idx, r in enumerate(records):
        by_dom.setdefault(r["domain"], []).append(idx)
    per_domain = {}
    for dom, idxs in sorted(by_dom.items()):
        yd, pd_, ld = y[idxs], pred[idxs], l[idxs]
        pr_d = p[idxs]
        per_domain[dom] = {
            "n": len(idxs),
            "macro_f1": float(f1_score(yd, pd_, average="macro", zero_division=0)),
            "accuracy": float(np.mean(pd_ == yd)),
            "auroc": float(roc_auc_score(yd, pr_d)) if len(np.unique(yd)) == 2 else float("nan"),
            "pred_fake_rate": float(np.mean(pd_ == 1)),
            "true_fake_rate": float(np.mean(yd == 1)),
        }
    domain_macro_f1 = float(np.mean([v["macro_f1"] for v in per_domain.values()]))

    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (p >= b0) & (p <= b1 if b1 == 1.0 else p < b1)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))

    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    real_fpr = fp / (tn + fp) if (tn + fp) else 0.0
    fake_recall = tp / (tp + fn) if (tp + fn) else 0.0

    return {
        "n": int(len(y)),
        "domain_macro_f1": domain_macro_f1,
        "macro_f1": pooled_f1,
        "accuracy": acc,
        "auroc": auroc,
        "bce": bce,
        "ece": float(ece),
        "real_fpr": float(real_fpr),
        "fake_recall": float(fake_recall),
        "pred_fake_rate": float(np.mean(pred == 1)),
        "logit_mean": float(np.mean(l)),
        "logit_std": float(np.std(l)),
        "logit_median": float(np.median(l)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "per_domain": per_domain,
    }
