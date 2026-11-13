import torch, random, hashlib, json, time, numpy as np, psutil
import shutil
from pathlib import Path
from common.io import ROOT, sha, read_json, write_json, rows
from common.runtime_locks import serialized


def split_path(cfg):
    return (
        ROOT / "data/splits" / cfg["dataset"] / cfg["protocol"] / cfg["target_domain"]
    )


def select_records(cfg, split):
    """按 manifest 读取单独的源训练/源验证文件；默认禁止 target_test。"""
    if split == "target_test" and not cfg.get("allow_target_evaluation", False):
        raise ValueError("target_test forbidden in smoke/pilot/training")
    p = split_path(cfg)
    manifest = read_json(p / "manifest.json")
    assert manifest["protocol"] == cfg["protocol"]
    rr = rows(p / (split + ".jsonl"))
    allowed = set((p / (split + ".ids")).read_text().splitlines())
    assert {r["sample_id"] for r in rr} == allowed
    if cfg["protocol"] != "upstream_seen_domain" and split != "target_test":
        assert all(r["domain"] != cfg["target_domain"] for r in rr)
    limit = cfg.get(
        "max_train_samples" if split == "source_train" else "max_val_samples"
    )
    if limit:
        strata = {}
        for r in rr:
            strata.setdefault((r["domain"], r["class_id"]), []).append(r)
        rng = random.Random(2021)
        for group in strata.values():
            rng.shuffle(group)
        chosen = []
        while len(chosen) < limit and any(strata.values()):
            for k in sorted(strata):
                if strata[k] and len(chosen) < limit:
                    chosen.append(strata[k].pop())
        rr = chosen
    return rr


def encoder_identity(cfg):
    """核对固定 revision 和全部 encoder 资产 hash，不接受静默替换权重。"""
    lang = "zh" if cfg["dataset"] == "weibo21" else "en"
    lock = read_json(ROOT / "pretrained/encoders.lock.json")[lang]
    for name, h in lock["assets"].items():
        assert sha(ROOT / lock["path"] / name) == h, "encoder file changed"
    return lock


@serialized("feature_cache")
def get_features(cfg, rr, device):
    """式 (2)：frozen eval encoder → Token H；按文本/encoder/长度寻址共享 FP16 缓存。"""
    from transformers import AutoTokenizer, AutoModel

    lock = encoder_identity(cfg)
    contract = {
        "encoder": lock,
        "text_hashes": [r["text_sha256"] for r in rr],
        "ids": [r["sample_id"] for r in rr],
        "length": cfg["max_length"],
        "cleaning": "view_specific_v1",
        "special_tokens": True,
        "encoder_eval": True,
        "dtype": "float16",
        "layer": "last_hidden_state",
    }
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    dest = ROOT / "cache" / key
    dest.mkdir(parents=True, exist_ok=True)
    n = len(rr)
    length = cfg["max_length"]
    h = cfg["h"]
    hp = dest / "hidden.npy"
    ap = dest / "mask.npy"
    # Content-addressed per-sample storage shares H across models, folds and seeds.
    paths = []
    storage = ROOT / "cache/tokens"
    storage.mkdir(parents=True, exist_ok=True)
    for r in rr:
        identity = json.dumps(
            {
                "encoder": lock,
                "text": r["text"],
                "length": length,
                "dtype": "float16",
                "layer": "last",
                "special_tokens": True,
                "right_padding": True,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(identity.encode()).hexdigest()
        paths.append(storage / digest[:2] / (digest + ".npz"))
    # Reuse existing content-addressed stores read-only; write misses locally.
    read_roots = [Path(p) for p in cfg.get("feature_cache_read_roots", [])]
    for i, p in enumerate(paths):
        if not p.exists():
            tail = p.relative_to(storage)
            paths[i] = next((r / tail for r in read_roots if (r / tail).is_file()), p)
    missing = [i for i, p in enumerate(paths) if not p.exists()]
    if missing:
        used = sum(p.stat().st_size for p in storage.rglob("*.npz"))
        if used + len(missing) * length * h * 2 > 12 * 2**30:
            raise RuntimeError("12 GiB shared token cache budget exceeded")
        if shutil.disk_usage(ROOT).free - len(missing) * length * h * 2 < 25 * 2**30:
            raise RuntimeError("disk floor for token cache")
        t = AutoTokenizer.from_pretrained(ROOT / lock["path"], local_files_only=True)
        t.padding_side = "right"
        m = (
            AutoModel.from_pretrained(
                ROOT / lock["path"], local_files_only=True, attn_implementation="eager"
            )
            .to(device)
            .eval()
        )
        m.requires_grad_(False)
        start = time.perf_counter()
        max_delta = 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for pos in range(0, len(missing), 16):
            ix = missing[pos : pos + 16]
            inputs = t(
                [rr[i]["text"] for i in ix],
                padding="max_length",
                truncation=True,
                max_length=length,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                out = m(**inputs).last_hidden_state * inputs.attention_mask.unsqueeze(
                    -1
                )
            max_delta = max(max_delta, (out - out.half().float()).abs().max().item())
            hh = out.half().cpu().numpy()
            aa = inputs.attention_mask.cpu().numpy()
            for j, i in enumerate(ix):
                paths[i].parent.mkdir(exist_ok=True)
                temp = paths[i].with_suffix(".tmp")
                with open(temp, "wb") as f:
                    np.savez(f, h=hh[j], a=aa[j])
                temp.replace(paths[i])
            if pos % 512 == 0:
                print("ENCODE", pos, "/", len(missing), flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        resource = {
            "peak_allocated_gib": (
                torch.cuda.max_memory_allocated(device) / 2**30
                if device.type == "cuda"
                else 0
            ),
            "peak_reserved_gib": (
                torch.cuda.max_memory_reserved(device) / 2**30
                if device.type == "cuda"
                else 0
            ),
            "free_vram_gib": (
                torch.cuda.mem_get_info(device)[0] / 2**30
                if device.type == "cuda"
                else None
            ),
            "ram_gib": psutil.Process().memory_info().rss / 2**30,
        }
        assert resource["peak_reserved_gib"] < 12 and (
            resource["free_vram_gib"] is None or resource["free_vram_gib"] >= 2
        ), "encoder extraction exceeds local GPU budget"
        del m
        torch.cuda.empty_cache()
        write_json(
            dest / "extraction.json",
            {
                "encoder_loaded": True,
                "max_fp16_storage_error": max_delta,
                "seconds": time.perf_counter() - start,
                "new_records": len(missing),
                "batch_size": 16,
                "compute_dtype": "float32",
                "storage_dtype": "float16",
                **resource,
            },
        )
    write_json(
        dest / "complete.json",
        {
            "contract": contract,
            "storage": "content_addressed_sample_npz",
            "paths": [str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p) for p in paths],
        },
    )
    return FeatureSet(
        rr,
        LazyArrays(paths, "h"),
        LazyArrays(paths, "a"),
        read_json(split_path(cfg) / "source_domain_mapping.json"),
        dest,
    )


class FeatureSet:
    def __init__(self, records, h, a, mapping, path):
        self.records = records
        self.h = h
        self.a = a
        self.mapping = mapping
        self.path = path

    def batch(self, indices, device):
        r = [self.records[i] for i in indices]
        return (
            torch.tensor(np.array(self.h[indices]), dtype=torch.float32, device=device),
            torch.tensor(np.array(self.a[indices]), device=device),
            torch.tensor([v["class_id"] for v in r], device=device),
            torch.tensor([self.mapping.get(v["domain"], -1) for v in r], device=device),
        )


class LazyArrays:
    def __init__(self, paths, key):
        self.paths = paths
        self.key = key

    def __getitem__(self, indices):
        if isinstance(indices, int):
            with np.load(self.paths[indices]) as f:
                return f[self.key].copy()
        return np.stack([self[i] for i in indices])


class BalancedSampler:
    def __init__(self, records, batch_size, seed, domains=None):
        self.rng = random.Random(seed)
        self.groups = {}
        for i, r in enumerate(records):
            if domains is None or r["domain"] in domains:
                self.groups.setdefault(r["domain"], []).append(i)
        self.batch_size = batch_size
        self.queues = {d: [] for d in self.groups}
        if not self.groups or batch_size < len(self.groups):
            raise ValueError("logical batch must cover every source domain")
        self.remainder_offset = 0

    def next(self):
        result = []
        n = len(self.groups)
        base, remainder = divmod(self.batch_size, n)
        extra = {(self.remainder_offset + j) % n for j in range(remainder)}
        self.remainder_offset = (self.remainder_offset + remainder) % n
        for i, (d, pool) in enumerate(sorted(self.groups.items())):
            for _ in range(base + (i in extra)):
                if not self.queues[d]:
                    self.queues[d] = pool.copy()
                    self.rng.shuffle(self.queues[d])
                result.append(self.queues[d].pop())
        return result

    def state_dict(self):
        return {"random": self.rng.getstate(), "queues": self.queues, "remainder_offset": self.remainder_offset}

    def load_state_dict(self, s):
        self.rng.setstate(s["random"])
        self.queues = s["queues"]
        self.remainder_offset = s.get("remainder_offset", 0)
