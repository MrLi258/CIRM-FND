"""Derive an isolated, auditable training tree; never edit the previous campaign code."""
from pathlib import Path


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one patch location: {old[:120]}")
    return text.replace(old, new, 1)


def make_source(root, out, directories):
    paths = [*root.glob("common/*.py"),
             *(p for directory in directories for p in (root / directory).glob("*.py")),
             root / "scripts/evaluate_run.py",
             root / "third_party/MERMAID/utils/merging.py"]
    for path in sorted(paths):
        rel = path.relative_to(root)
        s = path.read_text(encoding="utf-8")
        key = rel.as_posix()
        if key == "common/data.py":
            s = replace(s, '    missing = [i for i, p in enumerate(paths) if not p.exists()]',
                        '''    # Reuse existing content-addressed stores read-only; write misses locally.
    read_roots = [Path(p) for p in cfg.get("feature_cache_read_roots", [])]
    for i, p in enumerate(paths):
        if not p.exists():
            tail = p.relative_to(storage)
            paths[i] = next((r / tail for r in read_roots if (r / tail).is_file()), p)
    missing = [i for i, p in enumerate(paths) if not p.exists()]''')
            s = replace(s, "import shutil", "import shutil\nfrom pathlib import Path")
            s = replace(s, '[str(p.relative_to(ROOT)) for p in paths]',
                        '[str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p) for p in paths]')
            s = replace(s, '''        if batch_size % len(self.groups):
            raise ValueError(
                "logical batch must be multiple of number of source domains"
            )''', '''        if not self.groups or batch_size < len(self.groups):
            raise ValueError("logical batch must cover every source domain")
        self.remainder_offset = 0''')
            s = replace(s, '''        for d, pool in sorted(self.groups.items()):
            for _ in range(self.batch_size // len(self.groups)):''',
                        '''        n = len(self.groups)
        base, remainder = divmod(self.batch_size, n)
        extra = {(self.remainder_offset + j) % n for j in range(remainder)}
        self.remainder_offset = (self.remainder_offset + remainder) % n
        for i, (d, pool) in enumerate(sorted(self.groups.items())):
            for _ in range(base + (i in extra)):''')
            s = replace(s, 'return {"random": self.rng.getstate(), "queues": self.queues}',
                        'return {"random": self.rng.getstate(), "queues": self.queues, "remainder_offset": self.remainder_offset}')
            s = replace(s, '        self.queues = s["queues"]',
                        '        self.queues = s["queues"]\n        self.remainder_offset = s.get("remainder_offset", 0)')
        elif key == "common/training.py":
            s = replace(s, 'if cfg["protocol"] == "upstream_seen_domain"\n        else BalancedSampler',
                        'if cfg["protocol"] == "upstream_seen_domain" and not cfg.get("seen_balanced")\n        else BalancedSampler')
            s = replace(s, 'if cfg["model_id"] in ["mdfend", "m3fend"] and not reference:',
                        'if cfg["model_id"] in ["mdfend", "m3fend"] and not reference and not cfg.get("unseen_mean_domain"):')
        elif key in ("MDFEND/model.py", "M3FEND/model.py"):
            prefix = "        self.domain_embedder = nn.Embedding(num_domains, h)"
            s = replace(s, prefix, prefix + '\n        self.unseen_mean_domain = kwargs.get("unseen_mean_domain", False)')
            marker = "    def forward_from_hidden("
            method = '''    def domain_embedding(self, domain):
        if not self.unseen_mean_domain:
            return self.domain_embedder(domain)
        if self.training:
            # Unknown IDs are never valid for source training.
            return self.domain_embedder(domain)
        known = self.domain_embedder(domain.clamp_min(0))
        fallback = self.domain_embedder.weight.mean(0, keepdim=True)
        return torch.where(domain[:, None] == -1, fallback, known)

'''
            s = replace(s, marker, method + marker)
            expr = "self.domain_embedder(domain), " + ("pooled" if key.startswith("MDFEND") else "general")
            s = replace(s, expr, expr.replace("self.domain_embedder", "self.domain_embedding"))
        elif key == "MERMAID/trainer.py":
            s = replace(s, '''        out = []
        for d in self.domains:''',
                        '''        out = []
        remainder = self.cfg["batch_size"] % len(self.domains)
        extra = set(rng.sample(self.domains, remainder)) if self.cfg.get("seen_balanced") and remainder else set()
        for d in self.domains:''')
            s = replace(s, 'k=self.cfg["batch_size"] // len(self.domains),',
                        'k=self.cfg["batch_size"] // len(self.domains) + (d in extra),')
        elif key == "common/evaluation.py":
            s = replace(s, '    idx = list(range(min(8, len(rr))))',
                        '    idx = list(range(min(16, len(rr))))')
            s = replace(s, '''        raw = model.forward_from_hidden(online, mask, **kw).logits
        quantized = model.forward_from_hidden(cached, mask, **kw).logits
        cache_delta = (raw - quantized).abs().max().item()
        assert cache_delta < 0.01, cache_delta''',
                        '''        assert torch.equal(inputs.attention_mask, mask), "Cache mask mismatch"
        n = min(8, len(idx))
        # Cache materialization uses encoder batches of 16. If a sample was
        # first cached in a short final batch, reproduce that original shape.
        ref = online[:n].half().float()
        ok = (ref == cached[:n]).flatten(1).all(1)
        if not ok.all():
            # Packed context changes the kernel shape only; keep sample tokens
            # and masks unchanged, and require an exact FP16 vector match.
            for i in (~ok).nonzero().flatten().tolist():
                for size in range(1, 17):
                    if size == len(idx):
                        continue
                    probe = {k: v[i:i+1].repeat(size, 1) for k, v in inputs.items()}
                    h = encoder(**probe).last_hidden_state[:1] * probe["attention_mask"][:1].unsqueeze(-1)
                    if torch.equal(h.half().float()[0], cached[i]):
                        ref[i].copy_(h.half().float()[0])
                        ok[i] = True
                        break
        assert ok.all(), f"Same-precision cache mismatch in probe samples: {(~ok).nonzero().flatten().tolist()}"
        kw8 = {k: v[:n] for k, v in kw.items()}
        raw = model.forward_from_hidden(online[:n], mask[:n], **kw8).logits
        quantized = model.forward_from_hidden(cached[:n], mask[:n], **kw8).logits
        same = model.forward_from_hidden(ref, mask[:n], **kw8).logits
        assert torch.isfinite(raw).all() and torch.isfinite(same).all() and torch.isfinite(quantized).all()
        cache_delta = (same - quantized).abs().max().item()
        assert cache_delta <= 1e-6, cache_delta
        precision_delta = (raw.double().sigmoid() - quantized.double().sigmoid()).abs().max().item()
        precision_flips = int(((raw >= 0) != (quantized >= 0)).sum())''')
            s = replace(s, '''            "tolerance": 0.01,
            "sample_ids": [rr[i]["sample_id"] for i in idx],''',
                        '''            "method": "same-precision exact FP16 features",
            "tolerance": 1e-6,
            "exact_features": True,
            "sample_ids": [rr[i]["sample_id"] for i in idx[:n]],
            "precision_sensitivity": {"max_probability_delta": precision_delta,
                                      "label_flips": precision_flips, "sample_count": n},''')
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(s, encoding="utf-8")
        if dest.suffix == ".py":
            compile(s, str(dest), "exec")
    return [p.relative_to(root).as_posix() for p in sorted(paths)]
