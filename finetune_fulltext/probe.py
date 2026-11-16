"""Verify archived objective equivalence and real CUDA full-document updates."""

import copy
import time

import torch
import yaml

from .encoding import Documents
from .heads import cirm_loss, dear, reference
from .runtime import CAMPAIGN, ROOT
from .train import Model, Split, Stages, optimizer, seed, update, write_status


def generators():
    return tuple(torch.Generator().manual_seed(s) for s in (121, 131))


def parity():
    from common.objectives import objective
    from common.registry import build

    torch.manual_seed(91)
    cfg = dict(h=768, num_domains=2, alpha_max=0.2,
               loss=dict(domain_specific=.1, domain_adv=.1, route=1., prediction=1., specialization=.01))
    a = torch.arange(31)[None, :] < torch.tensor([12, 31, 5, 17])[:, None]
    h = torch.randn(4, 31, 768) * a.unsqueeze(-1)
    docs = Documents([x[m] for x, m in zip(h, a)])
    y, d = torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 1, 1])
    x = torch.randn(4, 222)
    result = {}
    for kind in ("cirm_fnd", "mdfend", "m3fend", "dear"):
        cfg["model_id"] = kind
        m = build(cfg).eval()
        n = copy.deepcopy(m)
        if kind == "cirm_fnd":
            old, _ = objective(m, h, a, y, d, cfg, *generators())
            new, _ = cirm_loss(n, docs, y, d, cfg, *generators(), 1.0)
            old.backward()
            new.backward()
            for p, q in zip(m.parameters(), n.parameters(), strict=True):
                torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4)
        elif kind == "dear":
            old, new = m.forward_from_hidden(h, a).logits, dear(n, docs).logits
        else:
            aux = x if kind == "m3fend" else None
            old, new = m.forward_from_hidden(h, a, domain=d, auxiliary=aux).logits, reference(n, docs, d, aux).logits
        torch.testing.assert_close(old, new, atol=2e-6, rtol=2e-4)
        result[kind] = (old - new).abs().max().item()
    return result


def config(kind):
    files = {
        "cirm_zh": "cirm_full_20261109/configs/000_weibo21_cirm_fnd_disasters_2021.yaml",
        "cirm_en": "cirm_seen_20261113/configs/seen_en3_cirm_fnd_seen_2021.yaml",
        "dear": "dual_domain_20261112/configs/seen_en3_dear_seen_2021.yaml",
        "bigru": "dual_domain_20261112/configs/seen_en3_bigru_seen_2021.yaml",
        "mermaid": "dual_domain_20261112/configs/seen_weibo21_mermaid_seen_2021.yaml",
        "m3fend": "reference_full_20261112/runtime_source/M3FEND/configs/formal.yaml",
    }
    cfg = yaml.safe_load((ROOT / "reports" / files[kind]).read_text(encoding="utf-8"))
    return dict(cfg, encoder_lr=2e-5, encoder_token_budget=2048)


def probe():
    from common.data import encoder_identity

    import sys
    cases = sys.argv[2:3] or ["cirm_zh", "cirm_en", "dear", "bigru", "mermaid", "m3fend"]
    device = torch.device("cuda:0")
    torch.set_num_threads(6)
    checks = parity()
    print("Archived downstream parity:", checks, flush=True)
    for kind in cases:
        cfg = config(kind)
        seed(cfg)
        model = Model(cfg, encoder_identity(cfg)).to(device)
        train = Split(cfg, "source_train", model.encoder)
        stages = Stages(model, cfg, train, device)
        stage = {"dear": "representation_cp", "mermaid": "gate_joint"}.get(kind, "joint")
        trainable = stages.configure(stage, None, {})
        assert trainable
        opt = optimizer(model, cfg)
        ids = stages.choose(stage, None)
        # Cover the longest source example without breaking logical batch or domain coverage.
        longest = max(range(len(train.ids)), key=lambda i: len(train.ids[i]))
        replacement = next((i for i, j in enumerate(ids) if train.d[j] == train.d[longest]), 0)
        worst = ids.copy()
        worst[replacement] = longest
        witness = model.encoder.encoder.encoder.layer[0].attention.self.query.weight
        before = witness.detach().clone()
        torch.cuda.reset_peak_memory_stats()
        result = []
        for ix in (ids, worst):
            t = time.perf_counter()
            stat = update(model, stages, train, ix, device, stage, None, 1.0, opt, trainable)
            torch.cuda.synchronize()
            result.append(dict(stat, seconds=time.perf_counter() - t))
        expected = len(train.ids[longest]) + model.encoder.special
        assert result[1]["longest"] == expected
        delta = (witness - before).abs().max().item()
        assert delta > 0
        record = dict(model=kind, parity=checks, data=train.stats(model.encoder),
                      logical_batch=len(ids), longest_training_token_count=expected,
                      encoder_max_abs_update=delta, steps=result,
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        write_status(CAMPAIGN / f"PROBE_{kind}.json", record)
        print(kind, "tokens", expected, "delta", delta, "seconds",
              [r["seconds"] for r in result], "reserved GiB", record["peak_reserved_gib"], flush=True)
        del model, opt, train, stages, before, witness
        torch.cuda.empty_cache()
