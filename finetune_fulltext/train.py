"""Online training, checkpointing and independent evaluation for the new profile."""

import copy
import math
import os
import random
import shutil
import time

import torch
from torch.nn import functional as F

from .encoding import OnlineEncoder
from .heads import PackedHead, attention_pool, cirm_forward, cirm_loss, dear, pool, reference
from .plan import job_identity
from .runtime import ROOT


def seed(cfg):
    from common.training import seed_all

    seed_all(cfg["seed"])
    torch.backends.cudnn.deterministic = True
    # Keep very long convolution inputs out of cuDNN's large workspace algorithms.
    torch.backends.cudnn.benchmark = False


class Split:
    def __init__(self, cfg, part, encoder):
        from common.data import select_records, split_path
        from common.io import read_json
        from common.reference import attach_auxiliary

        self.records = select_records(cfg, part)
        self.ids = encoder.tokenize([r["text"] for r in self.records])
        self.mapping = read_json(split_path(cfg) / "source_domain_mapping.json")
        self.y = torch.tensor([r["class_id"] for r in self.records])
        self.d = torch.tensor([self.mapping.get(r["domain"], -1) for r in self.records])
        if cfg["model_id"] == "m3fend":
            attach_auxiliary(self, cfg)

    def batch(self, indices, device, encoder):
        return encoder([self.ids[i] for i in indices]), self.y[indices].to(device), self.d[indices].to(device)

    def stats(self, encoder):
        lengths = [len(ids) + encoder.special for ids in self.ids]
        return dict(n=len(lengths), tokens=sum(lengths), longest=max(lengths),
                    over_window=sum(n > encoder.window for n in lengths), truncated=0)


class Model(torch.nn.Module):
    def __init__(self, cfg, lock):
        super().__init__()
        from common.registry import build

        self.head = build(cfg)
        self.encoder = OnlineEncoder(ROOT / lock["path"], token_budget=cfg["encoder_token_budget"])
        self.kind = cfg["model_id"]

    def output(self, docs, d, auxiliary=None):
        if self.kind in ("mdfend", "m3fend"):
            return reference(self.head, docs, d, auxiliary)
        if self.kind == "dear":
            return dear(self.head, docs)
        if self.kind == "cirm_fnd":
            return cirm_forward(self.head, docs)
        return PackedHead(self.head).forward_from_hidden(docs, None)


def optimizer(model, cfg):
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            lr = cfg["encoder_lr"] if name.startswith("encoder.") else cfg["lr"]
            decay = cfg["weight_decay"] if p.ndim >= 2 and not name.endswith("bias") else 0
            groups.setdefault((lr, decay), []).append(p)
    return torch.optim.AdamW([dict(params=p, lr=lr, weight_decay=d) for (lr, d), p in groups.items()], fused=True)


def logits(model, data, ix, device):
    docs, _, d = data.batch(ix, device, model.encoder)
    aux = data.auxiliary_batch(ix, device) if model.kind == "m3fend" else None
    return model.output(docs, d, aux).logits.float().cpu().tolist()


@torch.no_grad()
def evaluate(model, data, device):
    from common.metrics import metrics

    model.eval()
    values = []
    for pos in range(0, len(data.records), 16):
        values += logits(model, data, list(range(pos, min(pos + 16, len(data.records)))), device)
    preds = [dict(sample_id=r["sample_id"], domain=r["domain"], label=r["class_id"], logit=x,
                  prediction=int(x >= 0), p_fake=torch.tensor(x).sigmoid().item(),
                  body_tokens=len(t))
             for r, x, t in zip(data.records, values, data.ids, strict=True)]
    return metrics(data.records, values), preds


@torch.no_grad()
def initialize_memory(model, data, device):
    import numpy as np
    from sklearn.cluster import KMeans

    model.eval()
    feats = []
    for pos in range(0, len(data.records), 16):
        ix = list(range(pos, min(pos + 16, len(data.records))))
        docs, _, _ = data.batch(ix, device, model.encoder)
        feats.append(F.normalize(torch.cat((attention_pool(docs, model.head.attention),
                                            data.auxiliary_batch(ix, device)), -1), dim=-1, eps=1e-8).cpu())
    feats = torch.cat(feats).numpy()
    for d in range(model.head.num_domains):
        x = feats[data.d.numpy() == d]
        if len(x) < 10:
            raise ValueError("Each M3FEND source domain needs at least 10 examples")
        c = KMeans(n_clusters=10, random_state=2021, n_init=10).fit(np.ascontiguousarray(x)).cluster_centers_
        model.head.memory[d].copy_(torch.from_numpy(c).to(device))


class Stages:
    def __init__(self, model, cfg, train, device):
        from common.registry import load_component
        from common.training import make_sampler

        self.model, self.cfg, self.train = model, cfg, train
        self.local = random.Random(cfg["seed"])
        self.sampler = make_sampler(cfg, train.records)
        self.donor = torch.Generator().manual_seed(cfg["seed"] + 1)
        self.alpha = torch.Generator().manual_seed(cfg["seed"] + 2)
        self.trainer = None
        if model.kind in ("dear", "mermaid"):
            cls = getattr(load_component(model.kind, "trainer"),
                          "DEARTrainer" if model.kind == "dear" else "MERMAIDTrainer")
            self.trainer = cls(cfg, train, device)

    def stages(self):
        return self.trainer.stages() if self.trainer else [("joint", None)]

    def configure(self, stage, pair, assets):
        model = self.model
        model.zero_grad(set_to_none=True)
        if model.kind == "mermaid":
            self.trainer.setup(model.head, stage, assets, pair)
        elif model.kind == "dear":
            self.trainer.setup(model.head, stage, assets)
        # MERMAID merges experts trained in a common pretrained space. Learn
        # the shared encoder in both gate phases, after expert merge.
        trainable = stage not in ("base", "adapt", "refinement")
        model.encoder.requires_grad_(trainable)
        return trainable

    def choose(self, stage, pair):
        if self.model.kind == "mermaid":
            return self.trainer.select(stage, pair, self.local)
        return self.sampler.next()

    def steps_per_epoch(self, stage, pair):
        n, batch = len(self.train.records), self.cfg["batch_size"]
        if self.model.kind == "mermaid":
            if pair:
                n = len(self.trainer.partition[self.trainer.domains[pair[1]]]["base" if stage == "base" else "adapt"])
                batch = 16
            else:
                n = sum(len(v["adapt"]) for v in self.trainer.partition.values())
        return max(1, math.ceil(n / batch))

    def loss(self, docs, y, d, ix, stage, pair, scale, device):
        from common.objectives import objective
        from common.registry import load_component

        model, head = self.model, self.model.head
        if model.kind == "cirm_fnd":
            loss, stats = cirm_loss(head, docs, y, d, self.cfg, self.donor, self.alpha, scale)
        elif model.kind in ("mdfend", "m3fend"):
            aux = self.train.auxiliary_batch(ix, device) if model.kind == "m3fend" else None
            out = model.output(docs, d, aux)
            if aux is not None:
                loss, stats = load_component("m3fend", "loss").objective_from_output(out, y)
                return loss, stats, out.aux["memory_feature"].detach()
            # MDFEND's original objective is classification BCE.
            loss = F.binary_cross_entropy_with_logits(out.logits.float(), y.float())
            stats = {"total": loss.item()}
        elif self.trainer:
            # Reuse archived staged objectives with a pre-encoded batch; the
            # adapters change only how the full document representation arrives.
            train = self.train
            if model.kind == "dear":
                proxy = PackedHead(head)
                proxy.forward_from_hidden = lambda *_a, **_kw: dear(head, docs)
                h, a = None, None
            else:
                proxy = head
                h = pool(docs).unsqueeze(1)
                a = torch.ones(h.shape[:2], device=h.device)
            batch = lambda *_a: (h, a, y, d)
            self.trainer.train = _Batch(train, batch)
            try:
                if model.kind == "dear":
                    loss, stats = self.trainer.step(proxy, stage, ix, self.donor)
                else:
                    loss, stats = self.trainer.step(proxy, stage, ix, self.donor, pair)
            finally:
                self.trainer.train = train
        else:
            loss, stats = objective(PackedHead(head), docs, None, y, d, self.cfg, self.donor, self.alpha, scale)
        return loss, stats, None


class _Batch:
    def __init__(self, original, batch):
        self.original, self.batch = original, batch

    def __getattr__(self, name):
        return getattr(self.original, name)


def save(path, content):
    if shutil.disk_usage(path.parent).free < 29 * 2**30:
        raise RuntimeError("Insufficient room for the atomic checkpoint above the 25 GiB disk floor")
    temp = path.with_suffix(".tmp")
    torch.save(content, temp)
    os.replace(temp, path)


def write_status(path, obj):
    from common.io import write_json

    tmp = path.with_suffix(".tmp")
    write_json(tmp, obj)
    os.replace(tmp, path)


def _phase_name(stage, pair):
    if stage == "base":
        return f"base_{pair[0]}"
    return stage + ("_" + "_".join(map(str, pair)) if pair else "")


def update(model, stages, train, ix, device, stage, pair, scale, opt, encoder_trainable):
    model.train()
    if not encoder_trainable:
        model.encoder.eval()
    opt.zero_grad(set_to_none=True)
    docs, y, d = train.batch(ix, device, model.encoder)
    loss, stats, memory = stages.loss(docs, y, d, ix, stage, pair, scale, device)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Nonfinite {stage} loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), stages.cfg["grad_clip"], error_if_nonfinite=True)
    opt.step()
    if memory is not None:
        model.head.update_memory(memory, d)
    return dict(stats, total=loss.item(), gradient_norm=norm.item(), tokens=sum(docs.lengths),
                longest=max(docs.lengths))


def train_job(plan, job, rd):
    from common.checkpoint import restore_rng, rng_state
    from common.data import encoder_identity
    from common.io import jsonl, read_json
    from common.training import device_for

    cfg = job["cfg"]
    identity = job_identity(plan, job)
    if identity["encoder"] != encoder_identity(cfg):
        raise RuntimeError("Encoder changed after plan freeze")
    if cfg["model_id"] == "m3fend":
        from common.io import sha
        if sha(ROOT / "data/processed/en3/auxiliary_sidecar.jsonl") != plan["auxiliary_sha256"]:
            raise RuntimeError("M3FEND auxiliary data changed")
    device = device_for(cfg["device"])
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This campaign requires CUDA with BF16 support")
    seed(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    write_status(rd / "run_manifest.json", dict(identity=identity, cfg=cfg, pair=job["paired_frozen_runs"]))
    model = Model(cfg, identity["encoder"]).to(device)
    train = Split(cfg, "source_train", model.encoder)
    val = Split(cfg, "source_val", model.encoder)
    write_status(rd / "source_token_coverage.json", dict(train=train.stats(model.encoder),
                                                        val=val.stats(model.encoder), window=model.encoder.window))
    engine = Stages(model, cfg, train, device)
    # Inspect a parameter tensor used by every training forward.
    witness = model.encoder.encoder.encoder.layer[0].attention.self.query.weight
    original = witness.detach().cpu().clone()
    completed, assets, lineage, total = [], {}, [], 0
    previous = None
    last = rd / "last.pt"
    if last.exists():
        previous = torch.load(last, map_location="cpu", weights_only=False)
        if previous["identity"] != identity:
            raise RuntimeError("Resume identity mismatch")
        model.load_state_dict(previous["model"], strict=True)
        completed, assets, lineage, total = (previous[k] for k in ("completed", "assets", "lineage", "total"))
        restore_rng(previous["rng"], engine.sampler, engine.donor, engine.alpha)
        engine.local.setstate(previous["local"])
    elif model.kind == "m3fend":
        initialize_memory(model, train, device)
    torch.cuda.reset_peak_memory_stats(device)
    tick = time.perf_counter()
    for stage, pair in engine.stages():
        label = _phase_name(stage, pair)
        if label in completed:
            continue
        if stage == "merge":
            stage_dir = rd / "stages"
            stage_dir.mkdir(exist_ok=True)
            lineage = engine.trainer.merge(model.head, assets, stage_dir)
            completed.append(label)
            continue
        trainable = engine.configure(stage, pair, assets)
        opt = optimizer(model, cfg)
        final = stage in ("joint", "refinement", "gate_joint")
        phase_start, best, stale = 0, (-1.0, float("-inf")), 0
        if previous and previous["stage"] == label:
            if pair and stage == "adapt":
                model.load_state_dict(previous["model"], strict=True)
            opt.load_state_dict(previous["optimizer"])
            phase_start, best, stale = (previous[k] for k in ("phase_step", "best", "stale"))
        previous = None
        steps_epoch = engine.steps_per_epoch(stage, pair)
        budget = cfg["epochs"] * steps_epoch
        for step in range(phase_start, budget):
            ix = engine.choose(stage, pair)
            warm = cfg.get("warmup_epochs", 0) * steps_epoch
            ramp = cfg.get("ramp_epochs", 0) * steps_epoch
            scale = min(1., max(0., (step + 1 - warm) / max(1, ramp))) if warm + ramp else 1.
            stat = update(model, engine, train, ix, device, stage, pair, scale, opt, trainable)
            total += 1
            if total == 1 or total % 10 == 0 or (step + 1) % steps_epoch == 0:
                write_status(rd / "live.json", dict(stage=label, step=total, phase_step=step + 1,
                                                  steps_per_epoch=steps_epoch, elapsed_seconds=time.perf_counter()-tick, **stat))
            if (step + 1) % steps_epoch:
                continue
            if final:
                mt, preds = evaluate(model, val, device)
                score = (mt["domain_macro_f1"], -mt["bce"])
                if score > best:
                    best, stale = score, 0
                    save(rd / "best.pt", dict(model=model.state_dict(), identity=identity, cfg=cfg,
                                              step=total, validation=mt))
                    jsonl(rd / "predictions_source_val.jsonl", preds)
                    write_status(rd / "metrics_source_val.json", mt)
                else:
                    stale += 1
            done = step + 1 == budget or (final and stale >= cfg["patience"])
            if done:
                if pair:
                    assets[label] = {
                        "state": {k: v.detach().cpu().clone() for k, v in model.head.experts[pair[0]].state_dict().items()},
                        "metadata": {"stage": stage, "train_domain": engine.trainer.domains[pair[0]],
                                     "adapt_domain": engine.trainer.domains[pair[1]] if stage == "adapt" else None,
                                     "parent": f"base_{pair[0]}" if stage == "adapt" else None},
                    }
                completed.append(label)
            save(last, dict(model=model.state_dict(), optimizer=None if done else opt.state_dict(),
                            identity=identity, stage=label, phase_step=step + 1, total=total, completed=completed,
                            best=best, stale=stale, assets=assets, lineage=lineage, local=engine.local.getstate(),
                            rng=rng_state(engine.sampler, engine.donor, engine.alpha)))
            print(job["id"], label, f"epoch {(step + 1)//steps_epoch}", f"steps {total}",
                  f"source domain Macro-F1 {best[0]:.4f}" if final else "", flush=True)
            if done:
                break
        del opt
    delta = (witness.detach().cpu() - original).abs().max().item()
    if not delta > 0:
        raise RuntimeError("Encoder parameters did not change")
    selected = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
    selected_delta = (selected["model"]["encoder.encoder.encoder.layer.0.attention.self.query.weight"] - original).abs().max().item()
    if not selected_delta > 0:
        raise RuntimeError("Selected checkpoint has no encoder update")
    write_status(rd / "training_complete.json", dict(identity=identity, stages=completed, steps=total,
                encoder_max_abs_update=delta, selected_encoder_max_abs_update=selected_delta,
                selected_step=selected["step"], elapsed_seconds=time.perf_counter()-tick,
                peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30, lineage=lineage))


def evaluate_job(plan, job, rd):
    from common.data import encoder_identity
    from common.io import jsonl, read_json, rows, sha
    from common.training import device_for

    cfg = job["cfg"]
    identity = job_identity(plan, job)
    complete = read_json(rd / "training_complete.json")
    if cfg["model_id"] == "m3fend" and sha(ROOT / "data/processed/en3/auxiliary_sidecar.jsonl") != plan["auxiliary_sha256"]:
        raise RuntimeError("M3FEND auxiliary data changed")
    ck = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
    if not (identity == complete["identity"] == ck["identity"] and identity["encoder"] == encoder_identity(cfg)):
        raise RuntimeError("Evaluation identity mismatch")
    device = device_for(cfg["device"])
    seed(cfg)
    model = Model(cfg, identity["encoder"]).to(device)
    model.load_state_dict(ck["model"], strict=True)
    del ck
    source = Split(cfg, "source_val", model.encoder)
    _, reproduced = evaluate(model, source, device)
    original = rows(rd / "predictions_source_val.jsonl")
    if [r["sample_id"] for r in original] != [r["sample_id"] for r in reproduced]:
        raise RuntimeError("Source validation prediction coverage changed")
    diff = max(abs(p["logit"] - q["logit"]) for p, q in zip(original, reproduced))
    if diff > 1e-5:
        raise RuntimeError(f"Independent reload mismatch: {diff}")
    checkpoint_hash = sha(rd / "best.pt")
    write_status(rd / "protocol_frozen.json", dict(identity=identity, best_sha256=checkpoint_hash,
                 reload_delta=diff, selected_on="source_val", threshold=0.5))
    target = Split(dict(cfg, allow_target_evaluation=True), "target_test", model.encoder)
    mt, predictions = evaluate(model, target, device)
    jsonl(rd / "predictions_target_test.jsonl", predictions)
    write_status(rd / "result.json", dict(job=job["id"], profile=cfg["profile"], dataset=cfg["dataset"],
                 protocol=cfg["protocol"], target=cfg["target_domain"], seed=cfg["seed"],
                 model=cfg["model_id"], ablation=cfg.get("ablation"), training=complete,
                 reload_delta=diff, best_sha256=checkpoint_hash, retain_best=job["retain_best"],
                 target_metrics=mt, target_token_coverage=target.stats(model.encoder),
                 paired_frozen_runs=job["paired_frozen_runs"]))
