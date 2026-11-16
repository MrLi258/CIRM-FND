import sys, os, argparse, random, time, math, hashlib, subprocess, traceback, copy
import numpy as np, torch, yaml, psutil
import datetime, json, shutil
from pathlib import Path
from common.io import ROOT, sha, read_json, write_json, rows, jsonl
from common.registry import build, DIRECTORIES
from common.data import (
    BalancedSampler,
    encoder_identity,
    get_features,
    select_records,
    split_path,
)
from common.objectives import objective
from common.metrics import metrics
from common.checkpoint import save, restore_rng
from common.runtime_locks import serialized


def seed_all(seed):
    """统一 Python/NumPy/CPU/CUDA seed；固定 6 个 CPU 线程，不启用 cuDNN benchmark。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark = False


def device_for(request):
    if request == "cpu":
        return torch.device("cpu")
    hw = read_json(ROOT / "reports/HARDWARE_CHECK.json")
    assert hw["passed"]
    return torch.device(hw["device"] if request == "auto" else request)


def config(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def hardware_config(cfg, requested=None):
    name = requested or cfg.get("hardware_profile", "local_rtx5060ti_16gb")
    if name != "local_rtx5060ti_16gb":
        raise ValueError(
            "Only measured local_rtx5060ti_16gb hardware profile is supported"
        )
    cfg["hardware_profile"] = name
    hw = config(Path("configs/hardware") / (name + ".yaml"))
    if cfg.get("gradient_accumulation_steps", 1) != 1:
        raise ValueError(
            "Only full logical batch steps are implemented; gradient accumulation is not accepted"
        )
    return hw


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def code_hash():
    """训练身份：公共代码与各模型全部 Python 组件；loss/trainer 的变化也会改变身份。"""
    files = sorted(
        list((ROOT / "common").glob("*.py"))
        + [p for d in DIRECTORIES.values() for p in (ROOT / d).glob("*.py")]
    )
    return hashlib.sha256("".join(sha(f) for f in files).encode()).hexdigest()


class ReferenceSampler:
    def __init__(self, records, batch_size, seed):
        self.rng = random.Random(seed)
        self.n = len(records)
        self.batch_size = batch_size

    def next(self):
        return self.rng.sample(range(self.n), self.batch_size)

    def state_dict(self):
        return {"random": self.rng.getstate()}

    def load_state_dict(self, s):
        self.rng.setstate(s["random"])


def make_sampler(cfg, records):
    return (
        ReferenceSampler
        if cfg["protocol"] == "upstream_seen_domain" and not cfg.get("seen_balanced")
        else BalancedSampler
    )(records, cfg["batch_size"], cfg["seed"])


def optimizer(model, cfg):
    """AdamW：bias/一维参数不衰减，其余用 cfg.weight_decay；固定学习率，无 LR scheduler。"""
    decay = []
    nodecay = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (nodecay if p.ndim < 2 or name.endswith("bias") else decay).append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg["weight_decay"]},
            {"params": nodecay, "weight_decay": 0},
        ],
        lr=cfg["lr"],
    )


@torch.no_grad()
def evaluate(model, data, device, cfg):
    """只评估调用者授权的数据视图；按域等权 F1 选模，分批推理 B=16。"""
    model.eval()
    logits = []
    for i in range(0, len(data.records), 16):
        ix = list(range(i, min(i + 16, len(data.records))))
        h, a, y, d = data.batch(ix, device)
        kw = {"domain": d}
        if cfg["model_id"] == "m3fend":
            kw["auxiliary"] = data.auxiliary_batch(ix, device)
        logits += model.forward_from_hidden(h, a, **kw).logits.float().cpu().tolist()
    result = metrics(data.records, logits)
    predictions = [
        dict(
            sample_id=r["sample_id"],
            domain=r["domain"],
            label=r["class_id"],
            logit=v,
            p_fake=float(torch.tensor(v).sigmoid()),
            prediction=int(v >= 0),
        )
        for r, v in zip(data.records, logits)
    ]
    return result, predictions


def train_step(model, opt, data, indices, device, cfg, donor, alpha, scale=1.0):
    """一个完整逻辑 batch：全部开启目标→backward→全局范数裁剪→AdamW→可选 memory 写入。"""
    model.train()
    h, a, y, d = data.batch(indices, device)
    opt.zero_grad(set_to_none=True)
    if cfg["model_id"] == "m3fend":
        out = model.forward_from_hidden(
            h, a, domain=d, auxiliary=data.auxiliary_batch(indices, device)
        )
        from common.registry import load_component

        loss, stats = load_component("m3fend", "loss").objective_from_output(out, y)
    else:
        loss, stats = objective(model, h, a, y, d, cfg, donor, alpha, scale)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
    opt.step()
    if cfg["model_id"] == "m3fend":
        model.update_memory(out.aux["memory_feature"].detach(), d)
    stats["gradient_norm"] = norm.item()
    return stats


@serialized("resource_calibration")
def calibrate(cfg, data, device):
    """真实源特征上临时模型完整运行 3 步；记录身份/显存/内存/时间，不改变正式初始化。"""
    keycfg = {
        k: cfg[k]
        for k in [
            "model_id",
            "implementation_variant",
            "dataset",
            "num_domains",
            "profile",
            "run_stage",
            "batch_size",
            "max_length",
            "compute_dtype",
            "cache_mode",
            "h",
            "loss",
        ]
    }
    keycfg.update(
        ablation=cfg.get("ablation"),
        torch=torch.__version__,
        gpu=str(device),
        code_hash=code_hash(),
    )
    keycfg.update(
        encoder=encoder_identity(cfg),
        split_manifest_hash=sha(split_path(cfg) / "manifest.json"),
        source_ids_hash=hashlib.sha256(
            "\n".join(r["sample_id"] for r in data.records).encode()
        ).hexdigest(),
    )
    key = hashlib.sha256(json.dumps(keycfg, sort_keys=True).encode()).hexdigest()
    rp = ROOT / "reports/RESOURCE_CALIBRATION.json"
    report = read_json(rp) if rp.exists() else {}
    if key in report:
        return report[key]
    seed_all(cfg["seed"])
    m = build(cfg).to(device)
    opt = optimizer(m, cfg)
    sampler = make_sampler(cfg, data.records)
    donor = torch.Generator().manual_seed(91)
    alpha = torch.Generator().manual_seed(92)
    if cfg["model_id"] == "m3fend":
        m.initialize_memory(data, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    logs = []
    for step in range(3):
        logs.append(train_step(m, opt, data, sampler.next(), device, cfg, donor, alpha))
    sync(device)
    elapsed = time.perf_counter() - start
    allocated = (
        torch.cuda.max_memory_allocated(device) / 2**30
        if device.type == "cuda"
        else 0.0
    )
    reserved = (
        torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0.0
    )
    free = torch.cuda.mem_get_info(device)[0] / 2**30 if device.type == "cuda" else None
    assert reserved < 12 and (free is None or free >= 2), "GPU resource budget exceeded"
    record = dict(
        key=key,
        config=keycfg,
        steps=3,
        seconds_per_step=elapsed / 3,
        peak_allocated_gib=allocated,
        peak_reserved_gib=reserved,
        free_vram_gib=free,
        ram_gib=psutil.Process().memory_info().rss / 2**30,
        passed=True,
        batch_size=cfg["batch_size"],
        compute_dtype="float32",
        cache_mode=cfg["cache_mode"],
        logs=logs,
    )
    report[key] = record
    write_json(rp, report)
    del m, opt
    torch.cuda.empty_cache()
    return record


def run(cfg, resume=None, stop_after_phases=None):
    """入口流水线：协议检查→源数据/缓存→资源校准→模型训练→源选模→独立进程恢复检查。"""
    hardware_config(cfg)
    if cfg["profile"] not in ["matched_frozen_v1", "upstream_compat_v1"]:
        raise ValueError(
            "This runner is validated only for frozen profiles; finetuning requires an explicitly implemented online trainer"
        )
    if cfg.get("compute_dtype") != "float32":
        raise ValueError(
            "This validated frozen runner uses FP32 computation and FP16 storage; do not silently coerce requested AMP"
        )
    device = device_for(cfg["device"])
    seed_all(cfg["seed"])
    reference = cfg["protocol"] == "upstream_seen_domain"
    if cfg["model_id"] in ["mdfend", "m3fend"] and not reference and not cfg.get("unseen_mean_domain"):
        raise ValueError("Reference model forbidden in DG")
    cfg["num_domains"] = len(read_json(split_path(cfg) / "source_domain_mapping.json"))
    requested = copy.deepcopy(cfg)
    train = get_features(cfg, select_records(cfg, "source_train"), device)
    val = get_features(cfg, select_records(cfg, "source_val"), device)
    if cfg["model_id"] == "m3fend":
        from common.reference import attach_auxiliary

        attach_auxiliary(train, cfg)
        attach_auxiliary(val, cfg)
    if cfg["model_id"] in ["dear", "mermaid"]:
        from common.multistage import run_multistage

        return run_multistage(cfg, train, val, device, resume, stop_after_phases)
    if stop_after_phases:
        raise ValueError("--stop-after-phases is for DEAR/MERMAID only")
    calibration = calibrate(cfg, train, device)
    cfg.update(
        {k: calibration[k] for k in ["batch_size", "compute_dtype", "cache_mode"]}
    )
    seed_all(cfg["seed"])
    model = build(cfg).to(device)
    opt = optimizer(model, cfg)
    sampler = make_sampler(cfg, train.records)
    donor = torch.Generator().manual_seed(cfg["seed"] + 1)
    alpha = torch.Generator().manual_seed(cfg["seed"] + 2)
    if cfg["model_id"] == "m3fend":
        model.initialize_memory(train, device)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    run_dir = (
        ROOT
        / DIRECTORIES[cfg["model_id"]]
        / "outputs"
        / cfg["dataset"]
        / cfg["protocol"]
        / cfg["target_domain"]
        / cfg["profile"]
        / cfg["run_stage"]
        / str(cfg["seed"])
        / (stamp + ("_" + cfg["ablation"] if cfg.get("ablation") else ""))
    )
    run_dir.mkdir(parents=True)
    identity = {
        "code_hash": code_hash(),
        "encoder": encoder_identity(cfg),
        "split_manifest_hash": sha(split_path(cfg) / "manifest.json"),
        "data_manifest": read_json(split_path(cfg) / "manifest.json"),
        "train_ids_hash": hashlib.sha256(
            "\n".join(r["sample_id"] for r in train.records).encode()
        ).hexdigest(),
        "config_hash": hashlib.sha256(
            json.dumps(cfg, sort_keys=True).encode()
        ).hexdigest(),
    }
    start_step = 0
    best = (-1.0, float("-inf"))
    best_step = 0
    stale = 0
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        assert ck["identity"] == identity, "resume identity mismatch"
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        restore_rng(ck["rng"], sampler, donor, alpha)
        start_step = ck["step"]
        best = tuple(ck["extra"]["best"])
        best_step = ck["extra"]["best_step"]
        stale = ck["extra"].get("stale", 0)
        previous = Path(resume).parent
        for name in [
            "best.pt",
            "last.pt",
            "metrics.json",
            "predictions_source_val.jsonl",
        ]:
            assert (
                previous / name
            ).exists(), (
                "resume needs companion best/last and source validation artifacts"
            )
            shutil.copy2(previous / name, run_dir / name)
    write_json(run_dir / "requested_config.json", requested)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )
    write_json(
        run_dir / "run_manifest.json",
        dict(
            identity=identity,
            calibration_key=calibration["key"],
            command=" ".join(sys.argv),
            device=str(device),
            train_n=len(train.records),
            val_n=len(val.records),
            train_cache=str(train.path),
            val_cache=str(val.path),
            selection="source_val_domain_macro_f1_then_bce_then_earlier",
            paper_result_reproduced=False,
        ),
    )
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    steps_epoch = math.ceil(len(train.records) / cfg["batch_size"])
    total = cfg["steps"] or cfg["epochs"] * steps_epoch
    interval = min(10, steps_epoch) if cfg["run_stage"] != "formal" else steps_epoch
    start = time.perf_counter()
    log = []
    curve = []
    for step in range(start_step, total):
        warm = (
            cfg.get("warmup_epochs", 0) * steps_epoch
            if cfg["run_stage"] == "formal"
            else cfg.get("warmup_steps", 0)
        )
        ramp = (
            cfg.get("ramp_epochs", 0) * steps_epoch
            if cfg["run_stage"] == "formal"
            else cfg.get("ramp_steps", 0)
        )
        scale = (
            1.0
            if warm + ramp == 0
            else min(1.0, max(0.0, (step + 1 - warm) / max(1, ramp)))
        )
        ids = sampler.next()
        tick = time.perf_counter()
        stat = train_step(model, opt, train, ids, device, cfg, donor, alpha, scale)
        sync(device)
        stat.update(
            step=step + 1,
            phase="joint",
            auxiliary_scale=scale,
            lr=cfg["lr"],
            seconds=time.perf_counter() - tick,
            sample_ids=[train.records[i]["sample_id"] for i in ids],
        )
        log.append(stat)
        with open(run_dir / "train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(stat) + "\n")
        if (step + 1) % interval == 0 or step + 1 == total:
            mt, pr = evaluate(model, val, device, cfg)
            curve.append(dict(step=step + 1, **mt))
            score = (mt["domain_macro_f1"], -mt["bce"])
            improved = score > best
            if improved:
                best = score
                best_step = step + 1
                stale = 0
            else:
                stale += 1
            extra = {"best": best, "best_step": best_step, "stale": stale}
            save(
                run_dir / "last.pt",
                model,
                opt,
                step + 1,
                cfg,
                identity,
                sampler,
                donor,
                alpha,
                extra,
            )
            if improved:
                save(
                    run_dir / "best.pt",
                    model,
                    opt,
                    step + 1,
                    cfg,
                    identity,
                    sampler,
                    donor,
                    alpha,
                    extra,
                )
                write_json(
                    run_dir / "metrics.json",
                    dict(split="source_val", step=step + 1, **mt),
                )
                jsonl(run_dir / "predictions_source_val.jsonl", pr)
            print(
                cfg["model_id"],
                cfg["run_stage"],
                step + 1,
                stat["total"],
                mt["domain_macro_f1"],
                flush=True,
            )
            if cfg["run_stage"] == "formal" and stale >= cfg["patience"]:
                break
    delta = {
        n: (p - initial[n]).abs().max().item() for n, p in model.named_parameters()
    }
    assert (resume and not log) or any(v > 0 for v in delta.values())
    write_json(run_dir / "parameter_updates.json", delta)
    jsonl(run_dir / "learning_curve.jsonl", curve)
    if not log:
        jsonl(run_dir / "train_log.jsonl", [])
    write_json(
        run_dir / "resource_usage.json",
        {
            "elapsed_seconds": time.perf_counter() - start,
            "optimizer_steps": len(log),
            "parameters": sum(p.numel() for p in model.parameters()),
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
            "ram_gib": psutil.Process().memory_info().rss / 2**30,
            "batch_size": cfg["batch_size"],
            "dtype": cfg["compute_dtype"],
            "cache": cfg["cache_mode"],
        },
    )
    del model, opt, initial
    torch.cuda.empty_cache()
    command = [
        sys.executable,
        str(ROOT / "scripts/evaluate_run.py"),
        "--run-dir",
        str(run_dir),
        "--split",
        "source_val",
        "--reload-check",
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    (run_dir / "reload_process.log").write_text(
        result.stdout + "\n" + result.stderr, encoding="utf-8"
    )
    assert result.returncode == 0, result.stderr
    print("RUN_DIR", run_dir, flush=True)
    return run_dir


def main():
    """模型目录 train.py 的公共 CLI；--resume 只接受代码/配置/数据/编码器身份全匹配。"""
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--device")
    p.add_argument("--seed", type=int)
    p.add_argument("--resume")
    p.add_argument("--hardware-profile")
    p.add_argument("--stop-after-phases", type=int)
    a = p.parse_args()
    cfg = config(Path(a.config))
    hardware_config(cfg, a.hardware_profile)
    for k in ["device", "seed"]:
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    run(cfg, a.resume, a.stop_after_phases)


if __name__ == "__main__":
    main()
