import random, numpy as np, torch


def rng_state(sampler, donor, alpha):
    """保存 Python/NumPy/Torch CPU/CUDA 与 sampler/donor/alpha 独立随机流。"""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "sampler": sampler.state_dict(),
        "donor": donor.get_state(),
        "alpha": alpha.get_state(),
    }


def restore_rng(s, sampler, donor, alpha):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])
    sampler.load_state_dict(s["sampler"])
    donor.set_state(s["donor"])
    alpha.set_state(s["alpha"])


def save(path, model, opt, step, cfg, identity, sampler, donor, alpha, extra=None):
    """保存下游全部参数/缓冲区、optimizer、调度步数、随机状态和 encoder 精确引用。"""
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "cfg": cfg,
            "identity": identity,
            "rng": rng_state(sampler, donor, alpha),
            "scheduler": {
                "step": step,
                "warmup_steps": cfg.get("warmup_steps", 0),
                "ramp_steps": cfg.get("ramp_steps", 0),
            },
            "scaler": None,
            "extra": extra,
        },
        path,
    )
