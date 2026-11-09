import sys, argparse, platform, time, subprocess, shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import *


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify-cuda", action="store_true")
    p.add_argument(
        "--hardware-profile", default="configs/hardware/local_rtx5060ti_16gb.yaml"
    )
    p.add_argument("--output", default="reports/ENVIRONMENT.json")
    a = p.parse_args()
    import torch, psutil, yaml

    hp = Path(a.hardware_profile)
    if hp.suffix != ".yaml":
        hp = Path("configs/hardware") / (a.hardware_profile + ".yaml")
    hardware = yaml.safe_load((ROOT / hp).read_text())
    assert hardware["hardware_profile"] == "local_rtx5060ti_16gb"
    torch.set_num_threads(6)
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "ram_total_gib": psutil.virtual_memory().total / 2**30,
        "disk_free_gib": shutil.disk_usage(ROOT).free / 2**30,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
    }
    if a.verify_cuda:
        idx = next(
            i
            for i in range(torch.cuda.device_count())
            if "5060 Ti" in torch.cuda.get_device_name(i)
        )
        device = torch.device(f"cuda:{idx}")
        info.update(
            device=str(device),
            gpu=torch.cuda.get_device_name(idx),
            capability=torch.cuda.get_device_capability(idx),
            arch_list=torch.cuda.get_arch_list(),
            dedicated_vram_gib=torch.cuda.get_device_properties(idx).total_memory
            / 2**30,
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
        probes = {}
        for name, dtype in [
            ("fp32", torch.float32),
            ("bf16", torch.bfloat16),
            ("fp16", torch.float16),
        ]:
            model = torch.nn.Conv1d(16, 32, 3).to(device)
            opt = torch.optim.AdamW(model.parameters())
            initial = model.weight.detach().clone()
            vals = []
            print("CUDA probe", name, flush=True)
            scaler = torch.amp.GradScaler(
                "cuda", enabled=name == "fp16", init_scale=256.0
            )
            for _ in range(2):
                opt.zero_grad()
                with torch.autocast("cuda", dtype=dtype, enabled=name != "fp32"):
                    x = torch.randn(4, 16, 32, device=device)
                    y = model(x)
                    loss = (y @ y.transpose(1, 2)).float().square().mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                assert all(torch.isfinite(v.grad).all() for v in model.parameters())
                scaler.step(opt)
                scaler.update()
                torch.cuda.synchronize()
                vals.append(loss.item())
            change = (initial - model.weight).abs().max().item()
            assert change > 0
            probes[name] = {
                "losses": vals,
                "parameter_max_delta": change,
                "passed": True,
                "grad_scaler_initial_scale": 256 if name == "fp16" else None,
            }
            print(name, "passed", change, flush=True)
        info.update(
            probes=probes,
            free_vram_gib=torch.cuda.mem_get_info(idx)[0] / 2**30,
            passed=True,
        )
        write_json(ROOT / "reports/HARDWARE_CHECK.json", info)
        (ROOT / "reports/HARDWARE_CHECK.md").write_text(
            "# Actual CUDA training probes\n\n" + json.dumps(info, indent=2),
            encoding="utf-8",
        )
    write_json(ROOT / a.output, info)
    (ROOT / "reports/ENVIRONMENT.md").write_text(
        "# Environment\n\n" + json.dumps(info, indent=2), encoding="utf-8"
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
