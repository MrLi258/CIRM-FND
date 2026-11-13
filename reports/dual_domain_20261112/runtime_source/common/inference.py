"""从实际 run/checkpoint 组装完整纯正文模型；不依赖训练域标签。"""

from pathlib import Path
import torch

from common.io import ROOT, sha
from common.data import encoder_identity, split_path
from common.modules import TextModel
from common.registry import build
from common.training import code_hash, device_for


def load_text_detector(run_dir, device="auto", allow_code_change=False):
    """加载 best.pt 的全部下游参数和精确共享 encoder；返回模型与配置。

    只接受本地可信实验 checkpoint（其中有 optimizer/RNG 的 Python 对象）。
    MDFEND/M3FEND 需要已知领域/辅助输入，应走它们的 reference evaluate 入口。
    代码重构后的旧 checkpoint 要显式 allow_code_change；不影响训练 resume 校验。
    """
    path = Path(run_dir)
    if not path.is_absolute():
        path = ROOT / path
    checkpoint = torch.load(path / "best.pt", map_location="cpu", weights_only=False)
    cfg = checkpoint["cfg"]
    if cfg["model_id"] in {"mdfend", "m3fend"}:
        raise ValueError(
            "Reference models require known-domain/auxiliary inputs; use evaluate.py"
        )
    if checkpoint["identity"]["code_hash"] != code_hash() and not allow_code_change:
        raise ValueError(
            "Code identity changed; verify reload first, then explicitly allow code change"
        )
    identity = encoder_identity(cfg)
    assert identity == checkpoint["identity"]["encoder"]
    assert (
        sha(split_path(cfg) / "manifest.json")
        == checkpoint["identity"]["split_manifest_hash"]
    )
    head = build(cfg)
    head.load_state_dict(checkpoint["model"], strict=True)
    model = TextModel(head, str(ROOT / identity["path"]), max_length=cfg["max_length"])
    return model.to(device_for(device)).eval(), cfg
