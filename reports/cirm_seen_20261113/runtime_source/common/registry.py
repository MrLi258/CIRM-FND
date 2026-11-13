"""按模型目录加载网络、损失和阶段训练器；目录名允许包含连字符。"""

import importlib.util
from functools import lru_cache
from common.io import ROOT

DIRECTORIES = {
    "erm": "ERM",
    "textcnn": "TextCNN",
    "bigru": "BiGRU",
    "plain_moe": "PlainMoE",
    "eann_text": "EANN-Text",
    "vrex": "VREx",
    "groupdro": "GroupDRO",
    "cirm_fnd": "CIRM-FND",
    "mdfend": "MDFEND",
    "m3fend": "M3FEND",
    "dear": "DEAR",
    "mermaid": "MERMAID",
}


@lru_cache(maxsize=None)
def load_component(model_id, component):
    """显式目录路由，避免在公共训练器中堆积每种方法的实现细节。"""
    if component not in {"model", "loss", "trainer"}:
        raise ValueError(f"Unknown model component: {component}")
    spec = importlib.util.spec_from_file_location(
        component + "_" + model_id, ROOT / DIRECTORIES[model_id] / (component + ".py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model_class(model_id):
    return load_component(model_id, "model").Model


def build(cfg):
    return load_model_class(cfg["model_id"])(**cfg)
