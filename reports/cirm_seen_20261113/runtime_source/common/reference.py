import json, types, torch
from common.io import ROOT


def attach_auxiliary(data, cfg):
    needed = {r["sample_id"] for r in data.records}
    side = {}
    with open(
        ROOT / "data/processed" / cfg["dataset"] / "auxiliary_sidecar.jsonl",
        encoding="utf-8",
    ) as f:
        for line in f:
            r = json.loads(line)
            if r["sample_id"] in needed:
                value = (
                    r["content_emotion"]
                    + r["comments_emotion"]
                    + r["emotion_gap"]
                    + r["style_feature"]
                )
                assert len(value) == 222
                side[r["sample_id"]] = value
    assert set(side) == needed
    values = torch.tensor(
        [side[r["sample_id"]] for r in data.records], dtype=torch.float32
    )
    assert torch.isfinite(values).all()
    data.auxiliary = values
    data.auxiliary_batch = types.MethodType(
        lambda self, indices, device: self.auxiliary[indices].to(device), data
    )
