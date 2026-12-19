import torch
from tests.test_issue10_stage0 import _TinyBackbone
from issue10.stage2a_model import CIRMv2Stage2AModel
from issue10.stage2a_preflight import STAGE2A_FOLDS, stage2a_cell_configs

def test_phase_a():
    assert len(set(STAGE2A_FOLDS)) == 12
    for fold in STAGE2A_FOLDS:
        cfg, = stage2a_cell_configs(*fold).values()
        assert cfg["seed"] == 2021 and cfg["mixup_weight"] == 0 and cfg["ortho_w_weight"] == .5
    torch.manual_seed(11)
    model = CIRMv2Stage2AModel(_TinyBackbone(vocab=100,h=32,n_layers=4),pad_token_id=0,
        moe_start_layer=2,mix_layers=2,use_bf16=False,grad_checkpointing=True)
    assert len(model.attn_adapters)==8 and len(model.moe_adapters)==4
    assert all(not p.requires_grad for m in model.attn_adapters+model.moe_adapters for p in m.base.parameters())
    x = [[[1,5,2]],[[1,6,7,2]]]
    for _ in range(4):
        out=model.forward_chunks(x,torch.device("cpu"))
        (out.logits.sum()+out.drift).backward()
    assert all(m.lora_b.weight.grad is not None for m in model.attn_adapters)
    model.load_trainable_state_dict(model.trainable_state_dict())
