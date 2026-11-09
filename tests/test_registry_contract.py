import torch,pytest
from common.registry import build
def test_text_heads_ignore_inference_domain():
    torch.set_num_threads(2);h=torch.randn(1,12,16);a=torch.ones(1,12,dtype=torch.long)
    for mid in ['erm','textcnn','bigru','plain_moe','eann_text','vrex','groupdro','cirm_fnd','dear','mermaid']:
        m=build({'model_id':mid,'h':16,'num_domains':2}).eval();x=m.forward_from_hidden(h,a);y=m.forward_from_hidden(h,a,domain=torch.tensor([99]));assert x.logits.shape==(1,);assert torch.isfinite(x.logits).all();assert torch.equal(x.logits,y.logits)
def test_reference_requires_extra_input():
    for mid in ['mdfend','m3fend']:
        m=build({'model_id':mid,'h':16,'num_domains':3}).eval()
        with pytest.raises(ValueError):m.forward_from_hidden(torch.randn(1,12,16),torch.ones(1,12,dtype=torch.long))
