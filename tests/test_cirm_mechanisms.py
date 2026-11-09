import torch,pytest
from common.registry import build
from common.modules import grl,js,distribution
from common.objectives import donors,perturb,objective
from common.training import config
def setup():
    torch.set_num_threads(2);torch.manual_seed(1);m=build(dict(model_id='cirm_fnd',h=16,num_domains=2));h=torch.randn(4,12,16,requires_grad=True);a=torch.tensor([[1]*3+[0]*9,[1]*11+[0],[1]*7+[0]*5,[1]*12]);h=h*a.unsqueeze(-1);h.retain_grad();return m,h,a
def test_shapes_padding_complement_alpha_zero():
    m,h,a=setup();m.eval();o=m.forward_from_hidden(h,a,True);v=o.aux;assert o.logits.shape==(4,);assert v['e'].shape==(4,5,320);assert torch.allclose(v['hc']+v['hs'],h);assert torch.allclose(v['g'].sum(-1),torch.ones(4));assert (v['mask'][~a.bool()]==0).all()
    p=m.forward_from_hidden(torch.nn.functional.pad(h,(0,0,0,7)),torch.nn.functional.pad(a,(0,7)),True);assert torch.allclose(o.logits,p.logits,atol=1e-6)
    ht=perturb(v,a,torch.tensor([1,0,3,2]),torch.zeros(4,1,1));assert torch.allclose(ht,h,atol=1e-6);p=m.forward_from_hidden(ht,a,True);assert torch.allclose(v['g'],p.aux['g'],atol=1e-6);assert js(v['g'],v['g']).abs().max()<1e-7
def test_cf_stop_gradient_and_downstream():
    m,h,a=setup();o=m.forward_from_hidden(h,a,True);ht=perturb(o.aux,a,torch.tensor([1,0,3,2]),torch.full((4,1,1),.7));assert not ht.requires_grad;assert (ht[~a.bool()]==0).all();p=m.forward_from_hidden(ht,a,True);loss=js(o.aux['g'].detach(),p.aux['g']).mean()+js(distribution(o.logits).detach(),distribution(p.logits)).mean();loss.backward();assert h.grad is None;assert m.router[0].weight.grad.abs().sum()>0;assert m.mask_net[0].weight.grad.abs().sum()>0;assert m.experts[0].convs[0].weight.grad.abs().sum()>0
def test_grl_input_and_head():
    x=torch.randn(4,3,requires_grad=True);head=torch.nn.Linear(3,2);y=torch.tensor([0,1,0,1]);loss=torch.nn.functional.cross_entropy(head(x),y);gx,gw=torch.autograd.grad(loss,(x,head.weight));loss2=torch.nn.functional.cross_entropy(head(grl(x)),y);rx,rw=torch.autograd.grad(loss2,(x,head.weight));assert torch.allclose(rx,-gx);assert torch.allclose(rw,gw)
def test_donor_and_no_donor():
    y=torch.tensor([0,1,0,1]);d=torch.tensor([0,0,1,1]);g=torch.Generator().manual_seed(1);ix,valid=donors(y,d,g);assert valid.all();assert (y[ix]==y).all();assert (d[ix]!=d).all();ix,valid=donors(y,torch.zeros_like(d),g);assert not valid.any()
    m,h,a=setup();c=config('CIRM-FND/configs/smoke.yaml');c['num_domains']=2;loss,stat=objective(m,h,a,y,torch.zeros_like(d),c,g,g);assert stat['route']==0 and stat['prediction']==0;loss.backward();assert torch.isfinite(loss)
def test_ablation_contributions_and_controls():
    from common.io import ROOT
    for path in (ROOT/'CIRM-FND/configs/ablations').glob('*.yaml'):
        c=config(path);c.update(h=16,num_domains=2);m=build(c);_,h,a=setup();g=torch.Generator().manual_seed(1);loss,s=objective(m,h,a,torch.tensor([0,1,0,1]),torch.tensor([0,0,1,1]),c,g,g)
        assert torch.isfinite(loss)
        for k,w in c['loss'].items():
            if w==0:assert s['weighted_'+k]==0
def test_grl_reaches_trainable_features():
    for mid in ['eann_text','plain_moe']:
        c={'model_id':mid,'h':16,'num_domains':2,'grl_z':True};m=build(c);h=torch.randn(4,12,16);a=torch.ones(4,12,dtype=torch.long);o=m.forward_from_hidden(h,a,True);loss=torch.nn.functional.cross_entropy(m.domain_head(grl(o.aux['z'])),torch.tensor([0,1,0,1]));loss.backward();assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in m.named_parameters() if not n.startswith('domain_head'))
