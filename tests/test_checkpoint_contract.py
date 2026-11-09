import copy,torch
from common.registry import build
from common.data import BalancedSampler
from common.checkpoint import rng_state,restore_rng
from common.objectives import objective
from common.training import config,seed_all,optimizer
def test_cpu_interrupted_resume_equivalence(tmp_path):
    seed_all(12);torch.set_num_threads(2);c=config('CIRM-FND/configs/smoke.yaml');c.update(h=16,num_domains=2);m=build(c);opt=optimizer(m,c);rr=[{'domain':str(i%2)} for i in range(12)];s=BalancedSampler(rr,4,12);d=torch.Generator().manual_seed(2);a=torch.Generator().manual_seed(3);h=torch.randn(12,12,16);mask=torch.ones(12,12,dtype=torch.long);labels=torch.tensor([i%3==0 for i in range(12)]).long();domains=torch.tensor([i%2 for i in range(12)])
    def step():
        ix=s.next();opt.zero_grad();loss,_=objective(m,h[ix],mask[ix],labels[ix],domains[ix],c,d,a);loss.backward();opt.step();return ix,loss.item()
    step();checkpoint={'model':copy.deepcopy(m.state_dict()),'opt':copy.deepcopy(opt.state_dict()),'rng':rng_state(s,d,a)};torch.save(checkpoint,tmp_path/'resume.pt');expected=step();params=copy.deepcopy(m.state_dict());loaded=torch.load(tmp_path/'resume.pt',weights_only=False);m.load_state_dict(loaded['model']);opt.load_state_dict(loaded['opt']);restore_rng(loaded['rng'],s,d,a);actual=step();assert expected==actual
    for k in params:assert torch.allclose(params[k],m.state_dict()[k],atol=1e-7),k
def test_groupdro_state():
    m=build({'model_id':'groupdro','h':16,'num_domains':2});m.log_q.copy_(torch.tensor([-.3,-1.4]));other=build({'model_id':'groupdro','h':16,'num_domains':2});other.load_state_dict(m.state_dict());assert torch.equal(m.log_q,other.log_q)
def test_m3_memory_registration_and_batch_one():
    m=build({'model_id':'m3fend','h':16,'num_domains':3});m.eval();assert 'weight' in dict(m.named_parameters());assert 'memory' in m.state_dict();m.memory.normal_();other=build({'model_id':'m3fend','h':16,'num_domains':3});other.load_state_dict(m.state_dict());other.eval();h=torch.randn(1,12,16);a=torch.ones(1,12,dtype=torch.long);aux=torch.randn(1,222);o=m.forward_from_hidden(h,a,domain=torch.tensor([0]),auxiliary=aux);p=other.forward_from_hidden(h,a,domain=torch.tensor([0]),auxiliary=aux);assert o.logits.shape==(1,);assert torch.equal(o.logits,p.logits)
