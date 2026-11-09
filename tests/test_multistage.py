import torch,random
from common.registry import build
from common.multistage import DEARTrainer,MERMAIDTrainer,phase_label
from common.training import optimizer
def test_dear_frozen_discriminators_generators_update():
    torch.set_num_threads(2);torch.manual_seed(12)
    class Data:
        def batch(self,ids,device):return torch.randn(len(ids),12,16),torch.ones(len(ids),12,dtype=torch.long),torch.tensor([0,1,0,1]),torch.tensor([0,0,1,1])
    cfg={'h':16,'num_domains':2,'model_id':'dear','lr':.0003,'weight_decay':.01};m=build(cfg);t=DEARTrainer(cfg,Data(),'cpu');g=torch.Generator().manual_seed(12)
    for phase in ['representation_cp','refinement']:
        t.setup(m,phase,{});assert all(p.grad is None for p in m.parameters());opt=optimizer(m,cfg);before={n:p.detach().clone() for n,p in m.named_parameters()};loss,stats=t.step(m,phase,[0,1,2,3],g);loss.backward();opt.step();changed={n for n,p in m.named_parameters() if not torch.equal(p,before[n])};assert changed
        if phase=='refinement':assert all(n.startswith(('content_generator','event_generator')) for n in changed)
        else:assert stats['cp_delta']>0 and any(n.startswith('pooler') for n in changed)
def test_mermaid_partition_and_stage_completeness():
    class Data:
        mapping={'a':0,'b':1,'c':2}
        records=[{'domain':d,'class_id':i%2,'sample_id':d+str(i)} for d in ['a','b','c'] for i in range(12)]
    t=MERMAIDTrainer({'num_domains':3,'batch_size':12},Data(),'cpu');stages=t.stages();assert sum(s=='base' for s,_ in stages)==3;assert sum(s=='adapt' for s,_ in stages)==6;assert [s for s,_ in stages][-3:]==['merge','gate_domain','gate_joint']
    for d,p in t.partition.items():assert not set(p['base'])&set(p['adapt'])
    for stage,pair in stages:
        if stage in ['base','adapt']:
            ids=t.select(stage,pair,random.Random(2));assert all(Data.records[i]['domain']==t.domains[pair[1]] for i in ids)

def test_mermaid_assets_feed_adaptation_and_ties(tmp_path):
    import copy
    class Data:
        mapping={'a':0,'b':1,'c':2}
        records=[{'domain':d,'class_id':i%2,'sample_id':d+str(i)} for d in ['a','b','c'] for i in range(12)]
    cfg={'model_id':'mermaid','h':16,'num_domains':3,'batch_size':12,'target_domain':'sealed'}
    model=build(cfg);trainer=MERMAIDTrainer(cfg,Data(),'cpu');assets={}
    for stage,pair in trainer.stages():
        if pair:
            trainer.setup(model,stage,assets,pair)
            with torch.no_grad():next(model.experts[pair[0]].parameters()).add_(.001)
            assets[phase_label(stage,pair)]={'state':copy.deepcopy(model.experts[pair[0]].state_dict()),'metadata':{'sample_ids':['source-only'],'parent':f'base_{pair[0]}' if stage=='adapt' else None}}
        elif stage=='merge':
            lineage=trainer.merge(model,assets,tmp_path)
            assert len(lineage)==3 and all(len(row['parents'])==3 for row in lineage)
    assert set(assets)=={'base_0','base_1','base_2','adapt_0_1','adapt_0_2','adapt_1_0','adapt_1_2','adapt_2_0','adapt_2_1'}
