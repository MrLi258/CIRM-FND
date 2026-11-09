import sys,argparse,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.parse_args();results=[]
    for ckpath in sorted(ROOT.glob('*/outputs/**/best.pt')):
        rd=ckpath.parent
        if not (rd/'reload_check.json').exists():continue
        ck=torch.load(ckpath,map_location='cpu',weights_only=False);c=ck['cfg'];sp=ROOT/'data/splits'/c['dataset']/c['protocol']/c['target_domain'];train=set((sp/'source_train.ids').read_text().splitlines());val=set((sp/'source_val.ids').read_text().splitlines());logs=rows(rd/'train_log.jsonl');predictions=rows(rd/'predictions_source_val.jsonl');assert all(set(r['sample_ids'])<=train for r in logs);assert {r['sample_id'] for r in predictions}<=val;assert all(k in ck['rng'] for k in ['python','numpy','torch','cuda','sampler','donor','alpha']);assert 'optimizer' in ck and 'scheduler' in ck
        extra={}
        if c['model_id']=='groupdro':
            q=ck['model']['log_q'].exp();assert torch.isfinite(q).all() and abs(q.sum().item()-1)<1e-6;extra['q']=q.tolist()
        if c['model_id']=='m3fend':
            mem=ck['model']['memory'];assert mem.shape==(3,10,990) and torch.isfinite(mem).all() and mem.abs().sum()>0;assert read_json(rd/'parameter_updates.json')['weight']>0;extra.update(memory_shape=list(mem.shape),lnn_updated=True)
        if c['model_id']=='dear':
            assert {r['phase'] for r in logs}=={'representation_cp','refinement'};changes=read_json(rd/'stages/refinement_updates.json');assert all(v==0 for k,v in changes.items() if not k.startswith(('content_generator','event_generator')));extra['refinement_frozen_discriminators_verified']=True
        if c['model_id']=='mermaid':
            lineage=read_json(rd/'lineage.json');assert len(lineage)==c['num_domains']
            for entry in lineage:
                assert c['target_domain'] not in entry['source_domains']
                for parent in entry['parents']:assert set(parent['sample_ids'])<=train
            phases={r['phase'] for r in logs};assert sum(x.startswith('base_') for x in phases)==c['num_domains'];assert sum(x.startswith('adapt_') for x in phases)==c['num_domains']*(c['num_domains']-1);assert {'gate_domain','gate_joint'}<=phases;extra['lineage_passed']=True
        results.append({'run_dir':str(rd.relative_to(ROOT)),'model_id':c['model_id'],'stage':c['run_stage'],'train_ids_valid':True,'validation_ids_valid':True,'rng_state_complete':True,**extra})
    write_json(ROOT/'reports/RUN_AUDIT.json',{'passed':True,'runs':results});print('Audited',len(results),'completed runs')
if __name__=='__main__':main()
