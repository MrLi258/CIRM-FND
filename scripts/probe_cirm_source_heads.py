"""Frozen best-checkpoint inference on SOURCE validation only; no gradients or updates."""
import sys, json, io, zipfile, hashlib, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from common.registry import build
from common.data import select_records, split_path
from common.modules import mean_pool
torch.set_num_threads(2)
F=ROOT/'reports/cirm_full_20261109'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
out=[]
for j in read(F/'campaign.json')['jobs'][:36]:
    cfg=j['cfg']
    if cfg['dataset']=='weibo21' and cfg['seed']!=2021:continue
    rd=Path(read(F/'results'/f"{j['job_id']}.json")['run_dir'])
    archive=read(rd/'archive.json')
    with zipfile.ZipFile(archive['archive']) as z:blob=z.read('best.pt')
    assert hashlib.sha256(blob).hexdigest()==archive['entries']['best.pt']['sha256']
    ck=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False);del blob
    assert ck['cfg']==cfg and ck['step']==read(rd/'metrics.json')['step']
    model=build(cfg).to('cuda').eval();model.load_state_dict(ck['model'],strict=True);del ck
    rr=select_records(cfg,'source_val'); manifest=read(rd/'run_manifest.json'); cache=read(Path(manifest['val_cache'])/'complete.json')
    assert cache['contract']['ids']==[r['sample_id'] for r in rr]
    mapping=read(split_path(cfg)/'source_domain_mapping.json')
    matrices={k:np.zeros((cfg['num_domains'],cfg['num_domains']),dtype=int) for k in ['invariant','specific']}
    masks=[];total_tokens=0;near_one=0;gs=[];ce=[]
    with torch.inference_mode():
        for pos in range(0,len(rr),32):
            hh=[];aa=[]
            for p in cache['paths'][pos:pos+32]:
                with np.load(ROOT/p) as x:hh.append(x['h']);aa.append(x['a'])
            h=torch.tensor(np.stack(hh),dtype=torch.float32,device='cuda');a=torch.tensor(np.stack(aa),device='cuda')
            h=h*a.unsqueeze(-1);m=model.mask_net(h).sigmoid()*a.unsqueeze(-1)
            c=mean_pool(m*h,a);u=mean_pool((1-m)*h,a)
            labels=torch.tensor([mapping[r['domain']] for r in rr[pos:pos+32]],device='cuda')
            for key,features in [('invariant',c),('specific',u)]:
                logits=getattr(model,key)(features)
                pred=logits.argmax(-1)
                for y,p in zip(labels.cpu().tolist(),pred.cpu().tolist()):matrices[key][y,p]+=1
                if key=='invariant':ce.extend(torch.nn.functional.cross_entropy(logits,labels,reduction='none').cpu().tolist())
            valid=m.squeeze(-1)[a.bool()];masks.append(valid.sum().item());total_tokens+=valid.numel();near_one+=(valid>.95).sum().item()
            gs.extend(model.router(c).softmax(-1).cpu().tolist())
    gates=np.array(gs);ent=lambda g:-(g*np.log(np.maximum(g,1e-12))).sum(-1)
    record=dict(job_id=j['job_id'],dataset=cfg['dataset'],target=cfg['target_domain'],seed=cfg['seed'],n=len(rr),source_only=True,
      domain_macro_accuracy={k:float(np.mean(np.diag(v)/v.sum(1))) for k,v in matrices.items()},
      domain_confusion={k:v.tolist() for k,v in matrices.items()},invariant_ce_mean=statistics.mean(ce),
      mask_mean=sum(masks)/total_tokens,mask_over_095_fraction=near_one/total_tokens,
      gate_mean=gates.mean(0).tolist(),gate_top1_fraction=np.bincount(gates.argmax(1),minlength=5).astype(float).__truediv__(len(gates)).tolist(),
      gate_global_entropy=float(ent(gates.mean(0))),gate_sample_entropy=float(ent(gates).mean()))
    out.append(record);print(json.dumps(record),flush=True)
    del model;torch.cuda.empty_cache()
(F/'SOURCE_HEAD_DIAGNOSTICS.json').write_text(json.dumps(dict(scope='Best checkpoints: all 9 English runs; 9 Chinese folds at seed2021. Source validation only; no optimization, no target inference. Domain macro accuracy weights source domains equally.',runs=out),indent=2),encoding='utf-8')
