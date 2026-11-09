"""Source-only resource probes; no formal model selection or target evaluation."""
import sys,time,tempfile,copy,random,math,torch,psutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.training import *
from common.multistage import DEARTrainer,MERMAIDTrainer,phase_label

def main():
    import argparse
    argparse.ArgumentParser().parse_args();device=device_for('auto');results=[]
    for row in read_json(ROOT/'reports/RUN_INDEX.json'):
        if row['model_id'] in ['mdfend','m3fend']:continue
        rd=ROOT/row['run_dir'];ck=torch.load(rd/'best.pt',map_location='cpu',weights_only=False);c=copy.deepcopy(ck['cfg']);c.update(run_stage='formal',batch_size=32,max_train_samples=None,max_val_samples=None)
        seed_all(c['seed']);train=get_features(c,select_records(c,'source_train'),device);val=get_features(c,select_records(c,'source_val'),device);model=build(c).to(device);model.load_state_dict(ck['model']);stages=[]
        if c['model_id'] not in ['dear','mermaid']:
            cal=calibrate(c,train,device);stages=[dict(stage='joint',**cal,maximum_epoch20_steps=20*math.ceil(len(train.records)/32))]
        else:
            trainer=(DEARTrainer if c['model_id']=='dear' else MERMAIDTrainer)(c,train,device);assets=ck['extra']['assets']
            for stage,pair in trainer.stages():
                if stage=='merge':continue
                probe=copy.deepcopy(model);trainer.setup(probe,stage,assets,pair) if pair else trainer.setup(probe,stage,assets);opt=optimizer(probe,c);sampler=make_sampler(c,train.records);donor=torch.Generator().manual_seed(2022);local=random.Random(2021);torch.cuda.reset_peak_memory_stats(device);torch.cuda.synchronize(device);tick=time.perf_counter()
                for _ in range(3):
                    ids=trainer.select(stage,pair,local) if isinstance(trainer,MERMAIDTrainer) else sampler.next();probe.train();opt.zero_grad();loss,stat=trainer.step(probe,stage,ids,donor,pair) if isinstance(trainer,MERMAIDTrainer) else trainer.step(probe,stage,ids,donor);loss.backward();torch.nn.utils.clip_grad_norm_(probe.parameters(),1.);opt.step();assert torch.isfinite(loss)
                torch.cuda.synchronize(device);pool_n=len(train.records)
                if isinstance(trainer,MERMAIDTrainer):pool_n=len(trainer.partition[trainer.domains[pair[1]]]['base' if stage=='base' else 'adapt']) if pair else sum(len(v['adapt']) for v in trainer.partition.values())
                item=dict(stage=phase_label(stage,pair),steps=3,batch_size=len(ids),seconds_per_step=(time.perf_counter()-tick)/3,peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30,free_vram_gib=torch.cuda.mem_get_info(device)[0]/2**30,ram_gib=psutil.Process().memory_info().rss/2**30,maximum_epoch20_steps=20*math.ceil(pool_n/len(ids)),initialization='accepted smoke checkpoint; disposable timing probe')
                assert item['peak_reserved_gib']<12 and item['free_vram_gib']>=2;stages.append(item);del probe,opt;torch.cuda.empty_cache()
        model.eval();torch.cuda.synchronize(device);tick=time.perf_counter();metrics_,_=evaluate(model,val,device,c);torch.cuda.synchronize(device);validation_seconds=time.perf_counter()-tick
        with tempfile.TemporaryDirectory(prefix='checkpoint_probe_',dir=ROOT/'reports') as temp:
            path=Path(temp)/'probe.pt';tick=time.perf_counter();torch.save(ck,path);save_seconds=time.perf_counter()-tick;tick=time.perf_counter();loaded=torch.load(path,map_location='cpu',weights_only=False);load_seconds=time.perf_counter()-tick;assert loaded['identity']==ck['identity'];size=path.stat().st_size
        epochs_val=20;save_events=40;optimization_seconds=sum(s['maximum_epoch20_steps']*s['seconds_per_step'] for s in stages)
        result=dict(model_id=c['model_id'],dataset=c['dataset'],outer_target=c['target_domain'],source_train_n=len(train.records),source_val_n=len(val.records),stages=stages,source_validation_seconds=validation_seconds,checkpoint_save_seconds=save_seconds,checkpoint_load_seconds=load_seconds,checkpoint_bytes=size,estimated_max_epoch20_optimization_seconds=optimization_seconds,estimated_20_validation_seconds=epochs_val*validation_seconds,estimated_40_checkpoint_seconds=save_events*save_seconds,estimated_training_validation_checkpoint_seconds=optimization_seconds+epochs_val*validation_seconds+save_events*save_seconds,notes='Estimate for this source fold only, no early stopping; excludes cold download/extraction, multistage assets/merge and startup; each formal run re-calibrates exact config. Three-step timing probes are not formal training. No target scores read.')
        results.append(result);write_json(ROOT/'reports/FORMAL_COMPONENT_PROBES.json',{'passed':True,'target_accessed':False,'compute_dtype':'float32','cache_mode':'frozen_token_fp16_storage','runs':results});print(c['model_id'],len(stages),'stages',round(result['estimated_training_validation_checkpoint_seconds'],2),'s projected components',flush=True);del model,ck,loaded,train,val;torch.cuda.empty_cache()
if __name__=='__main__':main()
