import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
from common.registry import DIRECTORIES
import yaml
def save(p,obj):
    p=ROOT/p; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(yaml.safe_dump(obj,sort_keys=False,allow_unicode=True),encoding='utf-8')
base={'dataset':'weibo21','protocol':'weibo21_lodo_v1','target_domain':'politics','profile':'matched_frozen_v1','run_stage':'smoke','hardware_profile':'local_rtx5060ti_16gb','seed':2021,'split_seed':2021,'device':'auto','max_length':128,'num_domains':8,'h':768,'batch_size':16,'compute_dtype':'float32','cache_storage_dtype':'float16','cache_mode':'frozen_token','num_workers':0,'gradient_accumulation_steps':1,'steps':20,'max_train_samples':256,'max_val_samples':64,'lr':.0003,'weight_decay':.01,'grad_clip':1.,'alpha_max':.2,'loss':{'domain_specific':.1,'domain_adv':.1,'route':1.,'prediction':1.,'specialization':.01},'warmup_steps':0,'ramp_steps':0,'paper_result_reproduced':False}
for mid,directory in DIRECTORIES.items():
    cfg=dict(base,model_id=mid,implementation_variant={'cirm_fnd':'proposed_v1','plain_moe':'domain_blind_adaptation','dear':'DEAR-paper-reimplementation','mermaid':'MERMAID-encoder-controlled'}.get(mid,'source_only_text_adaptation'))
    if mid in ['mdfend','m3fend']: cfg.update(protocol='upstream_seen_domain',target_domain='seen',profile='upstream_compat_v1',implementation_variant='author_core_compat_v1',num_domains=9 if mid=='mdfend' else 3,max_length=170,max_train_samples=256 if mid=='mdfend' else 192,max_val_samples=64 if mid=='mdfend' else 48,dataset='weibo21' if mid=='mdfend' else 'en3')
    if mid in ['dear','mermaid']: cfg.update(stage_steps=3)
    save(Path(directory)/'configs/smoke.yaml',cfg)
    pilot=dict(cfg,run_stage='pilot',steps=100,batch_size=32,max_train_samples=None,max_val_samples=None,warmup_steps=10,ramp_steps=20); save(Path(directory)/'configs/pilot.yaml',pilot)
    formal=dict(cfg,run_stage='formal',steps=None,epochs=20,patience=5,batch_size=32,max_train_samples=None,max_val_samples=None,warmup_epochs=1,ramp_epochs=2); save(Path(directory)/'configs/formal.yaml',formal)
    for script,target in [('train','common.training'),('evaluate','common.evaluation')]:
        (ROOT/directory/(script+'.py')).write_text("import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parents[1]))\nfrom "+target+" import main\nif __name__=='__main__': main()\n",encoding='utf-8')
    (ROOT/directory/'loss.py').write_text('from common.objectives import objective\n',encoding='utf-8')
    (ROOT/directory/'docs').mkdir(exist_ok=True); (ROOT/directory/'outputs').mkdir(exist_ok=True)
    (ROOT/directory/'README.md').write_text(f'# {directory}\n\nImplementation: {cfg["implementation_variant"]}. Not a paper-result reproduction.\n\nTrain: `.venv/Scripts/python.exe {directory}/train.py --config {directory}/configs/smoke.yaml --device auto`\n\nEvaluation: `.venv/Scripts/python.exe scripts/evaluate_run.py --run-dir RUN_DIR --split source_val`\n\nSee reports/REPRODUCIBILITY_MATRIX.csv for actual verification status.\n',encoding='utf-8')
    (ROOT/directory/'PROVENANCE.md').write_text(f'# {directory} provenance\n\nVariant: {cfg["implementation_variant"]}; profile: {cfg["profile"]}; protocol: {cfg["protocol"]}.\nSource-only supervision; no target feedback. Paper results not claimed. See reports/SOURCE_AUDIT.md and local docs for architecture adaptations.\n',encoding='utf-8')
ab={'disentangled_moe':{'route':0.,'prediction':0.,'specialization':0.},'prediction_consistency':{'route':0.,'specialization':0.},'routing_consistency':{'specialization':0.},'full':{},'no_domain_adversary':{'domain_adv':0.},'no_domain_supervision':{'domain_adv':0.,'domain_specific':0.},'route_only_consistency':{'prediction':0.},'no_specialization':{'specialization':0.},'unmasked_expert_input':{},'unmasked_router_input':{},'alpha_zero_diagnostic':{}}
for name,over in ab.items():
    cfg=dict(base,model_id='cirm_fnd',implementation_variant='proposed_v1',ablation=name,loss=dict(base['loss'],**over))
    if name.startswith('unmasked'): cfg[name]=True
    if name=='alpha_zero_diagnostic': cfg['alpha_max']=0.
    save(Path('CIRM-FND/configs/ablations')/(name+'.yaml'),cfg)
save(Path('configs/hardware/local_rtx5060ti_16gb.yaml'),{'hardware_profile':'local_rtx5060ti_16gb','expected_gpu_name':'NVIDIA GeForce RTX 5060 Ti','max_concurrent_trainers':1,'gpu_peak_reserved_soft_limit_gib':12,'gpu_free_headroom_gib':2,'cpu_num_threads':6,'num_workers_smoke':0,'host_process_memory_soft_limit_gib':12,'host_available_headroom_gib':6,'project_disk_soft_limit_gib':60,'disk_free_floor_gib':25,'feature_cache_soft_limit_gib':12,'active_checkpoints_soft_limit_gib':25,'encoder_extract_batch_start':16,'frozen_smoke_logical_batch_target':16,'frozen_formal_logical_batch_target':32,'finetune_logical_batch_target':8,'gradient_accumulation_steps':1,'frozen_compute_dtype':'float32','encoder_cache_storage_dtype':'float16','finetune_amp_preference':'bf16_after_probe'})
save(Path('configs/suites.yaml'),{'smoke_core_weibo21':list(DIRECTORIES)[:8],'smoke_reference':['mdfend','m3fend'],'smoke_recent_weibo21':['dear','mermaid'],'smoke_cirm_ablations':list(ab)[:4],'pilot_weibo21':['erm','plain_moe','cirm_fnd'],'full_weibo21_dg':list(DIRECTORIES)[:8]+['dear','mermaid'],'full_en3_dg':list(DIRECTORIES)[:8]+['dear','mermaid'],'full_cirm_ablations':list(ab)})
save(Path('configs/search_space.yaml'),{'budget_per_method':8,'selection':'source_val_domain_macro_f1','head_lr':[.0001,.0003,.001],'search_enabled':False})
