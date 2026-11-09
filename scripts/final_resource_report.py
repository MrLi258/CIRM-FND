import sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
def main():
    calibration=read_json(ROOT/'reports/RESOURCE_CALIBRATION.json') if (ROOT/'reports/RESOURCE_CALIBRATION.json').exists() else {};allstages=[];runtime=[]
    for p in ROOT.glob('*/outputs/**/resource_usage.json'):
        r=read_json(p);r['run_dir']=str(p.parent.relative_to(ROOT));runtime.append(r)
    for p in ROOT.glob('*/outputs/**/stage_calibration.json'):allstages.append({'run_dir':str(p.parent.relative_to(ROOT)),'stages':read_json(p)})
    probes=read_json(ROOT/'reports/ENCODER_RESOURCE_PROBE.json') if (ROOT/'reports/ENCODER_RESOURCE_PROBE.json').exists() else {};components=read_json(ROOT/'reports/FORMAL_COMPONENT_PROBES.json') if (ROOT/'reports/FORMAL_COMPONENT_PROBES.json').exists() else {};extractions=[dict(cache_descriptor=str(p.parent.relative_to(ROOT)),**read_json(p)) for p in (ROOT/'cache').glob('*/extraction.json')]
    timing=probes.get('probes',[{}])[0].get('seconds_per_batch',0)
    for c in components.get('runs',[]):
        c['estimated_cold_source_extraction_seconds']=__import__('math').ceil((c['source_train_n']+c['source_val_n'])/16)*timing
        if c['model_id'] in ['dear','mermaid']:
            phase=next(r for r in read_json(ROOT/'reports/PHASE_RESUME_CHECK.json')['models'] if r['model'].lower()==c['model_id']);rd=ROOT/phase['uninterrupted'];run=read_json(rd/'resource_usage.json');st=read_json(rd/'stage_calibration.json');calibration_time=sum(s['seconds_per_step']*s['steps'] for s in st)
            c['measured_smoke_multistage_total_seconds']=run['elapsed_seconds'];c['measured_smoke_calibration_seconds']=calibration_time;c['estimated_nonoptimizer_stage_overhead_seconds']=max(0,run['elapsed_seconds']-2*calibration_time);c['overhead_note']='Residual of measured complete smoke minus calibrated update time; includes validation, TIES merge, asset and stage checkpoint writes; approximate, not a separate exact timer.'
    write_json(ROOT/'reports/RUNTIME_ESTIMATE.json',{'single_stage_calibration':calibration,'multi_stage_calibration':allstages,'actual_runs':runtime,'encoder_probes':probes,'actual_cache_extractions':extractions,'formal_component_probes':components,'warning':'Per-model estimates apply to measured source politics fold and stage configurations only. English DG and other outer folds are not end-to-end timed. No full-campaign wall-time promise.'})
    (ROOT/'reports/RESOURCE_CALIBRATION.md').write_text('# Resource calibration\n\n'+f'{len(calibration)} exact single-stage configuration probes; {len(allstages)} multi-stage runs. See JSON for loss terms, 3-step times, peak allocated/reserved VRAM, device free VRAM and RAM. Training consumes these resolved batch/dtype/cache entries.\n',encoding='utf-8')
    table='\n## 当前 politics 外层折的组件估计\n\n仅源数据，三步完整资源探测；不是正式训练结果。最多 20 epoch、未计 early stopping。编码共享一次，不能为每个模型重复相加。多阶段额外开销的实测残差另见 JSON；不能据此承诺全部 campaign 用时。\n\n| 模型 | 优化秒数估计 | 20 次源验证秒数 | 40 次 checkpoint 秒数 | 冷源编码秒数（共享） |\n|---|---:|---:|---:|---:|\n'
    for c in components.get('runs',[]):table+=f'| {c["model_id"]} | {c["estimated_max_epoch20_optimization_seconds"]:.2f} | {c["estimated_20_validation_seconds"]:.2f} | {c["estimated_40_checkpoint_seconds"]:.2f} | {c["estimated_cold_source_extraction_seconds"]:.2f} |\n'
    (ROOT/'reports/RUNTIME_ESTIMATE.md').write_text('# Measured runtime\n\n'+''.join(f'- {r["run_dir"]}: {r["elapsed_seconds"]:.2f} s, {r["optimizer_steps"]} new optimizer steps.\n' for r in runtime)+table+'\nFull campaigns are not started. Frozen weights shared once, token features addressed by exact text/encoder contract across folds. Refer to queue disk estimates before execution.\n',encoding='utf-8')
    sizes={}
    for folder in ['.venv','data','pretrained','cache','third_party']:
        sizes[folder]=sum(p.stat().st_size for p in (ROOT/folder).rglob('*') if p.is_file())/2**30
    sizes['checkpoints']=sum(p.stat().st_size for p in ROOT.glob('*/outputs/**/*.pt'))/2**30;total=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())/2**30;tokens=sum(p.stat().st_size for p in (ROOT/'cache/tokens').rglob('*.npz'))/2**30;write_json(ROOT/'reports/DISK_USAGE.json',{'gib':sizes,'total_project_gib':total,'token_cache_gib':tokens,'free_gib':shutil.disk_usage(ROOT).free/2**30,'soft_budget_gib':60,'free_floor_gib':25,'passed':total<60 and shutil.disk_usage(ROOT).free/2**30>=25 and tokens<12 and sizes['checkpoints']<25})
if __name__=='__main__':main()
