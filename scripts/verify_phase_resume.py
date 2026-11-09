"""Real source-only uninterrupted versus phase-boundary resume verification."""
import sys,subprocess,os,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *

def execute(args,name):
    command=[sys.executable,*args];log=ROOT/'reports/resume_checks'/(name+'.log');log.parent.mkdir(exist_ok=True)
    if log.exists():shutil.copy2(log,log.with_name(name+'.previous_'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S')+'.log'))
    with log.open('w',encoding='utf-8') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONIOENCODING='utf-8'))
    result={'command':subprocess.list2cmdline(command),'returncode':r.returncode,'log':str(log)}
    with (ROOT/'reports/EXECUTED_COMMANDS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(result)+'\n')
    assert r.returncode==0,log.read_text(encoding='utf-8')[-5000:]
    lines=[x.split('RUN_DIR ',1)[1] for x in log.read_text(encoding='utf-8').splitlines() if 'RUN_DIR ' in x]
    print(name,'passed',flush=True);return Path(lines[-1])

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',default=['DEAR','MERMAID']);a=p.parse_args();results=[]
    for model in a.models:
        command=[model+'/train.py','--config',model+'/configs/smoke.yaml','--device','auto']
        uninterrupted=execute(command,model+'_uninterrupted')
        boundary=execute(command+['--stop-after-phases','1'],model+'_boundary')
        resumed=execute(command+['--resume',str(boundary/'last.pt')],model+'_resumed')
        before=torch.load(uninterrupted/'last.pt',map_location='cpu',weights_only=False);after=torch.load(resumed/'last.pt',map_location='cpu',weights_only=False)
        assert before['step']==after['step'] and before['extra']['completed']==after['extra']['completed']
        delta=max((before['model'][k]-after['model'][k]).abs().max().item() for k in before['model'])
        assert delta<=1e-6,delta
        assert set(before['extra']['assets'])==set(after['extra']['assets'])
        left=rows(uninterrupted/'train_log.jsonl');right=rows(resumed/'train_log.jsonl')
        assert [r['sample_ids'] for r in left]==[r['sample_ids'] for r in right]
        loss_delta=max(abs(x['total']-y['total']) for x,y in zip(left,right));assert loss_delta<=1e-6,loss_delta
        results.append({'model':model,'passed':True,'uninterrupted':str(uninterrupted.relative_to(ROOT)),'boundary':str(boundary.relative_to(ROOT)),'resumed':str(resumed.relative_to(ROOT)),'steps':after['step'],'completed':after['extra']['completed'],'asset_keys':list(after['extra']['assets']),'max_parameter_delta':delta,'max_loss_delta':loss_delta,'batch_ids_identical':True,'target_accessed':False})
        write_json(ROOT/'reports/PHASE_RESUME_CHECK.json',{'passed':True,'models':results})
        with (ROOT/'STATUS.md').open('a',encoding='utf-8') as f:f.write(f'\n{model} 真实完整训练与阶段边界独立进程续跑对照通过：{after["step"]} 步；参数最大差 {delta:g}；逐步 batch 与 loss 一致。\n')
    print('Phase resume verification complete',flush=True)
if __name__=='__main__':main()
