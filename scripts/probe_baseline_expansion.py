"""Equal-work source-only concurrency comparison; does not edit sealed training code."""
import os,sys,time,json,subprocess,concurrent.futures,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/baselines_full_20261110/parallel_expansion'

def main():
    OUT.mkdir(exist_ok=True)
    progress=ROOT/'reports/baselines_full_20261110/progress.json'
    while json.loads(progress.read_text(encoding='utf-8'))['state']!='paused':
        print('Waiting for current formal jobs to finish safely...',flush=True); time.sleep(10)
    import psutil
    env=dict(os.environ,PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    def one(mid,label):
        p=subprocess.run([sys.executable,str(ROOT/'scripts/probe_baseline_parallel.py'),'--worker',mid],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8')
        (OUT/(label+'.log')).write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
        assert p.returncode==0,p.stderr
        return json.loads(p.stdout.strip().splitlines()[-1])
    # Warm every tested model/data view before any measured round.
    for mid in ('erm','textcnn','bigru'): one(mid,'warm_'+mid)
    results=[]
    for i,n in enumerate((2,3,4,4,3,2)):
        start=time.perf_counter(); samples=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            futures=[pool.submit(one,mid,f'round{i}_job{j}_{mid}') for j,mid in enumerate(('erm','textcnn','bigru')*2)]
            while not all(f.done() for f in futures):
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
                samples.append(dict(cpu=psutil.cpu_percent(interval=1),ram_available_gib=psutil.virtual_memory().available/2**30,gpu=gpu))
            runs=[f.result() for f in futures]
        result=dict(round=i,workers=n,wall_seconds=time.perf_counter()-start,runs=runs,samples=samples)
        results.append(result)
        (OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print('ROUND',i,'workers',n,'seconds',round(result['wall_seconds'],2),flush=True)
    means={n:statistics.mean(r['wall_seconds'] for r in results if r['workers']==n) for n in (2,3,4)}
    safe={n:all(s['ram_available_gib']>=6 and float(s['gpu'].split(',')[0])<14000 for r in results if r['workers']==n for s in r['samples']) for n in (2,3,4)}
    best=min((n for n in means if safe[n]),key=means.get)
    # Prefer the smaller pool if within 5% of the best measured mean.
    best=min(n for n in means if safe[n] and means[n]<=means[best]*1.05)
    if means[best]>means[2]*.95: best=2
    summary=dict(mean_seconds=means,safe=safe,recommended_workers=best,speedup_vs_2=means[2]/means[best],work='same six source-only tasks per round, 120 steps each, 2 reverse-order rounds, all retain 6 CPU threads')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
