import argparse,json,sys,time,subprocess,concurrent.futures
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.training import *

def worker(mid):
    cfg=config(Path(DIRECTORIES[mid])/'configs/formal.yaml')
    cfg.update(max_train_samples=512,max_val_samples=256,device='auto')
    device=device_for('auto'); seed_all(2021)
    data=get_features(cfg,select_records(cfg,'source_train'),device)
    model=build(cfg).to(device); opt=optimizer(model,cfg)
    sampler=make_sampler(cfg,data.records)
    donor=torch.Generator().manual_seed(2022); alpha=torch.Generator().manual_seed(2023)
    for _ in range(5): train_step(model,opt,data,sampler.next(),device,cfg,donor,alpha)
    sync(device); start=time.perf_counter()
    for _ in range(120): train_step(model,opt,data,sampler.next(),device,cfg,donor,alpha)
    sync(device)
    print(json.dumps(dict(model=mid,seconds=time.perf_counter()-start,steps=120,ram_gib=psutil.Process().memory_info().rss/2**30,reserved_gib=torch.cuda.max_memory_reserved()/2**30)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--worker'); a=p.parse_args()
    if a.worker: worker(a.worker)
    else:
        out=ROOT/'reports/baselines_full_20261110'; out.mkdir(exist_ok=True)
        results={}
        for count in (1,2):
            start=time.perf_counter(); samples=[]
            def one(mid):
                q=subprocess.run([sys.executable,__file__,'--worker',mid],capture_output=True,text=True,encoding='utf-8')
                (out/f'probe_{count}_{mid}.log').write_text(q.stdout+'\n'+q.stderr,encoding='utf-8')
                assert q.returncode==0,q.stderr
                return json.loads(q.stdout.strip().splitlines()[-1])
            with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
                fs=[pool.submit(one,mid) for mid in ('erm','textcnn')]
                while not all(f.done() for f in fs):
                    samples.append(dict(cpu=psutil.cpu_percent(interval=1),ram_available=psutil.virtual_memory().available/2**30,gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()))
                runs=[f.result() for f in fs]
            results[str(count)]=dict(wall_seconds=time.perf_counter()-start,runs=runs,samples=samples)
            write_json(out/'CONCURRENCY_PROBE.json',results)
            print(count,results[str(count)]['wall_seconds'],runs,flush=True)
