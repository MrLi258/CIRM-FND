"""Offline, detached, bounded parallel baseline campaign. Restart launcher to resume."""
import sys, os, json, time, threading, traceback, subprocess, concurrent.futures, statistics, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psutil, yaml
from common.io import ROOT, read_json, sha
from common.training import code_hash
from common.registry import DIRECTORIES
from common.runtime_locks import shared_lock
from scripts import run_cirm_campaign as core
from scripts.run_suite import queue
from scripts.report_cirm_campaign import aggregate, write_csv

FOLDER=ROOT/'reports/baselines_full_20261110'
OLD=ROOT/'reports/cirm_full_20261109'
IO_LOCK=threading.RLock()
ARCHIVE_LOCK=threading.Lock()
_original_emit=core.emit
_original_archive=core.archive_run

def emit(folder,message):
    with IO_LOCK: _original_emit(folder,message)

def make_configs():
    configs=[c for s in ('full_weibo21_dg','full_en3_dg') for c in queue(s)
             if c['model_id']!='cirm_fnd' and not(c['model_id']=='plain_moe' and c['dataset']=='weibo21')]
    order=['erm','textcnn','bigru','eann_text','vrex','groupdro','dear','mermaid','plain_moe']
    configs.sort(key=lambda c:(c['dataset']!='weibo21',c['target_domain'],c['seed'],order.index(c['model_id'])))
    assert len(configs)==297
    return configs

def prepare():
    FOLDER.mkdir(parents=True,exist_ok=True)
    if (FOLDER/'campaign.json').exists(): return read_json(FOLDER/'campaign.json')
    old=read_json(OLD/'campaign.json')
    jobs=[]
    for i,cfg in enumerate(make_configs()):
        jid=f"{i:03d}_{cfg['dataset']}_{cfg['model_id']}_{cfg['target_domain']}_{cfg['seed']}"
        cfg.update(campaign_id=FOLDER.name,campaign_job_id=jid,device='auto')
        p=FOLDER/'configs'/(jid+'.yaml'); p.parent.mkdir(exist_ok=True)
        p.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        jobs.append(dict(index=i,job_id=jid,cfg=cfg,config=str(p),config_sha256=sha(p)))
    reused=[]
    for j in old['jobs']:
        if j['cfg']['model_id']=='plain_moe' or (j['cfg']['model_id']=='cirm_fnd' and j['track']=='main'):
            result_path=OLD/'results'/(j['job_id']+'.json'); result=read_json(result_path)
            assert result['status']=='completed'
            rd=Path(result['run_dir'])
            reused.append(dict(cfg=j['cfg'],run_dir=str(rd),result_path=str(result_path),result_sha256=sha(result_path),metrics_sha256=sha(rd/'metrics_target_test.json')))
    assert len(reused)==63
    scripts=['scripts/run_baseline_campaign.py','scripts/run_cirm_campaign.py','scripts/report_cirm_campaign.py','scripts/run_suite.py','scripts/evaluate_run.py']
    manifest=dict(campaign_id=FOLDER.name,created_utc=core.now(),runs=len(jobs),jobs=jobs,reused=reused,
        code_hash=code_hash(),previous_cirm_code_hash=old['code_hash'],sealed_files=old['sealed_files'],
        orchestration_hashes={s:sha(ROOT/s) for s in scripts},max_workers=2,
        selection='source-domain mean Macro-F1; BCE then earlier epoch tie break',search_budget=0,
        scope='9 text-only DG baselines; frozen encoders; same folds, 3 seeds; no MDFEND/M3FEND',
        resource_policy=dict(project_limit_gib=78,free_disk_floor_gib=25,next_run_reserve_gib=2,active_pt_limit_gib=25,cache_limit_gib=12,host_available_floor_gib=6),
        execution_note='Only common shared-write locks added. Model, loss, optimizer, sampler and numerical settings unchanged. Historical CIRM outputs immutable.',
        resume_policy='Completed jobs skipped; standard trainers resume saved checkpoints, DEAR/MERMAID resume completed phase boundaries. Unsaved work repeats.',
        offline=True,execution_authorized=True)
    core.atomic_json(FOLDER/'campaign.json',manifest)
    (FOLDER/'campaign.sha256').write_text(sha(FOLDER/'campaign.json'))
    return manifest

def verify(manifest,all_data=False):
    core.verify(FOLDER,manifest,all_data=all_data)
    for p,h in manifest['orchestration_hashes'].items(): assert sha(ROOT/p)==h,p
    for r in manifest['reused']:
        assert sha(r['result_path'])==r['result_sha256']
        assert sha(Path(r['run_dir'])/'metrics_target_test.json')==r['metrics_sha256']

def find_runs(job):
    c=job['cfg']; base=ROOT/DIRECTORIES[c['model_id']]/'outputs'/c['dataset']/c['protocol']/c['target_domain']/c['profile']/'formal'/str(c['seed'])
    found=[]
    for p in base.glob('*/run_manifest.json'):
        cfg=yaml.safe_load((p.parent/'resolved_config.yaml').read_text(encoding='utf-8'))
        if cfg.get('campaign_id')==FOLDER.name and cfg.get('campaign_job_id')==job['job_id']: found.append(p.parent)
    return sorted(found)

def run_command(folder,argv,log_path,job_id):
    log_path.parent.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter(); started=core.now()
    emit(folder,f"[{job_id}] COMMAND {subprocess.list2cmdline(argv)}")
    env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    proc=subprocess.Popen(argv,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1,env=env)
    active=folder/'active'/(job_id+'.json')
    core.atomic_json(active,dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time(),runner_pid=os.getpid(),argv=argv,started_utc=started))
    try:
        with log_path.open('a',encoding='utf-8',buffering=1) as log:
            for line in proc.stdout:
                log.write(line); emit(folder,f'[{job_id}] {line.rstrip()}')
        rc=proc.wait()
    finally:
        if proc.poll() is not None: active.unlink(missing_ok=True)
    record=dict(job_id=job_id,argv=argv,returncode=rc,log=str(log_path),started_utc=started,finished_utc=core.now(),wall_seconds=time.perf_counter()-start)
    with IO_LOCK:
        for p in (folder/'commands.jsonl',ROOT/'reports/EXECUTED_COMMANDS.jsonl'):
            with p.open('a',encoding='utf-8') as f: f.write(json.dumps(record,ensure_ascii=False)+'\n')
    if rc: raise RuntimeError(f'Exit {rc}: {log_path}')
    return record

def archive_run(rd,campaign_id):
    with ARCHIVE_LOCK: return _original_archive(rd,campaign_id)

import shutil
atomic_json=core.atomic_json
now=core.now

def execute_job(manifest, job):
    folder = FOLDER
    result_path = folder / "results" / (job["job_id"] + ".json")
    previous = read_json(result_path) if result_path.exists() else {}
    if previous.get("status") == "completed":
        return previous
    result = dict(job_id=job["job_id"], status="running", started_utc=previous.get("started_utc", now()), attempts=previous.get("attempts", 0) + 1)
    atomic_json(result_path, result)
    logdir = folder / "logs"
    attempt = result["attempts"]
    try:
        runs = find_runs(job)
        rd = runs[-1] if runs else None
        source_done = rd and (rd / "resource_usage.json").exists() and (rd / "reload_check.json").exists() and read_json(rd / "reload_check.json").get("passed")
        if rd and (rd / "resource_usage.json").exists() and not source_done:
            # A failure during independent reload must not train beyond a completed
            # early-stop decision. Retry the verification alone.
            run_command(folder, [sys.executable, "-u", str(ROOT / "scripts/evaluate_run.py"),
                        "--run-dir", str(rd), "--split", "source_val", "--reload-check"],
                        logdir / f"{job['job_id']}.reload.attempt{attempt}.log", job["job_id"])
            source_done = True
        if not source_done:
            directory = DIRECTORIES[job["cfg"]["model_id"]]
            cmd = [sys.executable, "-u", str(ROOT / directory / "train.py"), "--config", job["config"], "--device", "auto"]
            if rd and ((job["cfg"]["model_id"] in ("dear", "mermaid") and all((rd / n).exists() for n in ("last.pt", "train_log.jsonl", "stage_calibration.json"))) or all((rd / n).exists() for n in ("last.pt", "best.pt", "metrics.json", "predictions_source_val.jsonl"))):
                # The training API restores RNG/optimizer and selects only with source validation.
                cmd += ["--resume", str(rd / "last.pt")]
            run_command(folder, cmd, logdir / f"{job['job_id']}.train.attempt{attempt}.log", job["job_id"])
            rd = find_runs(job)[-1]
        result["run_dir"] = str(rd)
        atomic_json(result_path, result)
        assert read_json(rd / "reload_check.json")["passed"]
        assert (rd / "best.pt").exists() or (rd / "archive.json").exists()
        source_cache_check = rd / "cache_online_check_source_val.json"
        if not source_cache_check.exists() and not (rd / "metrics_target_test.json").exists():
            shutil.copy2(rd / "cache_online_check.json", source_cache_check)
        verify(manifest)
        frozen = rd / "protocol_frozen.json"
        if not frozen.exists():
            atomic_json(frozen, dict(queue_hash=sha(folder / "campaign.json"), code_hash=manifest["code_hash"],
                        source_selection_completed=True, source_metrics_sha256=sha(rd / "metrics.json"),
                        job_id=job["job_id"], frozen_utc=now()))
        else:
            assert read_json(frozen)["queue_hash"] == sha(folder / "campaign.json")
        if not all((rd / name).exists() for name in ("metrics_target_test.json", "predictions_target_test.jsonl")):
            run_command(folder, [sys.executable, "-u", str(ROOT / "scripts/evaluate_run.py"), "--run-dir", str(rd), "--split", "target_test"],
                        logdir / f"{job['job_id']}.target.attempt{attempt}.log", job["job_id"])
        assert (rd / "predictions_target_test.jsonl").exists()
        target_ids = ROOT / "data/splits" / job["cfg"]["dataset"] / job["cfg"]["protocol"] / job["cfg"]["target_domain"] / "target_test.ids"
        assert read_json(rd / "metrics_target_test.json")["n"] == len(target_ids.read_text().splitlines())
        shutil.copy2(rd / "cache_online_check.json", rd / "cache_online_check_target_test.json")
        # Collect diagnostics before the training log is losslessly archived.
        from scripts.report_cirm_campaign import summarize_training
        summarize_training(rd)
        archived = archive_run(rd, manifest["campaign_id"])
        result.update(status="completed", completed_utc=now(), archive=archived["archive"],
                      archive_sha256=archived["archive_sha256"], source_reload_passed=True)
    except Exception:
        result.update(status="failed", failed_utc=now(), error=traceback.format_exc())
        emit(folder, result["error"])
    atomic_json(result_path, result)
    return result


def report(manifest,state,active=None,error=None):
    statuses=[]; records=[]
    sources=[]
    for j in manifest['jobs']:
        p=FOLDER/'results'/(j['job_id']+'.json'); r=read_json(p) if p.exists() else dict(status='pending')
        statuses.append(dict(model=j['cfg']['model_id'],dataset=j['cfg']['dataset'],target=j['cfg']['target_domain'],seed=j['cfg']['seed'],**dict({'job_id':j['job_id']},**r)))
        if r['status']=='completed': sources.append((j['cfg'],Path(r['run_dir']),False))
    for r in manifest['reused']: sources.append((r['cfg'],Path(r['run_dir']),True))
    for c,rd,reused in sources:
        m=read_json(rd/'metrics_target_test.json')
        r=dict(dataset=c['dataset'],variant=c['model_id'],target=c['target_domain'],seed=c['seed'],run_dir=str(rd),reused=reused)
        r.update({k:m.get(k) for k in ('macro_f1','accuracy','bce','auroc')})
        for i,label in enumerate(('real','fake')):
            for metric in ('precision','recall','f1'): r[label+'_'+metric]=m[metric][i]
        records.append(r)
    groups=aggregate(records)
    completed=sum(r['status']=='completed' for r in statuses); failed=sum(r['status']=='failed' for r in statuses)
    progress=dict(state=state,updated_utc=core.now(),completed=completed,total=297,failed=failed,reused_baseline_runs=27,active=active or [],error=error)
    core.atomic_json(FOLDER/'progress.json',progress); core.atomic_json(FOLDER/'aggregate.json',groups)
    write_csv(FOLDER/'RUN_STATUS.csv',statuses,['job_id','model','dataset','target','seed','status','run_dir','error'])
    write_csv(FOLDER/'ALL_RUNS.csv',records,['dataset','variant','target','seed','macro_f1','accuracy','bce','auroc','run_dir','reused'])
    lines=['# 基线正式实验', '',f"状态：{state}；新增完成 {completed}/297，失败 {failed}；复用中文 PlainMoE 27 项，CIRM 36 项用于比较。",'',
      '9 个纯正文 DG 基线，冻结编码器；Weibo21 九折、En-3 三折，seed 2021/2022/2023。仅源验证选模，阈值 0.5，未按目标成绩调参。',
      '最多 20 epoch、早停 patience=5；DEAR/MERMAID 保留独立多阶段训练协议。共享写入加锁，数值计算不变。',
      '只有完成全部折与种子的行才可用作正式总体比较。± 为三个 seed 域平均值的样本标准差。','',
      '| 数据 | 模型 | 完成/应有 | Macro-F1 ± SD (%) | 完整 |','|---|---|---:|---:|---|']
    for g in groups:
        sd='—' if g['std_seed_means'] is None else f"{100*g['std_seed_means']:.2f}"
        lines.append(f"| {g['dataset']} | {g['variant']} | {g['completed_runs']}/{g['expected_runs']} | {100*g['mean_macro_f1']:.2f} ± {sd} | {g['complete']} |")
    lines+=['','续跑：项目根目录 START_BASELINES_FULL.cmd。进度：progress.json；逐项证据：RUN_STATUS.csv、ALL_RUNS.csv、logs/、commands.jsonl。',
      '关闭 Codex/断网不影响独立终端；关闭训练窗口、关机、睡眠会中断或暂停运算。重开启动器可恢复已保存进度。',
      'STOP：创建本目录 PAUSE_AFTER_CURRENT 文件，当前两个作业完成后暂停；续跑前移除此标记。',
      '资源策略：最多双任务；项目软上限 78 GiB，磁盘至少 25 GiB 空闲，启动预留 2 GiB；保留历史产物，新产物校验后无损归档。',
      '本轮源码身份变化仅来自缓存/校准互斥锁；历史 CIRM 保持原身份。没有声称端到端微调或原论文成绩复现。']
    if error: lines+=['',str(error)]
    (FOLDER/'EXPERIMENT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return progress


def resource_guard(snapshot):
    assert snapshot['project_gib']<76, '78 GiB project limit including 2 GiB next-job reserve'
    assert snapshot['free_disk_gib']>27, '25 GiB disk floor including 2 GiB next-job reserve'
    assert snapshot['active_checkpoint_gib']<23, '25 GiB active checkpoint limit'
    assert snapshot['token_cache_gib']<12, '12 GiB token cache limit'
    assert snapshot['ram_available_gib']>=8, '6 GiB memory floor plus next process reserve'


def execute(manifest,workers):
    # OS-held campaign lock is released automatically on exit/crash.
    import ctypes
    kernel=ctypes.windll.kernel32
    kernel.CreateMutexW.restype=ctypes.c_void_p
    mutex=kernel.CreateMutexW(None,False,'Local\\CIRM_Baseline_Campaign_20261110')
    if not mutex or kernel.GetLastError()==183: raise RuntimeError('Baseline runner already active')
    kernel.SetThreadExecutionState(0x80000001)
    core.atomic_json(FOLDER/'runner.lock.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),workers=workers))
    try:
        verify(manifest,True)
        for p in (FOLDER/'active').glob('*.json'):
            r=read_json(p)
            if psutil.pid_exists(r['pid']) and abs(psutil.Process(r['pid']).create_time()-r['created'])<.1:
                raise RuntimeError(f'Previous child still running: {r}; wait before restarting')
        pending=[]
        for j in manifest['jobs']:
            p=FOLDER/'results'/(j['job_id']+'.json')
            if not p.exists() or read_json(p)['status']!='completed': pending.append(j)
        emit(FOLDER,f'OFFLINE BASELINE CAMPAIGN: {len(pending)} remaining, {workers} workers; local checkpoints and logs')
        active={}; blocked=None; paused=False
        p=report(manifest,'running')
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            while pending or active:
                while pending and len(active)<workers and not blocked and not paused:
                    if (FOLDER/'PAUSE_AFTER_CURRENT').exists(): paused=True; break
                    verify(manifest)
                    snap=core.disk_snapshot(); core.atomic_json(FOLDER/'resources_latest.json',snap)
                    try: resource_guard(snap)
                    except AssertionError as e:
                        if active: break
                        blocked=str(e); break
                    j=pending.pop(0); emit(FOLDER,f"START [{j['index']+1}/297] {j['job_id']} | available RAM {snap['ram_available_gib']:.1f} GiB; disk {snap['free_disk_gib']:.1f} GiB")
                    active[pool.submit(execute_job,manifest,j)]=j
                done,_=concurrent.futures.wait(active,timeout=15,return_when=concurrent.futures.FIRST_COMPLETED) if active else ([],[])
                for f in done:
                    j=active.pop(f)
                    try: r=f.result(); emit(FOLDER,f"{r['status'].upper()} {j['job_id']}")
                    except Exception: blocked=traceback.format_exc(); emit(FOLDER,blocked)
                p=report(manifest,'running', [j['job_id'] for j in active.values()],blocked)
                emit(FOLDER,f"PROGRESS {p['completed']}/297 completed; {p['failed']} failed; active={len(active)}; RAM available={psutil.virtual_memory().available/2**30:.1f} GiB")
                if (blocked or paused) and not active: break
        state='blocked' if blocked else 'paused' if paused else 'completed_with_failures' if p['failed'] else 'completed'
        report(manifest,state,error=blocked); emit(FOLDER,state.upper())
    except BaseException:
        report(manifest,'interrupted',error=traceback.format_exc()); raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        kernel.CloseHandle.argtypes=[ctypes.c_void_p]; kernel.CloseHandle(mutex)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--execute',action='store_true'); p.add_argument('--workers',type=int,choices=[1,2],default=2); p.add_argument('--report-only',action='store_true'); a=p.parse_args()
    m=prepare(); verify(m,True)
    if a.execute: execute(m,a.workers)
    else:
        state=read_json(FOLDER/'progress.json')['state'] if (FOLDER/'progress.json').exists() else 'prepared'
        print(report(m,state))
