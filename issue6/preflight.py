"""Issue 6 bounded, source-only performance measurement and recipe lock.

Run cpu, measure, prepare, then issue6.runner smoke, then lock. GPU workers each
have an absolute watchdog in the CUDA interpreter. A dead coordinator cannot
reset a reservation. No child schedules formal training.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

for key, value in {"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","WANDB_DISABLED":"true",
                   "HF_HUB_DISABLE_TELEMETRY":"1","TOKENIZERS_PARALLELISM":"false"}.items():
    os.environ[key] = value
if "_child" in sys.argv:
    # Arm in the actual Windows venv interpreter before expensive imports.
    stop = threading.Timer(max(0, float(sys.argv[-1]) - time.time()), os._exit, (75,))
    stop.daemon = True
    stop.start()

import numpy as np
from cirm_attempts.assets import bind_archive, digest, now, read_json, sha, write_json
from issue6.resources import Roots, Storage, ownership

ROOT = Roots.create()
OUT = ROOT.reports
ASSETS = OUT / "offline_assets.json"
CPU = OUT / "preflight_source.json"
LOG = OUT / "preflight_ledger.json"
FOLDS = ("weibo21", "en3")
TARGET = {"weibo21":"disasters","en3":"covid"}
BATCHES = (32,64,128,256)
VARIANTS = {"R0":"cirm_dual_noalign_v1","R1":"cirm_dual_cond_v1","R2":"cirm_dual_cmmd_c_v1","R3":"cirm_dual_cmmd_cez_v1"}
# R3 single worker, both original activation checkpoints, no prefetch or loader
# workers. Secondary candidates only alter execution token budgets.
PRIMARY = [(32,2048,4096),(64,2048,4096),(128,2048,4096),(256,2048,4096)]
GIB = 2**30


def config(dataset,cell,candidate):
    b,enc,down = candidate
    target = TARGET[dataset]
    if cell == "R1":
        cfg = read_json(ROOT.code / "CIRM-FND/variants" / VARIANTS[cell] / "configs" / f"{dataset}_{target}.json")
        cfg.update(cell=cell,attempt_id="issue-6",run_id=f"issue-6_{dataset}_{target}_{cell}_s2021_r01")
    else:
        cfg = read_json(ROOT.code / "CIRM-FND/variants" / VARIANTS[cell] / "configs" / f"{dataset}_{target}.json")
    cfg.update(batch_size=b,encoder_token_budget=enc,downstream_token_budget=down,
               loader_workers=0,prefetch=False,pin_memory=False,encoder_checkpoint=True,
               downstream_checkpoint=True,serial_workers=1)
    return cfg


def source_rows(dataset, part="source_train"):
    bind_archive(ROOT)
    from common.data import select_records
    return select_records(config(dataset,"R3",PRIMARY[0]),part)


def coverage(order,records,domain_count):
    labels=np.array([int(r["class_id"]) for r in records])
    dnames=sorted({r["domain"] for r in records})
    domains=np.array([dnames.index(r["domain"]) for r in records])
    if len(dnames)!=domain_count or len({r["sample_id"] for r in records})!=len(records):
        raise ValueError("Source ID uniqueness/domain identity failed")
    steps=len(order)
    hit=np.zeros((2,domain_count,domain_count),dtype=np.int32)
    valid=np.zeros(2,dtype=np.int32)
    for batch in order:
        unique=np.unique(batch)
        ns=np.bincount(labels[unique]*domain_count+domains[unique],minlength=2*domain_count).reshape(2,domain_count)
        for y in (0,1):
            groups=np.flatnonzero(ns[y]>=2)
            if len(groups)>=2:
                valid[y]+=1
                for a,b in itertools.combinations(groups,2):
                    hit[y,a,b]+=1
    pairs={str(y):{f"{dnames[a]}|{dnames[b]}":int(hit[y,a,b]) for a,b in
                  itertools.combinations(range(domain_count),2)} for y in (0,1)}
    return {"active_steps":steps,"active_fraction":(valid/steps).tolist(),"pair_step_counts":pairs,
            "passed":bool(min(valid/steps)>=.5 and all(min(v.values())>=1 for v in pairs.values()))}


def cpu():
    from transformers import AutoTokenizer
    from common.data import BalancedSampler
    off=read_json(ASSETS)
    if not off["passed"]:
        raise RuntimeError("Offline intake required")
    Storage(ROOT,{}).check(extra=512*2**20)
    historical=read_json(ROOT.code/"reports/issue-3/run_plan.json")["sampling"]
    folder=ROOT.run/"sampling"
    folder.mkdir(parents=True,exist_ok=True)
    output={}
    for dataset in FOLDS:
        records=source_rows(dataset)
        ids=[r["sample_id"] for r in records]
        enc=off["inputs"][dataset]["encoder"]
        tok=AutoTokenizer.from_pretrained(ROOT.asset/enc["path"],local_files_only=True)
        def lengths(rows):
            return np.asarray([len(seq) for i in range(0,len(rows),128) for seq in tok(
                [r["text"] for r in rows[i:i+128]],add_special_tokens=False,truncation=False,verbose=False)["input_ids"]],dtype=np.int32)
        body=lengths(records)
        val=lengths(source_rows(dataset,"source_val"))
        recipes={}
        for b in BATCHES:
            sampler=BalancedSampler(records,b,2021)
            s=math.ceil(len(records)/b)
            order=np.asarray([sampler.next() for _ in range(s*20)],dtype=np.int32)
            path=folder/f"{dataset}_B{b}.npy"
            np.save(path,order,allow_pickle=False)
            sampled=body[order].reshape(20,-1).sum(axis=1)
            meta=dict(path=str(path),sha256=sha(path),steps_per_epoch=s,max_steps=s*20,logical_batch=b,
                      source_train_order_sha256=digest(ids),sampler="archived common.data.BalancedSampler",
                      sampler_seed=2021,full_sample_id_order_sha256=digest([[ids[i] for i in row] for row in order]),
                      formal_body_tokens_per_epoch=sampled.tolist(),
                      coverage=coverage(order[s:],records,8 if dataset=="weibo21" else 2))
            if b==32 and any(meta[k]!=historical[dataset][k] for k in ("sha256","full_sample_id_order_sha256","source_train_order_sha256")):
                raise RuntimeError("Historical D sampler drift")
            recipes[str(b)]=meta
        # Balanced performance stream independent of official table, same prefix across B.
        gen=BalancedSampler(records,32,6102021)
        stream=[]
        nd=8 if dataset=="weibo21" else 2
        for _ in range(40):
            block=np.array(gen.next()).reshape(nd,-1)
            stream.extend(int(i) for i in block.T.ravel())
        ix=int(np.argmax(body))
        stream_path=folder/f"{dataset}_probe_stream.npy"
        np.save(stream_path,np.asarray(stream,dtype=np.int32),allow_pickle=False)
        output[dataset]=dict(sampling=recipes,stream_path=str(stream_path),stream_sha256=sha(stream_path),
            stream_id_sha256=digest([ids[i] for i in stream]),stress_index=ix,stress_id=ids[ix],
            stress_body_tokens=int(body[ix]),source_train_count=len(body),source_val_count=len(val),
            source_val_body_tokens=int(val.sum()),source_train_body_tokens=int(body.sum()),
            stream_design="interleaved domain-balanced common prefix seed 6102021; longest real source_train record injected into separate pressure step")
        print(dataset,"coverage",{b:v["coverage"]["passed"] for b,v in recipes.items()},flush=True)
    write_json(CPU,{"folds":output,"created_at":now(),"cuda_context_created":False})


def get_ledger():
    return read_json(LOG) if LOG.exists() else {"stages":[]}


def child(dataset,stage,candidate,outfile,deadline):
    import torch
    from issue6.runner import Model,optimizer,seed_all,update
    from cirm_attempts.issue6_methods import calibration_indices,kernel_scales,representations
    from finetune_fulltext.encoding import buckets
    off=read_json(ASSETS)
    cpuinfo=read_json(CPU)["folds"][dataset]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA unavailable")
    device=torch.device("cuda:0")
    b,enc,down=candidate
    cfg=config(dataset,"R3",candidate)
    seed_all(cuda=True)
    model=Model(ROOT,off,{"cfg":cfg}).to(device)
    rows=source_rows(dataset)
    ids=[r["sample_id"] for r in rows]
    labs=[int(r["class_id"]) for r in rows]
    doms=[r["domain"] for r in rows]
    mapping=read_json(ROOT.asset/off["inputs"][dataset]["split_path"]/"source_domain_mapping.json")
    if stage=="calibration":
        indices=calibration_indices(ids,labs,doms)
        model.eval()
        vectors={"c":[],"e_all":[],"z":[]}
        with torch.no_grad():
            for pos in range(0,len(indices),8):
                local=indices[pos:pos+8]
                seq=model.encoder.tokenize([rows[i]["text"] for i in local])
                reps=representations(model.output(model.encoder(seq)))
                for key,v in reps.items():
                    vectors[key].append(v.cpu())
            scales=kernel_scales({key:torch.cat(v) for key,v in vectors.items()})
        result=dict(status="passed",q={k:v["q"] for k,v in scales.items()},scales=scales,
            sample_ids=[ids[i] for i in indices],source_train_only=True,initialization=off["initialization"][dataset],
            implementation_sha256=sha(ROOT.code/"cirm_attempts/issue6_methods.py"))
        write_json(outfile,result)
        return
    stream=np.load(cpuinfo["stream_path"],allow_pickle=False).tolist()
    if sha(cpuinfo["stream_path"])!=cpuinfo["stream_sha256"]:
        raise ValueError("Performance stream changed")
    # Every B sees the same normal prefix. Stress is extra and separately timed.
    n_normal=3
    schedule=[("warmup",stream[768:768+b])]+[("normal",stream[i*b:(i+1)*b]) for i in range(n_normal)]
    pressure=stream[1024:1024+b].copy()
    pressure[0]=cpuinfo["stress_index"]
    schedule.append(("longest_source",pressure))
    calibration=read_json(OUT/"preflight"/f"{dataset}_calibration.json")
    q=calibration["q"]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    opt=optimizer(model,cfg)
    seed_all(cuda=True)
    metrics=[]
    started=time.perf_counter()
    lowest_free=torch.cuda.mem_get_info()[0]
    report={"status":"running","steps":metrics,"batch":b,"encoder_token_budget":enc,
            "downstream_token_budget":down,"logical_objective":"R3_scale_1","checkpoint":"encoder_and_downstream",
            "cpu_workers":0,"prefetch":False,"pinned_memory":False,"concurrent_jobs":1}
    # Stage input tokenization is timed exactly as real source I/O. Only selected
    # source IDs are tokenized; normal worker pre-tokenizes the full cache once.
    try:
        for kind,idx in schedule:
            torch.cuda.synchronize()
            tic=time.perf_counter()
            tokens=model.encoder.tokenize([rows[i]["text"] for i in idx])
            lengths=[len(x) for x in tokens]
            body=sum(lengths)
            source=SimpleNamespace(part="source_train",records=[rows[i] for i in idx],ids=tokens)
            def batch(local,device,encoder):
                return (encoder([tokens[i] for i in local]),
                        torch.tensor([labs[idx[i]] for i in local],device=device),
                        torch.tensor([mapping[doms[idx[i]]] for i in local],device=device))
            source.batch=batch
            wait=time.perf_counter()-tic
            window_lengths=[len(x[0]) for tok in tokens for x in model.encoder.windows(tok)]
            padded=sum(len(group)*max(window_lengths[i] for i in group) for group in buckets(window_lengths,enc))
            torch.cuda.synchronize()
            stats=update(model,source,list(range(b)),device,opt,1.,q)
            torch.cuda.synchronize()
            seconds=time.perf_counter()-tic
            lowest_free=min(lowest_free,torch.cuda.mem_get_info()[0])
            metrics.append(dict(kind=kind,seconds=seconds,sample_ids=[ids[i] for i in idx],
                                scheduled_sample_count=b,body_tokens=body,input_length_quantiles=np.quantile(lengths,[0,.5,.9,.99,1]).tolist(),
                                cpu_input_seconds=wait,encoder_window_tokens=sum(window_lengths),encoder_padded_tokens=padded,
                                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                                observed_free=lowest_free,**stats))
            write_json(outfile,report)
            if time.time()+seconds+3>=deadline and kind!="longest_source":
                raise TimeoutError("Next unit and shutdown reserve do not fit child deadline")
        normal=[v for v in metrics if v["kind"]=="normal"]
        normal_sec=sum(v["seconds"] for v in normal)
        report.update(status="passed" if lowest_free>=2*GIB else "pressure_margin_failed",
                      normal_samples_per_second=b*len(normal)/normal_sec,
                      normal_body_tokens_per_second=sum(v["body_tokens"] for v in normal)/normal_sec,
                      min_device_free_bytes=lowest_free,configured_pressure_margin_bytes=2*GIB,
                      step_wall_seconds=time.perf_counter()-started,normal_step_seconds=normal_sec/len(normal),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except torch.OutOfMemoryError as exc:
        report.update(status="oom",error=str(exc))
    except TimeoutError as exc:
        report.update(status="timeout",error=str(exc))
    except BaseException as exc:
        report.update(status="failed",error=repr(exc))
        raise
    finally:
        write_json(outfile,report)


def run_stage(dataset,stage,candidate):
    ledger=get_ledger()
    rows=ledger["stages"]
    b,enc,down=candidate
    ident="calibration" if stage=="calibration" else f"B{b}_e{enc}_d{down}"
    key=dataset+"_"+ident
    path=OUT/"preflight"/(key+".json")
    existing=next((r for r in rows if r["key"]==key),None)
    if existing:
        if existing["status"]=="reserved":
            raise RuntimeError("Interrupted preflight stage: account/reconcile existing reservation before resuming")
        return existing
    previous=[r for r in rows if r["dataset"]==dataset]
    if stage=="candidate" and sum(r["stage"]=="candidate" for r in previous)>=8:
        return None
    remain=1200-sum(r["seconds"] for r in previous)
    if remain<30:
        return None
    # Per-child OS deadline includes process startup, tokenization and GPU I/O.
    limit=min(remain-6,294 if stage=="calibration" else 185)
    start=time.time()
    row=dict(key=key,dataset=dataset,stage=stage,candidate=list(candidate),path=str(path),started_at=now(),
             start_unix=start,deadline=start+limit,seconds=limit+5,status="reserved")
    rows.append(row)
    write_json(LOG,ledger)
    log=path.with_suffix(".log")
    with log.open("w",encoding="utf8") as stream:
        try:
            out=subprocess.run([sys.executable,"-B","-m","issue6.preflight","_child",dataset,stage,
                                str(b),str(enc),str(down),str(path),str(start+limit)],
                               cwd=ROOT.code,stdout=stream,stderr=subprocess.STDOUT,timeout=limit+3)
            rc=out.returncode
        except subprocess.TimeoutExpired:
            rc=75
    info=read_json(path) if path.exists() else {}
    row.update(seconds=time.time()-start,ended_at=now(),return_code=rc,
               status=info.get("status","failed") if rc==0 else ("timeout" if rc==75 else "failed"))
    if row["status"]=="passed" and stage=="candidate":
        row.update({k:info[k] for k in ("normal_samples_per_second","normal_body_tokens_per_second",
                                        "normal_step_seconds","min_device_free_bytes")})
    write_json(LOG,ledger)
    print(key,row["status"],round(row["seconds"],2),row.get("normal_body_tokens_per_second"),flush=True)
    if row["status"]=="failed":
        raise RuntimeError(f"Non-resource preflight failure: inspect {log} / {path}")
    return row


def estimate(row, cpuinfo, off, *, validation_s=None, save_s=None):
    dataset=row["dataset"]
    b,enc,down=row["candidate"]
    meta=cpuinfo["sampling"][str(b)]
    reuse=(list(row["candidate"])==[32,2048,4096] and off["r1_reuse"][dataset]["eligible"] and
           meta["sha256"]==off["r1_reuse"][dataset]["sampling_sha256"])
    runs=3 if reuse else 4
    train_s=max(sum(meta["formal_body_tokens_per_epoch"])/row["normal_body_tokens_per_second"],
                20*meta["steps_per_epoch"]*row["normal_step_seconds"])
    # Probe batches include source tokenization+CUDA sync, R3/s=1. Apply a
    # margin for unmeasured host contention, length distribution and log I/O.
    train_s*=1.10
    if validation_s is None:
        validation_s=1.10*max(cpuinfo["source_val_body_tokens"]/row["normal_body_tokens_per_second"],
                              cpuinfo["source_val_count"]/row["normal_samples_per_second"])*.55
    save_s=15 if save_s is None else save_s
    # Account a startup/verification interval once per job plus shutdown/
    # reloading; 20 complete best+last atomic writes even when early stopping.
    total=runs*(train_s+20*(validation_s+save_s)+90)
    return dict(training_jobs=runs,r1_reused=reuse,train_seconds_per_run_20_epochs=train_s,
                validation_seconds_per_epoch=validation_s,save_seconds_per_epoch=save_s,
                max_20epoch_fold_seconds=total,typical_10epoch_fold_seconds=total*.5+45*runs,
                baseline_estimate_notes="10% train margin; R3(scale=1) measured ordinary batch rate; conservative maximum of sample & actual scheduled body-token exposure; separate measured longest-source gate; 20 full source validations + best/last saves; 90s/job startup and final reload. Historical typical estimate assumes 10 epochs.")


def measure():
    import hashlib
    from cirm_attempts.resources import external_jobs
    from issue6.intake import execution_sources,git_bytes
    jobs=external_jobs()
    if jobs:
        raise RuntimeError(f"waiting_for_resource; protected foreign training jobs {jobs}")
    identity_path=OUT/"preflight_identity.json"
    ref=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT.code).strip()
    source=execution_sources()
    if any(hashlib.sha256(git_bytes(ref,p)).hexdigest()!=s for p,s in source.items()):
        raise ValueError("Measurement source differs from execution commit")
    identity=dict(execution_code_ref=ref,source=source,offline_assets_sha256=sha(ASSETS),
                  cpu_preflight_sha256=sha(CPU))
    if identity_path.exists():
        if read_json(identity_path)["identity"]!=identity:
            raise RuntimeError("Existing measurement execution identity differs")
    else:
        write_json(identity_path,{"identity":identity,"recorded_at":now(),"protected_jobs":jobs})
    off=read_json(ASSETS)
    scans=read_json(CPU)["folds"]
    (OUT/"preflight").mkdir(parents=True,exist_ok=True)
    for dataset in FOLDS:
        cal=run_stage(dataset,"calibration",PRIMARY[0])
        if not cal or cal["status"]!="passed":
            raise RuntimeError(f"{dataset} one calibration failed; stop")
        for candidate in PRIMARY:
            if scans[dataset]["sampling"][str(candidate[0])]["coverage"]["passed"]:
                run_stage(dataset,"candidate",candidate)
        good=[r for r in get_ledger()["stages"] if r["dataset"]==dataset and r["stage"]=="candidate" and r["status"]=="passed"]
        if not good:
            # Try a smaller execution grouping under B32 if the pool failed pressure/OOM.
            row=run_stage(dataset,"candidate",(32,1024,2048))
            if row and row["status"]=="passed" and scans[dataset]["sampling"]["32"]["coverage"]["passed"]:
                good=[row]
        if not good:
            raise RuntimeError(f"No measured feasible candidate for {dataset}")
        # In addition measure a larger token microbatch for the best fold
        # estimate plus B32 (if distinct), and a matching half-budget fallback.
        best=min(good,key=lambda r:estimate(r,scans[dataset],off)["max_20epoch_fold_seconds"])
        bs=list(dict.fromkeys([best["candidate"][0],32]))
        for b in bs:
            if scans[dataset]["sampling"][str(b)]["coverage"]["passed"]:
                run_stage(dataset,"candidate",(b,4096,8192))
        while True:
            candidates=[r for r in get_ledger()["stages"] if r["dataset"]==dataset and r["stage"]=="candidate"]
            good=[r for r in candidates if r["status"]=="passed"]
            best=min(good,key=lambda r:estimate(r,scans[dataset],off)["max_20epoch_fold_seconds"])
            b,enc,down=best["candidate"]
            half=[b,enc//2,down//2]
            if any(r["candidate"]==half for r in candidates):
                break
            if run_stage(dataset,"candidate",half) is None:
                break


def build_plan():
    from issue6.intake import execution_sources
    off=read_json(ASSETS)
    cpuinfo=read_json(CPU)["folds"]
    log=get_ledger()
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT.code).strip()
    sources=execution_sources()
    dirty=subprocess.check_output(["git","status","--porcelain","--",*sources],text=True,cwd=ROOT.code)
    if dirty.strip():
        raise RuntimeError("Commit execution files before preparing smoke plan: "+dirty)
    plan=dict(attempt_id="issue-6",task_revision=1,contract_ref="4ece8b6068bd1d6127cfbae1edca2c8b34f8fba4",
              execution_code_ref=head,status="prepared",roots=ROOT.as_dict(),source=sources,inputs=off["inputs"],
              initialization=off["initialization"],jobs=[],sampling={},calibration={},q={},preflight_gpu_seconds=0.,
              budget=dict(gpu_hours=48,prelaunch_training_recovery_hours=44,reserved_postprocess_gpu_hours=4,
                    closeout_margin_minutes=15,probe_cpu_hours=8,probe_fits=480,new_asset_gib=20,
                    free_disk_floor_gib=25,atomic_save_reserve="at least max(1GiB,best+last)",
                    max_retries_per_run=1,smoke_steps_per_run=20,max_scientific_slots=8))
    measured=read_json(OUT/"preflight_identity.json")["identity"]
    if measured["offline_assets_sha256"]!=sha(ASSETS) or measured["cpu_preflight_sha256"]!=sha(CPU):
        raise ValueError("Offline/source sampler inputs differ from original measurement")
    plan["measurement_execution_code_ref"]=measured["execution_code_ref"]
    plan["previous_smoke_attempts"]={p.parent.name:read_json(p)["attempts"]
                                      for p in OUT.glob("issue-6_*/smoke.json")}
    perf={"candidate_selection":"min projected total fold worker time including matched R1 and all 20 epochs; no scores read",
          "plan_execution_code_ref":head,"measurement_execution_code_ref":measured["execution_code_ref"],"folds":{}}
    for dataset in FOLDS:
        cal=read_json(OUT/"preflight"/f"{dataset}_calibration.json")
        if cal["status"]!="passed":
            raise ValueError("Calibration missing")
        plan["q"][dataset]=cal["q"]
        plan["calibration"][dataset]=cal
        rows=[r for r in log["stages"] if r["dataset"]==dataset]
        candidate_rows=[r for r in rows if r["stage"]=="candidate"]
        charged=sum(r["seconds"] for r in rows)
        if charged>1200 or len(candidate_rows)>8:
            raise ValueError("Per-fold time or candidate cap exceeded")
        plan["preflight_gpu_seconds"]+=charged
        good=[r for r in candidate_rows if r["status"]=="passed" and cpuinfo[dataset]["sampling"][str(r["candidate"][0])]["coverage"]["passed"]]
        estimates={r["key"]:estimate(r,cpuinfo[dataset],off) for r in good}
        best=min(good,key=lambda r:(estimates[r["key"]]["max_20epoch_fold_seconds"],-r["min_device_free_bytes"]))
        b,enc,down=best["candidate"]
        lower=next((r for r in good if r["candidate"]==[b,enc//2,down//2]),None)
        meta=cpuinfo[dataset]["sampling"][str(b)]
        reuse=estimates[best["key"]]["r1_reused"]
        reason=("Verified original B32, untrained initialization, full schedule, train RNG, identical token grouping and selected best state"
                if reuse else "New fold recipe differs from historical B32 logical batch or execution grouping, or a necessary reuse identity is missing")
        plan["sampling"][dataset]=meta
        perf["folds"][dataset]=dict(selected=best,charged_seconds=charged,candidates=candidate_rows,
            projections=estimates,r1_decision="reuse" if reuse else "train_matched",r1_reason=reason,
            oom_fallback=lower,oom_policy=("one matched half-budget recovery" if lower else "no successful matching half-budget candidate in finite preflight; OOM stops the queue"),source_train_pressure=cpuinfo[dataset]["stress_body_tokens"],
            coverage=meta["coverage"])
        for cell in VARIANTS:
            cfg=config(dataset,cell,best["candidate"])
            rel=f"reports/issue-6/resolved/{cfg['run_id']}.json"
            write_json(ROOT.code/rel,cfg)
            action="reuse" if cell=="R1" and reuse else "train"
            job=dict(id=cfg["run_id"],cfg=cfg,config_path=rel,config_sha256=sha(ROOT.code/rel),action=action,disposition=action)
            if action=="reuse":
                job.update(reused_from=off["r1_reuse"][dataset]["run_id"],best=off["r1_reuse"][dataset])
            if lower:
                job["oom_budgets"]={"encoder_token_budget":enc//2,"downstream_token_budget":down//2}
            plan["jobs"].append(job)
    write_json(OUT/"kernel_calibration.json",plan["calibration"])
    write_json(OUT/"performance_lock.json",perf)
    write_json(OUT/"run_plan.json",plan)
    return plan


def lock():
    from issue6.runner import checked_plan
    plan=checked_plan(ROOT,formal=False)
    if plan["status"]!="prepared":
        raise RuntimeError("Need prepared plan with smoke checks")
    cpuinfo=read_json(CPU)["folds"]
    off=read_json(ASSETS)
    perf=read_json(OUT/"performance_lock.json")
    charged=plan["preflight_gpu_seconds"]
    charges=read_json(ROOT.run/"gpu_ledger.json")
    if charges["active"]:
        raise RuntimeError("Smoke still active")
    charged+=sum(row["seconds"] for row in charges["phases"])
    save_times=[]
    max_seconds=0.
    projected_stored=0
    for dataset in FOLDS:
        rows=[j for j in plan["jobs"] if j["cfg"]["dataset"]==dataset and j["action"]=="train"]
        smokes=[read_json(OUT/j["id"]/"smoke.json") for j in rows]
        for job,r in zip(rows,smokes):
            if not r["passed"] or not 2<=r["optimizer_steps_reserved"]<=20 or r.get("verified_oom_budgets")!=job.get("oom_budgets"):
                raise ValueError("Science configuration smoke/fallback unverified")
        fold=perf["folds"][dataset]
        if fold["r1_decision"]=="reuse":
            old_rng=off["r1_reuse"][dataset]["training_rng"]
            if any(r["training_rng"]!=old_rng for r in smokes):
                raise RuntimeError("Historical B32 training RNG differs; reuse not strictly admissible")
            fold["historical_training_rng_verified_in_all_fresh_smokes"]=True
        est=fold["projections"][fold["selected"]["key"]]
        # Smoke validation is a small full-text source_val subset. Prefer
        # token-exposure timing to sample extrapolation where lengths differ.
        ev=max(r["validation_seconds"]*cpuinfo[dataset]["source_val_count"]/r["validation_samples"] for r in smokes)
        ev=max(est["validation_seconds_per_epoch"],ev)
        save_times.extend(r["checkpoint_save_seconds"] for r in smokes)
        save=max(15.,max(r["checkpoint_save_seconds"] for r in smokes)*1.2)
        full=estimate(fold["selected"],cpuinfo[dataset],off,validation_s=ev,save_s=save)
        fold["selected_final_projection"]=full
        max_seconds+=full["max_20epoch_fold_seconds"]
        projected_stored+=len(rows)*max(r["best_bytes"] for r in smokes)
    h=Storage(ROOT,plan)
    storage=h.check(future=projected_stored+h.best+h.last*2)
    closeout=max(900,max(save_times))
    feasible=max_seconds+charged+closeout<=44*3600
    perf["feasibility"]=dict(projected_20epoch_seconds=max_seconds,charged_before_launch_seconds=charged,
        closeout_margin_seconds=closeout,remaining_after_projection_seconds=44*3600-charged-closeout-max_seconds,
        typical_10epoch_seconds=sum(f["selected_final_projection"]["typical_10epoch_fold_seconds"] for f in perf["folds"].values()),
        storage=storage,passed=feasible)
    write_json(OUT/"performance_lock.json",perf)
    plan["feasibility"]=perf["feasibility"]
    plan["locked_files"]={p.relative_to(ROOT.code).as_posix():sha(p) for p in
        (ASSETS,CPU,LOG,OUT/"preflight_identity.json",OUT/"performance_lock.json",OUT/"kernel_calibration.json",
         OUT/"reuse_identity.json",OUT/"probe_protocol.json",OUT/"implementation_checks.json")}
    plan.update(status="locked" if feasible else "budget_stopped",locked_at=now())
    write_json(OUT/"run_plan.json",plan)
    if not feasible:
        raise RuntimeError("Full locked 20-epoch queue projection exceeds authorized 44h less closeout")
    print("locked",sha(OUT/"run_plan.json"),flush=True)


def main():
    cmd=sys.argv[1]
    bind_archive(ROOT)
    if cmd=="_child":
        _,__,dataset,stage,b,enc,down,path,deadline=sys.argv
        return child(dataset,stage,(int(b),int(enc),int(down)),Path(path),float(deadline))
    with ownership(ROOT):
        Storage(ROOT,{}).check()
        if cmd=="cpu":
            cpu()
        elif cmd=="measure":
            measure()
        elif cmd=="prepare":
            build_plan()
        elif cmd=="lock":
            lock()
        else:
            raise ValueError("Expected cpu, measure, prepare or lock")

if __name__=="__main__":
    main()
