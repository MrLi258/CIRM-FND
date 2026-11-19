"""CPU-only source diagnostics and single-claim, interruptible probe slots for Issue 6."""
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# Set before importing numeric libraries. Subprocess startup counts toward each slot.
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name]="4"
os.environ["CUDA_VISIBLE_DEVICES"]=""

from cirm_attempts.assets import digest, jsonl, now, read_json, sha
from issue6.status_io import write_json
from issue6_post.guard import PhaseGuard, ROOTS

REPORT=ROOTS.reports/"postprocess/probes"
DATA=ROOTS.run/"post"
PROTOCOL=ROOTS.reports/"probe_protocol.json"
PROTOCOL_SHA="9a9f1a2a532623529da82f3bc43226ec197200c60bb9d11b05ca8a3849cb9641"
PLAN=ROOTS.reports/"run_plan.json"
KINDS={"linear_task","linear_domain","mlp_domain"}


def require(condition,message):
    if not condition:
        raise ValueError(message)


def register_claim(path, record):
    """Publish a fully-written claim atomically without replacing an existing one."""
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("xb") as f:
            f.write((json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
            f.flush()
            os.fsync(f.fileno())
        os.link(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def schedule(protocol,plan):
    bycell={(j["cfg"]["dataset"]+"_"+j["cfg"]["target_domain"],j["cfg"]["cell"]):j for j in plan["jobs"]}
    seen={}
    for stage in protocol["fit_matrix"]["priority"]:
        for fold,cell,rep,slot in itertools.product(stage["fold_order"],stage["cell_order"],
                                                   stage["representation_order"],stage["slots_per_rep"]):
            kind,condition=slot.split(".")
            key="__".join((fold,cell,kind,rep,condition))
            if key in seen:
                require(stage.get("exclude_already_claimed"),"Duplicate predeclared slot")
                continue
            job=bycell[fold,cell]
            seen[key]=dict(slot_id=key,ordinal=len(seen)+1,run_id=job["id"],fold=fold,cell=cell,kind=kind,
                           condition=condition,representation=rep,num_domains=job["cfg"]["num_domains"])
    require(len(seen)==480 and {k:sum(row["kind"]==k for row in seen.values()) for k in KINDS}==
            dict(linear_task=24,linear_domain=408,mlp_domain=48),"Unexpected fit matrix")
    return list(seen.values())


def source_expected(plan,dataset,split):
    """Use only the frozen source split, independently verify the hash and selection."""
    info=plan["inputs"][dataset]
    cfg=next(j["cfg"] for j in plan["jobs"] if j["cfg"]["dataset"]==dataset)
    folder=ROOTS.asset/info["split_path"]
    path=folder/(split+".jsonl")
    mpath=folder/"source_domain_mapping.json"
    require(split in ("source_train","source_val") and sha(path)==info["split"][path.name]
            and sha(mpath)==info["split"][mpath.name],"Frozen source input mismatch")
    mapping=read_json(mpath)
    rows=[]
    with path.open(encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            sid,y,d=r["sample_id"],r["class_id"],r["domain"]
            require(d!=cfg["target_domain"] and d in mapping and y in (0,1),"Unexpected source record")
            rows.append((sid,y,d))
    require(len(rows)==len({r[0] for r in rows}),"Duplicate source IDs")
    roles={}
    if split=="source_train":
        groups={}
        for sid,y,d in rows:
            groups.setdefault((d,y),[]).append(sid)
        for group in groups.values():
            def ranks(purpose):
                return lambda sid:(hashlib.sha256(f"2021|{purpose}|{sid}".encode()).digest(),sid)
            subset=sorted(group,key=ranks("select"))[:128]
            n=len(subset)
            tune=set(sorted(subset,key=ranks("tune"))[:max(1,n//4)]) if n>=2 else set()
            roles.update({sid:"probe_tune" if sid in tune else "probe_fit" for sid in subset})
    else:
        roles={sid:split for sid,_,_ in rows}
    return [(sid,y,mapping[d],d,roles[sid]) for sid,y,d in rows if sid in roles],mapping


def inspect_inputs(plan,protocol):
    import numpy as np
    expected={}
    metadata={}
    for job in plan["jobs"]:
        rid=job["id"]
        dataset=job["cfg"]["dataset"]
        if job["action"]=="reuse":
            best=job["best"]["sha256"]
        else:
            manifest=read_json(ROOTS.reports/rid/"run_manifest.json")
            require(manifest["status"]=="completed","Source training incomplete")
            best=manifest["best"]["sha256"]
        meta={}
        for split in ("source_train","source_val"):
            if (dataset,split) not in expected:
                expected[dataset,split]=source_expected(plan,dataset,split)
            rows,mapping=expected[dataset,split]
            path=DATA/rid/(split+".npz")
            m=read_json(path.with_suffix(".json"))
            require(m["run_id"]==rid and m["split"]==split and m["protocol_sha256"]==PROTOCOL_SHA
                    and m["domain_mapping"]==mapping and m["best_sha256"]==best and m["sha256"]==sha(path)
                    and m["schema"]=="issue-6-source-representations-v1"
                    and m["precision"]=="CUDA BF16 encoder / FP32 head / eval","Source cache identity mismatch")
            with np.load(path,allow_pickle=False) as data:
                names=("sample_id","y","d","domain","role")
                actual=list(zip(*(data[k].tolist() for k in names),strict=True))
                require(actual==rows and len(rows)==m["n"],"Source IDs, labels, roles or domains differ from frozen selection")
                require(set(protocol["representations_order"])<=set(data.files),"Missing representation")
                for rep in protocol["representations_order"]:
                    v=data[rep]
                    require(v.dtype==np.float32 and v.ndim==2 and len(v)==m["n"] and np.isfinite(v).all(),
                            "Nonfinite or unexpected source representation "+rep)
            meta[split]={"sha256":m["sha256"],"n":m["n"],"metadata_sha256":sha(path.with_suffix(".json")),
                         "sample_order_sha256":m["id_sha256"],"role_sha256":m["role_sha256"]}
        metadata[rid]=dict(best_sha256=best,caches=meta)
    return metadata


def slot_dir(slot):
    return REPORT/slot["run_id"]/"slots"/slot["slot_id"]


def part_data(run_id,identity,rep=None):
    import numpy as np
    data={}
    for part in ("source_train","source_val"):
        path=DATA/run_id/(part+".npz")
        m=identity["caches"][part]
        require(sha(path)==m["sha256"] and sha(path.with_suffix(".json"))==m["metadata_sha256"],"Source cache drift")
        with np.load(path,allow_pickle=False) as z:
            keys=list(z.files) if rep is None else [rep,"y","d","role"]
            data[part]={k:z[k] for k in keys}
    return data


def child(kind,path,deadline):
    # Include imports and shutdown in the external watchdog as well as the
    # subprocess deadline. Even a venv redirector losing its parent is bounded.
    timer=threading.Timer(max(0.,deadline-time.time()),os._exit,(75,))
    timer.daemon=True
    timer.start()
    try:
        from threadpoolctl import threadpool_limits
        claim=read_json(path)
        require(claim["protocol_sha256"]==PROTOCOL_SHA and claim["deadline"]==deadline,"Claim identity mismatch")
        if kind=="fit":
            from .probes_fit import fit
            slot=claim["slot"]
            require(path==slot_dir(slot)/"claim.json","Expected registered fit slot")
            data=part_data(slot["run_id"],claim["identity"],slot["representation"])
            with threadpool_limits(limits=4):
                result=fit(slot,data["source_train"],data["source_val"],path.with_name("epochs.json"),deadline)
        else:
            from .probes_mechanism import diagnose
            rid=claim["run_id"]
            require(path==REPORT/rid/"mechanism_claim.json","Expected registered source mechanism claim")
            data=part_data(rid,claim["identity"])
            with threadpool_limits(limits=4):
                result=diagnose(data,read_json(PROTOCOL),claim["q"],claim["num_domains"])
            result.update(run_id=rid,identity=claim["identity"],best_sha256=claim["identity"]["best_sha256"],
                          protocol_sha256=PROTOCOL_SHA)
        result.update(claim_sha256=sha(path),finished_at=now(),finished_unix=time.time())
        write_json(path.with_name("worker_result.json" if kind=="fit" else "source_mechanism.json"),result)
    finally:
        timer.cancel()


def call_child(kind,path,deadline):
    cmd=[sys.executable,"-B","-m","issue6_post.probes","--child",kind,"--claim",str(path),"--deadline",str(deadline)]
    with path.with_name("worker.log" if kind=="fit" else "mechanism.log").open("ab") as log:
        proc=subprocess.Popen(cmd,cwd=ROOTS.code,stdout=log,stderr=subprocess.STDOUT)
        try:
            return proc.wait(timeout=max(0.,deadline-time.time()))
        except subprocess.TimeoutExpired:
            import psutil
            try:
                p=psutil.Process(proc.pid)
                for child_proc in reversed(p.children(recursive=True)):
                    try:
                        child_proc.kill()
                    except psutil.NoSuchProcess:
                        pass
                p.kill()
            except psutil.NoSuchProcess:
                pass
            proc.wait(timeout=2)
            return 75


def missing(slot,status,reason):
    return {**slot,"status":status,"reason":reason,"converged":False,"evaluable":False,"metrics":{}}


def compact(result):
    return {k:v for k,v in result.items() if k not in ("validation_predictions","validation_p_fake")}


def run(deadline):
    guard=PhaseGuard()
    deadline=min(deadline,guard.hard_deadline)
    soft=min(deadline-300,guard.soft_deadline)
    require(sha(PROTOCOL)==PROTOCOL_SHA,"Frozen Issue 6 probe protocol drift")
    protocol,plan=read_json(PROTOCOL),read_json(PLAN)
    script_hash=digest({p.name:sha(p) for p in Path(__file__).parent.glob("probes*.py")})
    guard.check(extra=16*2**20)
    report_path=REPORT/"summary.json"
    ledger_path=REPORT/"cpu_accounting.json"
    prior=read_json(ledger_path) if ledger_path.exists() else {}
    external=read_json(ROOTS.run/"postprocess/ledger.json")
    active=external["active"]
    require(active["kind"]=="cpu" and active["stage"]=="probes","Expected active source probe CPU phase")
    previous_probe_wall=sum(r["seconds"] for r in external["phases"] if r["kind"]=="cpu" and r["stage"]=="probes")
    # The owner has already included the separately charged CPU work nested
    # inside GPU phases. Subtract the prior probe overhead here before adding
    # its local total below, so that a resumed phase cannot double-charge it.
    previous_probe_other=max(0.,previous_probe_wall-prior.get("fit_seconds",0.))
    nonprobe_before=max(0.,3600-active["cpu_overhead_available"]-previous_probe_other)
    probe_other_before=max(prior.get("probe_other_seconds",0.),previous_probe_wall-prior.get("fit_seconds",0.))
    # A worker that exited without closing a phase consumes the outstanding
    # non-fit reserve; its fit claims never become retriable.
    if prior.get("active_other_unix") is not None:
        recovered=prior.get("probe_other_seconds",0.)+max(0.,min(time.time(),prior["other_hard_limit"])-prior["active_other_unix"])
        probe_other_before=max(probe_other_before,recovered)
    current_start=active["start"]
    charged_this_invocation=0.
    accounting={}
    def other_spent():
        return nonprobe_before+probe_other_before+max(0.,time.time()-current_start-charged_this_invocation)
    def persist_accounting(finished=False,active_fit=False):
        spent=other_spent()
        accounting.update(other_seconds=spent,probe_other_seconds=spent-nonprobe_before,
                          external_other_seconds=nonprobe_before,active_other_unix=None if finished or active_fit else time.time(),
                          other_hard_limit=min(soft,time.time()+max(0,3600-spent)),updated_at=now(),finished=finished)
        write_json(ledger_path,accounting)
    persist_accounting()
    identities=inspect_inputs(plan,protocol)
    if report_path.exists():
        existing=read_json(report_path)
        require(existing["finished"] and existing["inputs"]==identities and existing["matrix"]==480
                and existing["protocol_sha256"]==PROTOCOL_SHA and existing["implementation_sha256"]==script_hash
                and sha(REPORT/"results.jsonl")==existing["results_sha256"],"Existing terminal probe evidence changed")
        for row in existing["mechanism_by_run"].values():
            if row["status"]=="completed":
                require(sha(row["path"])==row["sha256"],"Existing source mechanism digest mismatch")
        accounting.update(fit_slots_claimed=existing["claimed_slot_count"],fit_seconds=existing["accounting"]["fit_seconds"])
        persist_accounting(finished=True)
        return existing
    jobs={j["id"]:j for j in plan["jobs"]}
    slots=schedule(protocol,plan)
    for slot in slots:
        slot["best_sha256"]=identities[slot["run_id"]]["best_sha256"]
    # Existing claims are permanent; validate identity and count their full
    # reservation on uncertain/interrupted exit. No automatic fits are repeated.
    fit_charged=0.
    claimed={}
    results=[]
    for slot in slots:
        path=slot_dir(slot)/"claim.json"
        if not path.exists():
            continue
        c=read_json(path)
        require(c["slot"]==slot and c["identity"]==identities[slot["run_id"]]
                and c["protocol_sha256"]==PROTOCOL_SHA and c["implementation_sha256"]==script_hash,
                "Already claimed probe differs from frozen inputs/recipe")
        done=path.with_name("slot_result.json")
        if done.exists():
            record=read_json(done)
            require(record["claim_sha256"]==sha(path),"Stale probe result")
        else:
            # Never start a concurrent replacement for an unclosed fit.
            require(time.time()>=c["deadline"],"A previous fit is still within its hard execution window")
            worker_result=path.with_name("worker_result.json")
            if worker_result.exists():
                r=read_json(worker_result)
                require(r["claim_sha256"]==sha(path) and r["finished_unix"]<=c["deadline"],"Prior fit result mismatch")
                record={**slot,**compact(r)}
            else:
                record=missing(slot,"interrupted","prior fit claim without verified result")
            record.update(claim_sha256=sha(path),charged_seconds=c["slot_cap_seconds"])
            write_json(done,record)
        fit_charged+=record["charged_seconds"]
        claimed[slot["slot_id"]]=record

    for slot in slots:
        if slot["slot_id"] in claimed:
            results.append(claimed[slot["slot_id"]])
            continue
        cap=120 if slot["kind"]=="mlp_domain" else 45
        if (fit_charged+cap>25200 or time.time()+cap>=soft or other_spent()>=3600-300):
            results.append(missing(slot,"not_evaluated_budget","No complete fit reservation and normal-exit margin"))
            continue
        guard.check(seconds=cap,extra=2**20)
        start=time.time()
        # Reserve one second inside each slot for reconciliation and persistence.
        until=start+cap-1.
        path=slot_dir(slot)/"claim.json"
        persist_accounting(active_fit=True)
        claim=dict(slot=slot,identity=identities[slot["run_id"]],protocol_sha256=PROTOCOL_SHA,
                   implementation_sha256=script_hash,started_unix=start,started_at=now(),deadline=until,slot_cap_seconds=cap)
        register_claim(path,claim)
        rc=call_child("fit",path,until)
        result_path=path.with_name("worker_result.json")
        if rc==0 and result_path.exists():
            scientific=read_json(result_path)
            require(scientific["claim_sha256"]==sha(path) and scientific["finished_unix"]<=until,"Fit output outside claim")
            row={**slot,**compact(scientific),"worker_result_sha256":sha(result_path)}
        else:
            row=missing(slot,"timeout" if rc==75 else "failed",f"CPU subprocess exit {rc}")
        row.update(claim_sha256=sha(path),return_code=rc,charged_seconds=time.time()-start)
        write_json(path.with_name("slot_result.json"),row)
        fit_charged+=row["charged_seconds"]
        charged_this_invocation+=row["charged_seconds"]
        claimed[slot["slot_id"]]=row
        results.append(row)
        accounting.update(fit_slots_claimed=len(claimed),fit_seconds=fit_charged)
        persist_accounting()
        if len(claimed)%20==0:
            print(f"Source probes {len(claimed)}/480 claims, {fit_charged:.1f}s fit wall",flush=True)
    jsonl(REPORT/"results.jsonl",results)
    mechanisms={}
    for rid,identity in identities.items():
        path=REPORT/rid/"mechanism_claim.json"
        result_path=path.with_name("source_mechanism.json")
        cfg=jobs[rid]["cfg"]
        if path.exists():
            c=read_json(path)
            require(c["identity"]==identity and c["implementation_sha256"]==script_hash and c["protocol_sha256"]==PROTOCOL_SHA,
                    "Existing mechanism inputs differ")
            if result_path.exists() and read_json(result_path).get("claim_sha256")==sha(path):
                mechanisms[rid]=dict(status="completed",path=str(result_path),sha256=sha(result_path))
            else:
                mechanisms[rid]=dict(status="unavailable",reason="previous source diagnostic did not complete")
            continue
        remaining=3600-other_spent()-300
        until=min(soft-5,time.time()+remaining)
        if until<=time.time()+5:
            mechanisms[rid]=dict(status="not_evaluated_budget",reason="CPU diagnostic budget exhausted")
            continue
        guard.check(extra=8*2**20)
        register_claim(path,dict(identity=identity,run_id=rid,protocol_sha256=PROTOCOL_SHA,
                             implementation_sha256=script_hash,num_domains=cfg["num_domains"],
                             q=plan["q"][cfg["dataset"]],started_at=now(),deadline=until))
        rc=call_child("mechanism",path,until)
        if rc==0 and result_path.exists():
            require(read_json(result_path)["claim_sha256"]==sha(path),"Wrong source mechanism identity")
            mechanisms[rid]=dict(status="completed",sha256=sha(result_path),path=str(result_path))
        else:
            mechanisms[rid]=dict(status="timeout" if rc==75 else "failed",return_code=rc,log=str(path.with_name("mechanism.log")))
        persist_accounting()
    statuses={s:sum(r["status"]==s for r in results) for s in sorted({r["status"] for r in results})}
    require(len(results)==len(slots)==480,"Missing slot accounting")
    accounting.update(fit_slots_claimed=len(claimed),fit_seconds=fit_charged)
    persist_accounting(finished=True)
    summary=dict(finished=True,matrix=480,accounted_slot_count=len(results),claimed_slot_count=len(claimed),
                 protocol_sha256=PROTOCOL_SHA,implementation_sha256=script_hash,completed_at=now(),
                 best_sha256_by_run={rid:s["best_sha256"] for rid,s in identities.items()},
                 mechanism_by_run=mechanisms,slot_status_counts=statuses,converged=sum(r["converged"] for r in results),
                 evaluable=sum(r["evaluable"] for r in results),inputs=identities,results_sha256=sha(REPORT/"results.jsonl"),
                 accounting=accounting)
    write_json(report_path,summary)
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--deadline",type=float,required=True)
    parser.add_argument("--child",choices=("fit","mechanism"))
    parser.add_argument("--claim",type=Path)
    args=parser.parse_args()
    if args.child:
        return child(args.child,args.claim,args.deadline)
    return run(args.deadline)


if __name__=="__main__":
    main()
