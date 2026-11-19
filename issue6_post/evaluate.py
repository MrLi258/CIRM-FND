"""Source-selected best extraction and once-only, locked target evaluation for Issue 6."""
import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from unittest.mock import patch

from issue6.intake import CODE, CONTRACT, EVIDENCE, OUT, REPORT   # offline environment before HF imports
from cirm_attempts.assets import Split, bind_archive, digest, jsonl, now, read_json, sha
from issue6.status_io import write_json
from issue6.resources import Roots

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

ROOT = Roots.create()
PROTOCOL = REPORT / "probe_protocol.json"
PLAN = REPORT / "run_plan.json"
LOCK = REPORT / "target_evaluation_lock.json"
SUMMARY = REPORT / "postprocess/probes/summary.json"
CACHE = OUT / "post"
METRICS = ("macro_f1","auroc","accuracy","true_news_false_positive_rate","fake_news_recall",
           "predicted_fake_fraction","n","confusion_matrix")


def context():
    from issue6.runner import installed_environment, seed_all
    from issue6.recovery_identity import recovery_runtime, verified_sources
    bind_archive(ROOT)
    seal = read_json(REPORT/"launch_lock.json")
    complete = read_json(OUT/"TRAINING_COMPLETE")
    if (seal["contract_commit"] != CONTRACT or complete["status"] != "TRAINING_COMPLETE" or
            complete["plan_sha256"] != seal["plan_sha256"] or sha(PLAN) != seal["plan_sha256"]):
        raise RuntimeError("Postprocessing requires the completed, sealed source training matrix")
    os.environ["CIRM_ISSUE6_PLAN_SHA256"] = seal["plan_sha256"]
    installed_environment(ROOT)
    plan = read_json(PLAN)
    verified_sources(ROOT,plan,recovery_runtime(ROOT,plan))
    for ds,info in plan["inputs"].items():
        folder=ROOT.asset/info["split_path"]
        for name,h in info["split"].items():
            if not name.startswith("target_test.") and sha(folder/name)!=h:
                raise ValueError("Source partition or metadata drift")
        for name,h in info["encoder"]["assets"].items():
            if sha(ROOT.asset/info["encoder"]["path"]/name)!=h:
                raise ValueError("Offline encoder/tokenizer drift")
        init,schedule=plan["initialization"][ds],plan["sampling"][ds]
        if sha(init["path"])!=init["file_sha256"] or sha(schedule["path"])!=schedule["sha256"]:
            raise ValueError("Sealed untrained initialization or schedule drift")
    seed_all(cuda=False)
    return plan


def discover(plan,job):
    """Identify the sole completed source best. This function never reads a target data file."""
    cfg=job["cfg"]
    rid=job["id"]
    if job["action"]=="reuse":
        matches=[r for r in read_json(REPORT/"reuse_identity.json")["rows"] if r["new_comparison_row"]==rid]
        if len(matches)!=1 or not matches[0]["matched"] or cfg["cell"]!="R1" or cfg["batch_size"]!=32:
            raise ValueError("No strict old-D identity for the reused R1")
        reuse=matches[0]
        if job["best"]["sha256"]!=reuse["best_sha256"] or job["reused_from"]!=reuse["reused_from"]:
            raise ValueError("Locked R1 identity mismatch")
        rd=CODE/"reports/issue-3"/reuse["reused_from"]
        manifest_path=rd/"run_manifest.json"
        if sha(manifest_path)!=reuse["readback_files"]["run_manifest.json"]:
            raise ValueError("Historical R1 manifest checksum drift")
    else:
        reuse=None
        rd=REPORT/rid
        manifest_path=rd/"run_manifest.json"
    m=read_json(manifest_path)
    expected=job["reused_from"] if reuse else rid
    if m["status"]!="completed" or m["run_id"]!=expected or m["best"]["status"]!="retained_local":
        raise RuntimeError("Checkpoint did not pass its source-validation completion gate")
    identity=m["identity"]
    if reuse:
        if (identity["execution_code_ref"]!=reuse["execution_code_ref"] or m["best"]["sha256"]!=reuse["best_sha256"]
                or sha(rd/"predictions_source_val.jsonl")!=reuse["readback_files"]["predictions_source_val.jsonl"]):
            raise ValueError("Historical source evidence drift")
    else:
        from issue6.runner import job_identity
        if identity!=job_identity(plan,job):
            raise ValueError("Completed source provenance differs from sealed formal run")
    best=Path(m["best"]["path"])
    if not reuse and best.resolve()!=(OUT/rid/"best.pt").resolve():
        raise ValueError("Unexpected formal checkpoint path")
    if reuse and best.resolve()!=Path(reuse["best_path"]).resolve():
        raise ValueError("Unexpected historical R1 checkpoint path")
    return dict(run_id=rid,cell=cfg["cell"],dataset=cfg["dataset"],target_domain=cfg["target_domain"],
                selected_on="source_val",best_sha256=m["best"]["sha256"],best_path=str(best),variant_id=cfg["variant_id"],
                selected_step=m["selected_step"],selected_epoch=m["selected_epoch"],
                training_execution_code_ref=identity["execution_code_ref"],training_run_id=expected,
                training_attempt_execution_refs=[a.get("operational_runtime",{}).get("execution_code_ref",identity["execution_code_ref"])
                                                 for a in m["attempts"]],
                manifest_sha256=sha(manifest_path),manifest_path=str(manifest_path),source_report_dir=str(rd),
                config_sha256=job["config_sha256"],plan_sha256=sha(PLAN)), m, reuse


def verify_best(plan,job):
    ident,manifest,reuse=discover(plan,job)
    if sha(ident["best_path"])!=ident["best_sha256"]:
        raise ValueError("Source selected best checkpoint checksum drift")
    return ident,manifest,reuse


def load_best(plan,job,device):
    from issue6.runner import Model, read_checkpoint, apply_budgets
    ident,m,reuse=verify_best(plan,job)
    ck=read_checkpoint(ident["best_path"],"best",m["identity"])
    if (ck["selected_on"]!="source_val" or ck["step"]!=ident["selected_step"] or
            ck["epoch"]!=ident["selected_epoch"] or ck["identity"]["variant_id"]!=job["cfg"]["variant_id"]):
        raise ValueError("Checkpoint role/selection mismatch")
    model=Model(ROOT,plan,job)
    model.load_state_dict(ck["model"],strict=True)
    apply_budgets(model,ck["execution_budgets"])
    model.to(device).eval()
    source_rows=ck["source_predictions"]
    return model,ident,m,source_rows


def metric_record(rows):
    """Recompute scores from continuous logits and a fixed probability threshold of .5."""
    from common.metrics import metrics
    if not rows or len({r["sample_id"] for r in rows})!=len(rows):
        raise ValueError("Expected nonempty unique prediction IDs")
    y=np.asarray([r["label"] for r in rows])
    logits=np.asarray([r["logit"] for r in rows],dtype=float)
    if not np.isfinite(logits).all() or not set(y.tolist()) <= {0,1}:
        raise ValueError("Expected finite logits and valid binary labels")
    pred=logits>=0
    # Match the original per-example FP32 sigmoid including kernel rounding.
    probs=[torch.tensor(v,dtype=torch.float32).sigmoid().item() for v in logits]
    if (not np.array_equal(pred,[r["prediction"] for r in rows])
            or not np.array_equal(probs,[r["p_fake"] for r in rows])):
        raise ValueError("Stored probabilities/predictions disagree with fixed threshold")
    metadata=[{"domain":r["domain"],"class_id":r["label"]} for r in rows]
    result=metrics(metadata,logits)
    result.update(true_news_false_positive_rate=float(pred[y==0].mean()) if (y==0).any() else None,
                  fake_news_recall=float(pred[y==1].mean()) if (y==1).any() else None,
                  predicted_fake_fraction=float(pred.mean()),confusion_matrix=[
                      [int(np.sum((y==label)&(pred==p))) for p in (0,1)] for label in (0,1)])
    return result


def checked_source(data,part,cfg):
    if part not in ("source_train","source_val") or data.part!=part or cfg["target_domain"] in data.mapping:
        raise ValueError("Source partition gate failed")
    ids=[r["sample_id"] for r in data.records]
    if len(ids)!=len(set(ids)) or any(r["domain"] not in data.mapping for r in data.records):
        raise ValueError("Unexpected IDs or domain in a source partition")


def cache_arrays(output,model):
    a=output.aux
    exlogit=model.head.classifier(a["e"]).squeeze(-1)
    values={k:a[k] for k in ("c","u","hc_summary","g","z")}
    values.update(e_all=a["e"].flatten(1),expert_logits=exlogit,final_logit=output.logits.reshape(-1,1))
    for k in range(5):
        values[f"e_{k}"]=a["e"][:,k]
        values[f"expert_logit_{k}"]=exlogit[:,k:k+1]
    return {k:v.detach().float().cpu().numpy() for k,v in values.items()}


@torch.no_grad()
def extract_part(model,job,ident,data,part,guard,selected=None,roles=None):
    checked_source(data,part,job["cfg"])
    selected=set(selected) if selected is not None else None
    indices=[i for i,r in enumerate(data.records) if selected is None or r["sample_id"] in selected]
    ids=[data.records[i]["sample_id"] for i in indices]
    if not ids or selected is not None and set(ids)!=selected:
        raise ValueError("Source sample plan cannot be reproduced")
    row_roles=[roles[s] if roles else part for s in ids]
    provenance=dict(best_sha256=ident["best_sha256"],run_id=job["id"],protocol_sha256=sha(PROTOCOL),
                    split=part,n=len(ids),domain_mapping=data.mapping,id_sha256=digest(ids),role_sha256=digest(row_roles),
                    schema="issue-6-source-representations-v1",precision="CUDA BF16 encoder / FP32 head / eval")
    path=CACHE/job["id"]/(part+".npz")
    meta=path.with_suffix(".json")
    if path.is_file() and meta.is_file():
        saved=read_json(meta)
        if any(saved.get(k)!=v for k,v in provenance.items()) or sha(path)!=saved["sha256"]:
            raise ValueError("Source cache identity drift")
        return saved
    path.parent.mkdir(parents=True,exist_ok=True)
    columns={}
    for start in range(0,len(indices),16):
        guard.check()
        batch=indices[start:start+16]
        docs,_,_=data.batch(batch,torch.device("cuda:0"),model.encoder)
        output=model.output(docs)
        arr=cache_arrays(output,model)
        finite=all(v.shape[0]==len(batch) and v.dtype==np.float32 and np.isfinite(v).all() for v in arr.values())
        if not finite:
            raise FloatingPointError("Nonfinite/invalid source representation")
        for k,v in arr.items():
            columns.setdefault(k,[]).append(v)
        if part=="source_train" and start==0:
            progress=REPORT/"postprocess"/job["id"]/"source_progress.json"
            write_json(progress,dict(run_id=job["id"],best_sha256=ident["best_sha256"],phase="source_extraction",
                split=part,observed_at=now(),samples=len(batch),batch_size=len(batch),sample_count=len(batch),
                unique_ids=len(set(ids[:len(batch)])),sample_ids=ids[:len(batch)],sample_ids_sha256=digest(ids[:len(batch)]),
                n_representations=17,finite=True,model_training=model.training,optimizer_steps=0,
                logit_range=[float(arr["final_logit"].min()),float(arr["final_logit"].max())]))
        del docs,output,arr
    with guard.cpu_audit():
        arrays={k:np.concatenate(blocks) for k,blocks in columns.items()}
        rr=[data.records[i] for i in indices]
        arrays.update(sample_id=np.array(ids),role=np.array(row_roles),y=np.array([r["class_id"] for r in rr],dtype=np.int64),
                      d=np.array([data.mapping[r["domain"]] for r in rr],dtype=np.int64),domain=np.array([r["domain"] for r in rr]),
                      length=np.array([len(data.ids[i])+model.encoder.special for i in indices],dtype=np.int64))
        extra=sum(a.nbytes for a in arrays.values())+2**20
        guard.check(extra=extra)
        tmp=path.with_suffix(".npz.tmp")
        with tmp.open("wb") as f:
            np.savez(f,**arrays)
        guard.check()
        os.replace(tmp,path)
        result={**provenance,"path":str(path),"sha256":sha(path),"bytes":path.stat().st_size}
        write_json(meta,result)
        return result


def model_digest(model):
    from cirm_attempts.loader import tensor_digest
    return tensor_digest(model.state_dict())


def gradient_batches(data,plan,job):
    from cirm_attempts.issue6_methods import group_plan
    schedule=plan["sampling"][job["cfg"]["dataset"]]
    order=np.load(schedule["path"],allow_pickle=False)
    # First three immutable sampler batches eligible for both true-label MMDs.
    # This uses only source metadata, independently of parameters or probe outcomes.
    selected=[]
    for pos,row in enumerate(order):
        ix=row.tolist()
        ids=[data.records[i]["sample_id"] for i in ix]
        grouping=group_plan(data.y[ix].tolist(),data.d[ix].tolist(),ids,job["cfg"]["num_domains"])
        if min(grouping["valid_pair_count"])>0:
            selected.append((pos,ix,ids))
            if len(selected)==3:
                break
    return selected


def best_gradients(model,data,plan,job,ident,guard):
    from cirm_attempts.issue6_methods import objective,replay_gradient_audit
    rd=REPORT/job["id"]
    path=rd/"best_gradients.json"
    if path.exists():
        stored=read_json(path)
        if stored["best_sha256"]!=ident["best_sha256"]:
            raise RuntimeError("Gradient artifact checkpoint drift")
        return stored
    with guard.cpu_audit():
        batches=gradient_batches(data,plan,job)
        if len(batches)!=3 or model.training or any(module.training for module in model.modules()):
            raise ValueError("Expected three fixed source batches and eval-mode model")
        before=model_digest(model)
    state=dict(run_id=job["id"],best_sha256=ident["best_sha256"],model_weight_sha256_before=before,
               optimizer_steps=0,eval=True,dropout="eval_off",s=1,fold=job["cfg"]["dataset"],rows=[])
    rd.mkdir(parents=True,exist_ok=True)
    original=model.encoder._encode
    # Activate only the memory-saving encoder replay during backwards. Every
    # module stays in eval mode; original full windows, autocast and RNG apply.
    def encode_with_checkpoint(ids,mask):
        return checkpoint(original,ids,mask,use_reentrant=False,preserve_rng_state=True)
    with patch.object(model.encoder,"_encode",encode_with_checkpoint):
        for n,(pos,ix,ids) in enumerate(batches):
            guard.check()
            result_file=rd/f"best_gradient_batch_{n+1}.json"
            if result_file.exists():
                row=read_json(result_file)
                if row["best_sha256"]!=ident["best_sha256"] or row["sample_ids"]!=ids:
                    raise ValueError("Gradient reservation drift")
                if row["status"]=="claimed":
                    row.update(status="unavailable_interrupted",reason="previously claimed batch; no repeated diagnostic")
                    write_json(result_file,row)
            else:
                row=dict(status="claimed",best_sha256=ident["best_sha256"],sample_ids=ids,schedule_step=pos+1,
                         claimed_at=now(),unique_ids=len(set(ids)),logical_batch=len(ix))
                write_json(result_file,row)
                def forward_parts():
                    guard.check()
                    docs,y,d=data.batch(ix,torch.device("cuda:0"),model.encoder)
                    out=model.output(docs)
                    _,parts,_=objective(model.head,out,y,d,ids,1.,plan["calibration"][job["cfg"]["dataset"]]["q"])
                    return out,parts
                norms,reference=replay_gradient_audit(model,forward_parts)
                if any(not math.isfinite(v) for block in norms.values() for v in block.values() if v is not None):
                    raise FloatingPointError("Nonfinite source-best gradient diagnostic")
                row.update(status="measured",finished_at=now(),norms=norms,reference=reference)
                write_json(result_file,row)
            state["rows"].append(row)
    model.zero_grad(set_to_none=True)
    with guard.cpu_audit():
        state["model_weight_sha256_after"]=model_digest(model)
        if before!=state["model_weight_sha256_after"] or sha(ident["best_path"])!=ident["best_sha256"]:
            raise RuntimeError("Source best changed during read-only gradient extraction")
    state.update(artifact_complete=True,measured_batches=sum(r["status"]=="measured" for r in state["rows"]))
    write_json(path,state)
    return state



def json_rows(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def source(plan,job,guard):
    from cirm_attempts.diagnostics import select_probe_records
    from issue6.runner import verify_predictions
    if LOCK.exists():
        raise RuntimeError("Source diagnostics are sealed for target evaluation")
    guard.check()
    device=torch.device("cuda:0")
    with guard.cpu_audit():
        model,ident,manifest,selected=load_best(plan,job,device)
        rd=REPORT/job["id"]
        rd.mkdir(parents=True,exist_ok=True)
        train=Split(ROOT,job["cfg"],"source_train",model.encoder)
        subset,roles=select_probe_records(train.records)
        wanted=[r["sample_id"] for r in subset]
    cached_train=extract_part(model,job,ident,train,"source_train",guard,wanted,roles)
    with guard.cpu_audit():
        validation=Split(ROOT,job["cfg"],"source_val",model.encoder)
        val_ids=[r["sample_id"] for r in validation.records]
        if set(val_ids)&{r["sample_id"] for r in train.records}:
            raise ValueError("Source train/validation identity overlap")
    cached_val=extract_part(model,job,ident,validation,"source_val",guard)
    with guard.cpu_audit():
        with np.load(cached_val["path"],allow_pickle=False) as cache:
            observed=[{"sample_id":str(i),"logit":float(x)} for i,x in zip(cache["sample_id"],cache["final_logit"][:,0],strict=True)]
        stored_path=Path(ident["source_report_dir"])/"predictions_source_val.jsonl"
        stored=json_rows(stored_path)
        delta=verify_predictions(selected,observed)
        persisted_delta=verify_predictions(stored,observed)
        if any((r["sample_id"],r["domain"],int(r["class_id"]))!=(s["sample_id"],s["domain"],s["label"])
               for r,s in zip(validation.records,stored,strict=True)):
            raise ValueError("Source verification row metadata mismatch")
        actual_metrics=metric_record(stored)
        ref_metrics=manifest.get("metrics_source_val",manifest.get("source_metrics"))
        if any(not math.isclose(actual_metrics[k],ref_metrics[k],rel_tol=1e-7,abs_tol=1e-8)
               for k in (*METRICS[:-1],"domain_macro_f1","bce")):
            raise ValueError("Reloaded best source metrics mismatch")
    gradients=best_gradients(model,train,plan,job,ident,guard)
    from .guard import LOCK as POST_SEAL
    result={**ident,"finished":True,"observed_at":now(),"source_metrics":actual_metrics,
            "source_predictions_path":str(stored_path),"source_predictions_sha256":sha(stored_path),
            "checkpoint_vs_cache_max_abs_logit":delta,"persisted_vs_cache_max_abs_logit":persisted_delta,
            "source_train":cached_train,"source_val":cached_val,"gradient_sha256":sha(rd/"best_gradients.json"),
            "gradient_measured_batches":gradients["measured_batches"],"post_execution_code_ref":read_json(POST_SEAL)["execution_code_ref"],
            "target_read":False}
    write_json(rd/"source_extraction.json",result)
    print(job["id"],"source best accepted",cached_train["n"],cached_val["n"],"gradients",gradients["measured_batches"],flush=True)


def mechanism_evidence(summary,rid):
    item=summary["mechanism_by_run"][rid]
    directory=SUMMARY.parent/rid
    if item["status"]=="completed":
        path=Path(item["path"])
        if (path.resolve()!=(directory/"source_mechanism.json").resolve() or sha(path)!=item["sha256"] or
                read_json(path)["claim_sha256"]!=sha(directory/"mechanism_claim.json")):
            raise RuntimeError("Missing or changed completed source mechanism artifact")
        return {"status":"completed","sha256":item["sha256"]}
    if item["status"] in ("failed","timeout"):
        log=Path(item["log"])
        if log.resolve()!=(directory/"mechanism.log").resolve() or item["return_code"]==0:
            raise ValueError("Missing source mechanism failure evidence")
        return {"status":item["status"],"log_sha256":sha(log),"claim_sha256":sha(directory/"mechanism_claim.json"),
                "return_code":item["return_code"]}
    if item["status"]=="unavailable" and item.get("reason") and (directory/"mechanism_claim.json").is_file():
        return {**item,"claim_sha256":sha(directory/"mechanism_claim.json")}
    if item["status"]=="not_evaluated_budget" and item.get("reason") and summary["accounting"]["finished"]:
        return dict(item)
    raise ValueError("Unaccounted source mechanism state")



def source_acceptance(plan,guard):
    s=read_json(SUMMARY)
    ids=[j["id"] for j in plan["jobs"]]
    if (s.get("finished") is not True or s["protocol_sha256"]!=sha(PROTOCOL) or s["accounted_slot_count"]!=480
            or set(s["best_sha256_by_run"])!=set(ids) or set(s["mechanism_by_run"])!=set(ids)):
        raise ValueError("Fixed CPU/source diagnostics have not been fully accounted")
    result_path=SUMMARY.parent/"results.jsonl"
    slots=json_rows(result_path)
    if (sha(result_path)!=s["results_sha256"] or len(slots)!=480 or len({r["slot_id"] for r in slots})!=480 or
            any(sum(row["run_id"]==rid for row in slots)!=60 for rid in ids) or
            any(row["best_sha256"]!=s["best_sha256_by_run"][row["run_id"]] for row in slots)):
        raise RuntimeError("The frozen 480-slot matrix is incomplete or has drifted")
    rows=[]
    for job in plan["jobs"]:
        guard.check()
        ident,m,reuse=verify_best(plan,job)
        rid=job["id"]
        rd=REPORT/rid
        extraction=read_json(rd/"source_extraction.json")
        gradients=read_json(rd/"best_gradients.json")
        if (s["best_sha256_by_run"][rid]!=ident["best_sha256"] or not extraction["finished"] or
                any(extraction[k]!=v for k,v in ident.items()) or extraction["target_read"] or
                gradients["best_sha256"]!=ident["best_sha256"] or not gradients["artifact_complete"] or
                gradients["model_weight_sha256_before"]!=gradients["model_weight_sha256_after"] or
                not gradients["eval"] or gradients["optimizer_steps"]!=0 or len(gradients["rows"])!=3 or
                any(r["status"] not in ("measured","unavailable_interrupted") for r in gradients["rows"]) or
                sha(rd/"best_gradients.json")!=extraction["gradient_sha256"]):
            raise RuntimeError("Source gradient/extraction evidence incomplete")
        for part in ("source_train","source_val"):
            meta=extraction[part]
            if meta["best_sha256"]!=ident["best_sha256"] or meta["split"]!=part or sha(meta["path"])!=meta["sha256"]:
                raise RuntimeError("Source cache drift before target lock")
        prediction_source="historical_reuse" if reuse else "new_single_forward"
        src_sha=reuse["readback_files"]["predictions_target_test.jsonl"] if reuse else None
        rows.append({**ident,"configuration":job["cfg"],"threshold":.5,"prediction_source":prediction_source,
                     "prediction_source_sha256":src_sha,"historical_result_sha256":reuse["readback_files"]["target_result.json"] if reuse else None,
                     "source_extraction_sha256":sha(rd/"source_extraction.json"),"mechanism_evidence":mechanism_evidence(s,rid)})
    return rows


def lock_target(plan,guard):
    from .verify import verify_seal
    seal=verify_seal()
    rows=source_acceptance(plan,guard)
    data=dict(task_revision=1,contract_commit=CONTRACT,training_plan_sha256=sha(PLAN),
              post_execution_code_ref=seal["execution_code_ref"],evaluation_code_sha256=sha(Path(__file__)),
              scoring_dependencies={k:sha(CODE/k) for k in ("cirm_attempts/runner.py","cirm_attempts/assets.py",
              "reports/dual_domain_20261112/runtime_source/common/data.py","reports/dual_domain_20261112/runtime_source/common/metrics.py")},
              source_diagnostics_sha256=sha(SUMMARY),protocol_sha256=sha(PROTOCOL),threshold=.5,
              metrics=list(METRICS),confusion_matrix_order="actual rows [true=0,fake=1], predicted columns [true=0,fake=1]",rows=rows)
    if LOCK.exists():
        existing=read_json(LOCK)
        if any(existing.get(k)!=v for k,v in data.items()):
            raise RuntimeError("Existing target lock differs; cannot replace")
        return
    guard.check()
    write_json(LOCK,dict(**data,locked_at=now()))
    print("Source evidence verified; target lock frozen:",sha(LOCK),flush=True)


def target_row(plan,job):
    from .verify import verify_seal
    seal=verify_seal()
    lk=read_json(LOCK)
    if (lk["training_plan_sha256"]!=sha(PLAN) or lk["post_execution_code_ref"]!=seal["execution_code_ref"] or
            lk["evaluation_code_sha256"]!=sha(Path(__file__)) or lk["source_diagnostics_sha256"]!=sha(SUMMARY) or
            lk["threshold"]!=.5 or lk["metrics"]!=list(METRICS) or
            [x["run_id"] for x in lk["rows"]]!=[j["id"] for j in plan["jobs"]]
            or any(sha(CODE/k)!=v for k,v in lk["scoring_dependencies"].items())):
        raise ValueError("Locked target provenance drift")
    row=next(x for x in lk["rows"] if x["run_id"]==job["id"])
    ident,m,reuse=verify_best(plan,job)
    if (any(row.get(k)!=v for k,v in ident.items()) or row["configuration"]!=job["cfg"] or row["threshold"]!=.5
            or sha(REPORT/job["id"]/"source_extraction.json")!=row["source_extraction_sha256"]):
        raise ValueError("Target row checkpoint/source evidence drift")
    return row,ident,m,reuse


def audit_target_rows(predictions,plan,job):
    from cirm_attempts.assets import split_directory
    cfg=job["cfg"]
    split=split_directory(ROOT,cfg)
    info=plan["inputs"][cfg["dataset"]]["split"]
    id_path=split/"target_test.ids"
    if sha(id_path)!=info["target_test.ids"]:
        raise ValueError("Target ID checksum changed")
    ids=[r["sample_id"] for r in predictions]
    expected=set(id_path.read_text(encoding="utf-8-sig").splitlines())
    if (len(ids)!=len(set(ids)) or set(ids)!=expected or
            any(r["domain"]!=cfg["target_domain"] for r in predictions)):
        raise RuntimeError("Target predictions differ from locked fold IDs")
    return metric_record(predictions)


def target(plan,job,guard):
    from cirm_attempts.assets import split_directory
    rid,rd=job["id"],REPORT/job["id"]
    with guard.cpu_audit():
        row,ident,manifest,reuse=target_row(plan,job)
    target_path=rd/"predictions_target_test.jsonl"
    result_path=rd/"target_result.json"
    claim_path=rd/"target_evaluation_claim.json"
    locksha=sha(LOCK)
    if result_path.exists():
        old=read_json(result_path)
        if (old["target_lock_sha256"]!=locksha or old["best_sha256"]!=ident["best_sha256"] or
                old["predictions_sha256"]!=sha(target_path) or old["threshold"]!=.5 or old["run_id"]!=rid):
            raise RuntimeError("Existing target result has an incompatible identity")
        return
    claim={"run_id":rid,"best_sha256":ident["best_sha256"],"target_lock_sha256":locksha,"attempts":[]}
    if claim_path.exists():
        prev=read_json(claim_path)
        if any(prev[k]!=claim[k] for k in ("run_id","best_sha256","target_lock_sha256")):
            raise RuntimeError("Prior target claim identity mismatch")
        claim=prev
        if not target_path.is_file() and not (claim["attempts"] and claim["attempts"][-1]["status"]=="technical_failure_no_predictions"):
            raise RuntimeError("Prior evaluation claim requires reconciliation before re-forwarding")
    elif target_path.exists():
        raise RuntimeError("Unclaimed target predictions")
    attempt=dict(at=now(),status="claimed",action="audit_persisted_predictions" if target_path.exists() else row["prediction_source"])
    claim["attempts"].append(attempt)
    write_json(claim_path,claim)
    try:
        guard.check()
        if reuse:
            # The archived predictions and scores are opened only after verifying
            # the all-eight source gate. Reuse NEVER performs a new target forward.
            oldrd=Path(ident["source_report_dir"])
            oldpred=oldrd/"predictions_target_test.jsonl"
            oldresult=oldrd/"target_result.json"
            if sha(oldpred)!=row["prediction_source_sha256"] or sha(oldresult)!=row["historical_result_sha256"]:
                raise ValueError("Frozen old D predictions or target result checksum mismatch")
            cached=read_json(oldresult)
            if cached["best_sha256"]!=ident["best_sha256"] or cached["run_id"]!=ident["training_run_id"] or cached["threshold"]!=.5:
                raise ValueError("Historical target evaluation identity mismatch")
            if not target_path.exists():
                guard.check(extra=oldpred.stat().st_size+2**20)
                tmp=target_path.with_suffix(".jsonl.tmp")
                tmp.write_bytes(oldpred.read_bytes())
                os.replace(tmp,target_path)
            if sha(target_path)!=row["prediction_source_sha256"]:
                raise ValueError("Reused artifact differs byte-for-byte from frozen historical predictions")
        elif not target_path.exists():
            with guard.cpu_audit():
                folder=split_directory(ROOT,job["cfg"])
                expected=plan["inputs"][job["cfg"]["dataset"]]["split"]["target_test.jsonl"]
                if sha(folder/"target_test.jsonl")!=expected:
                    raise ValueError("Target data checksum differs from contract")
                model,actual,_,_=load_best(plan,job,torch.device("cuda:0"))
                data=Split(ROOT,job["cfg"],"target_test",model.encoder,allow_target=True)
                if any(r["domain"]!=job["cfg"]["target_domain"] for r in data.records):
                    raise ValueError("Unexpected domain in target split")
            guard.check()
            pred=[]
            with torch.no_grad():
                for pos in range(0,len(data.records),16):
                    guard.check()
                    indices=list(range(pos,min(pos+16,len(data.records))))
                    docs,_,_=data.batch(indices,torch.device("cuda:0"),model.encoder)
                    values=model.output(docs).logits.float().cpu().tolist()
                    for idx,v in zip(indices,values,strict=True):
                        r=data.records[idx]
                        pred.append(dict(sample_id=r["sample_id"],domain=r["domain"],label=r["class_id"],logit=v,
                                         p_fake=float(torch.tensor(v).sigmoid()),prediction=int(v>=0),body_tokens=len(data.ids[idx])))
            with guard.cpu_audit():
                audit_target_rows(pred,plan,job)
                guard.check(extra=len(pred)*1024+2**20)
                jsonl(target_path,pred)
        with guard.cpu_audit():
            pred=json_rows(target_path)
            measures=audit_target_rows(pred,plan,job)
            if reuse and any(measures[k]!=cached["target_metrics"][k] and (measures[k] is None or cached["target_metrics"][k] is None or
                             not math.isclose(measures[k],cached["target_metrics"][k],rel_tol=1e-7,abs_tol=1e-8))
                             for k in METRICS if k!="confusion_matrix"):
                raise ValueError("Recomputed old R1 metrics differ from the frozen original")
            result={**ident,"threshold":.5,"target_lock_sha256":locksha,"prediction_source":row["prediction_source"],
                    "predictions_path":str(target_path),"predictions_sha256":sha(target_path),"target_metrics":measures,
                    "historical_result_sha256":row["historical_result_sha256"],"finished_at":now(),"valid":True}
            write_json(result_path,result)
            attempt.update(status="completed",ended_at=now(),predictions_sha256=result["predictions_sha256"])
            write_json(claim_path,claim)
            print(rid,row["prediction_source"],"target predictions sealed",len(pred),flush=True)
    except Exception as exc:
        attempt.update(status="technical_failure_with_predictions" if target_path.exists() else "technical_failure_no_predictions",
                       error=repr(exc),ended_at=now())
        write_json(claim_path,claim)
        raise


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("source","lock","target"))
    ap.add_argument("--run-id")
    args=ap.parse_args()
    from .guard import PhaseGuard
    from .verify import verify_seal
    guard=PhaseGuard()
    guard.check()
    with guard.cpu_audit():
        verify_seal()
        plan=context()
    if args.action=="lock":
        if args.run_id is not None:
            ap.error("lock covers all eight rows")
        lock_target(plan,guard)
        return
    job=next((j for j in plan["jobs"] if j["id"]==args.run_id),None)
    if not job:
        ap.error("A fixed matrix run ID is required")
    if (args.action=="source" or job["action"]!="reuse") and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Sealed postprocessing needs a BF16-capable device")
    (source if args.action=="source" else target)(plan,job,guard)


if __name__=="__main__":
    main()
