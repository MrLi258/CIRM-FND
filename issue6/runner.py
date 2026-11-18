"""Issue 6 source-only smoke, training worker and finite serial queue."""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import re
import secrets
import subprocess
import sys
import time
import traceback
from pathlib import Path

# Offline flags precede all torch / Hugging Face imports in the executable.
for _key, _value in {"HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1",
                      "WANDB_MODE":"offline", "WANDB_DISABLED":"true",
                      "HF_HUB_DISABLE_TELEMETRY":"1", "TOKENIZERS_PARALLELISM":"false",
                      "PYTHONDONTWRITEBYTECODE":"1"}.items():
    os.environ[_key] = _value

import numpy as np
import torch
from torch import nn

from cirm_attempts.assets import Split, bind_archive, digest, jsonl, now, read_json, sha, verify_inputs
from cirm_attempts.runner import (_subset, apply_budgets, evaluate, fixed_smoke_indices,
                                  optimizer, restore_rng, rng_state, rng_summary, seed_all)
from .resources import (BudgetStop, Guard, Ledger, Roots, Storage, append, ownership, process_identity)

from .recovery_identity import recovery_runtime, reviewed_io_eligible, verified_sources
from .status_io import write_json

DATASETS = (("weibo21","disasters"), ("en3","covid"))
CELLS = ("R0","R1","R2","R3")
VARIANTS = ("cirm_dual_noalign_v1","cirm_dual_cond_v1","cirm_dual_cmmd_c_v1","cirm_dual_cmmd_cez_v1")


def checked_plan(roots, formal):
    path = roots.reports / "run_plan.json"
    plan = read_json(path)
    if formal:
        if sha(path) != os.environ.get("CIRM_ISSUE6_PLAN_SHA256") or plan["status"] != "locked":
            raise RuntimeError("Formal queue requires launcher-bound, immutable locked plan SHA256")
        if not re.fullmatch("[0-9a-f]{40}", plan["execution_code_ref"]):
            raise ValueError("Missing full execution commit")
    if plan["attempt_id"] != "issue-6" or plan["task_revision"] != 1:
        raise ValueError("Wrong attempt/revision")
    if {k:Path(v).resolve() for k,v in plan["roots"].items()} != vars(roots):
        raise RuntimeError("Isolated root binding differs from plan")
    expected = [f"issue-6_{dataset}_{target}_{cell}_s2021_r01" for dataset,target in DATASETS for cell in CELLS]
    if [job["id"] for job in plan["jobs"]] != expected:
        raise ValueError("Fixed eight-row matrix/order changed")
    for dataset,target in DATASETS:
        jobs = [job for job in plan["jobs"] if job["cfg"]["dataset"] == dataset]
        if len(jobs) != 4:
            raise ValueError("Missing fold")
        fold = jobs[0]["cfg"]
        for cell, variant, job in zip(CELLS, VARIANTS, jobs, strict=True):
            cfg = job["cfg"]
            config_file = roots.code / job["config_path"]
            if sha(config_file) != job["config_sha256"] or read_json(config_file) != cfg:
                raise RuntimeError(f"Resolved config drift in {job['id']}")
            fixed = dict(run_id=job["id"], cell=cell, variant_id=variant, dataset=dataset, target_domain=target,
                         seed=2021, split_seed=2021, max_epochs=20, patience=5, threshold=.5, encoder_lr=2e-5,
                         lr=3e-4, weight_decay=.01, clip=1, full_text=True, encoder_trainable=True,
                         counterfactual=False, encoder_dtype="bfloat16", downstream_dtype="float32")
            if any(cfg[k] != v for k,v in fixed.items()):
                raise ValueError(f"Frozen scientific config changed: {job['id']}")
            if any(cfg[k] != fold[k] for k in ("batch_size","encoder_token_budget","downstream_token_budget")):
                raise ValueError("Within-fold recipe mismatch")
            if cfg["batch_size"] not in (32,64,128,256):
                raise ValueError("Unapproved logical batch")
            action = job["action"]
            if action not in ("train","reuse") or action == "reuse" and cell not in ("R0","R1"):
                raise ValueError("Invalid run disposition")
        verify_inputs(roots, fold, plan["inputs"][dataset])
        init, schedule = plan["initialization"][dataset], plan["sampling"][dataset]
        if sha(init["path"]) != init["file_sha256"] or sha(schedule["path"]) != schedule["sha256"]:
            raise RuntimeError("Initialization or source sampling schedule drift")
        qs = bandwidths(plan,dataset)
        if set(qs) != {"c","e_all","z"} or not all(math.isfinite(x) and x > 1e-12 for x in qs.values()):
            raise ValueError("Invalid frozen MMD scales")
    locked = dict(plan.get("locked_files", {}))
    for filename, checksum in locked.items():
        if sha(roots.code / filename) != checksum:
            raise RuntimeError(f"Locked asset or code drift {filename}")
    verified_sources(roots, plan, recovery_runtime(roots, plan))
    return plan


def bandwidths(plan,dataset):
    return plan["calibration"][dataset]["q"] if "calibration" in plan else plan["q"][dataset]


def recipe(job):
    return {k:job["cfg"][k] for k in ("encoder_token_budget","downstream_token_budget")}


def fallback_recipe(job):
    value = job.get("oom_budgets")
    if value is None:
        return None
    primary = recipe(job)
    if set(value) != set(primary) or value == primary or any(
            value[k] not in (v,max(1,v//2)) for k,v in primary.items()):
        raise ValueError("OOM recovery may only use a verified halving of execution token budgets")
    return value


class Model(nn.Module):
    def __init__(self, roots, plan, job):
        super().__init__()
        from cirm_attempts.issue6_methods import load_head
        from finetune_fulltext.encoding import OnlineEncoder
        cfg = job["cfg"]
        dataset = cfg["dataset"]
        init = torch.load(plan["initialization"][dataset]["path"], map_location="cpu",weights_only=False)
        self.head = load_head(cfg["cell"],cfg["num_domains"],initialization=init)
        self.encoder = OnlineEncoder(roots.asset / plan["inputs"][dataset]["encoder"]["path"],
                                     dtype="bfloat16",token_budget=cfg["encoder_token_budget"])
        self.downstream_token_budget = cfg["downstream_token_budget"]

    def output(self, docs):
        from cirm_attempts.adapter import forward_documents
        return forward_documents(self.head, docs, token_budget=self.downstream_token_budget)


def update(model,data,indices,device,opt,scale,q,*,epoch_end=False,audit=False):
    """One loss and one optimizer step on the fully restored logical batch."""
    from cirm_attempts.issue6_methods import objective
    if data.part != "source_train":
        raise ValueError("Only source_train records may enter optimizer updates")
    model.train()
    opt.zero_grad(set_to_none=True)
    audit_result, reference = None, None
    if audit:
        from cirm_attempts.issue6_methods import replay_gradient_audit
        audit_ids = [data.records[i]["sample_id"] for i in indices]
        def forward_parts():
            audit_docs, audit_y, audit_d = data.batch(indices,device,model.encoder)
            audit_output = model.output(audit_docs)
            _, components, _ = objective(model.head,audit_output,audit_y,audit_d,audit_ids,scale,q,epoch_end=epoch_end)
            return audit_output, components
        audit_result, reference = replay_gradient_audit(model,forward_parts)
    docs,y,d = data.batch(indices,device,model.encoder)
    sample_ids = [data.records[i]["sample_id"] for i in indices]
    output = model.output(docs)
    loss, parts, counts = objective(model.head,output,y,d,sample_ids,scale,q,epoch_end=epoch_end)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training objective")
    numerical = None
    if audit:
        from cirm_attempts.issue6_methods import compare_audit_forward, smoke_equivalence
        compare_audit_forward(output,parts,reference)
        numerical = smoke_equivalence(model,docs,output,parts,y,d,sample_ids,q)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return {**{k:float(v.detach()) for k,v in parts.items()}, "loss":float(loss.detach()),
            "gradient_norm":float(norm), "groups":counts, "gradient_audit":audit_result, "equivalence":numerical,
            "samples":len(indices), "unique_ids":len(set(sample_ids)), "tokens":sum(len(data.ids[i]) for i in indices),
            "model_tokens":sum(docs.lengths), "longest":max(docs.lengths)}


def subset_val(validation):
    # Select from every expected source domain. Use the same rows before and
    # after checkpoint reload, in the ordinary blocked validation code path.
    groups = {}
    for i,row in enumerate(validation.records):
        groups.setdefault((row["domain"],row["class_id"]),[]).append(i)
    return _subset(validation,[i for key in sorted(groups) for i in groups[key][:2]])


def smoke(roots, plan, job, guard, device):
    rd = roots.reports / job["id"]
    path = rd / "smoke.json"
    state = read_json(path) if path.exists() else {"optimizer_steps_reserved":0,"attempts":[]}
    identity = smoke_identity(job,plan)
    if state.get("passed") and state.get("identity") == identity:
        return
    state.update(passed=False,identity=identity,started_at=now(),worker=process_identity())
    hist = {"at":now(),"status":"running","identity":identity}
    state["attempts"].append(hist)
    write_json(path,state)
    start = time.monotonic()
    folder = roots.run / "smoke" / job["id"]
    try:
        cfg = job["cfg"]
        seed_all(cuda=True)
        model = Model(roots,plan,job).to(device)
        opt = optimizer(model,cfg)
        train = Split(roots,cfg,"source_train",model.encoder)
        validation = subset_val(Split(roots,cfg,"source_val",model.encoder))
        indices = fixed_smoke_indices(train,model.encoder)
        chosen = set(indices)
        indices += [i for i in range(len(train.records)) if i not in chosen][:cfg["batch_size"]-len(indices)]
        if len(indices) != cfg["batch_size"]:
            raise ValueError("Incomplete smoke batch")
        seed_all(cuda=True)
        state.update(sample_ids=[train.records[i]["sample_id"] for i in indices],
                     val_ids=[r["sample_id"] for r in validation.records],training_rng=rng_summary())
        steps = [(0.,recipe(job)),(1.,recipe(job))]
        if fallback_recipe(job):
            steps.append((1.,fallback_recipe(job)))
        for scale,budgets in steps:
            guard.check()
            if state["optimizer_steps_reserved"] >= 20:
                raise BudgetStop("Cumulative real smoke step cap")
            state["optimizer_steps_reserved"] += 1
            write_json(path,state)
            apply_budgets(model,budgets)
            stat = update(model,train,indices,device,opt,scale,bandwidths(plan,cfg["dataset"]),
                          epoch_end=True,audit=scale == 1. and budgets == recipe(job))
            if (len(indices) != cfg["batch_size"] or max(len(train.ids[i]) for i in indices) <= model.encoder.capacity
                    or min(stat["groups"]["valid_pair_count"]) < 1 or stat["gradient_norm"] <= 0
                    or not all(math.isfinite(stat[k]) for k in ("loss","gradient_norm","cls","domain_specific"))):
                raise RuntimeError("Real full-window, effective-pair, finite gradient smoke failed")
            if stat["gradient_audit"]:
                audit_norms = stat["gradient_audit"]
                if not all(math.isfinite(v) for values in audit_norms.values() for v in values.values() if v is not None):
                    raise FloatingPointError("Nonfinite smoke gradient diagnostic")
                if not all(audit_norms["cls"].get(k,0) > 0 for k in ("encoder_last","content_mapping","classifier")):
                    raise RuntimeError("Smoke BCE disconnected from expected classifier/encoder path")
            append(rd / "smoke_steps.jsonl",dict(step=state["optimizer_steps_reserved"],scale=scale,recipe=budgets,**stat))
        apply_budgets(model,recipe(job))
        t0 = time.monotonic()
        metrics,pred = evaluate(model,validation,device,guard.check)
        state.update(validation_seconds=time.monotonic()-t0, validation_samples=len(pred))
        save_start = time.monotonic()
        payload = {"identity":identity, "model":model.state_dict(), "source_predictions":pred}
        guard.check()
        state["best_bytes"] = guard.storage.checkpoint(folder/"best.pt",dict(payload,checkpoint_role="best"),"best")
        last = dict(payload,checkpoint_role="last",optimizer=opt.state_dict(),rng=rng_state(),step=len(steps),
                    epoch=0,stale=0,best_step=0,sampler_cursor=len(steps),budget_deadline=guard.deadline)
        guard.check()
        state["last_bytes"] = guard.storage.checkpoint(folder/"last.pt",last,"last")
        state["checkpoint_save_seconds"] = time.monotonic()-save_start
        del last,payload,opt
        for role in ("best","last"):
            guard.check()
            ckpt = torch.load(folder/f"{role}.pt",map_location="cpu",weights_only=False)
            if ckpt["checkpoint_role"] != role or ckpt["identity"] != identity:
                raise ValueError("Smoke checkpoint identity changed")
            model.load_state_dict(ckpt["model"],strict=True)
            if role == "last":
                recovered = optimizer(model,cfg)
                recovered.load_state_dict(ckpt["optimizer"])
                restore_rng(ckpt["rng"])
                if len(recovered.state) == 0 or ckpt["sampler_cursor"] != len(steps):
                    raise RuntimeError("Smoke last did not restore AdamW or sampler")
                del recovered
            del ckpt
            reloaded,pred2 = evaluate(model,validation,device,guard.check)
            max_delta = verify_predictions(pred,pred2)
            state[role+"_reload"] = {"max_abs_delta":max_delta,"sha256":sha(folder/f"{role}.pt"),
                                     "metrics":reloaded}
        state.update(passed=True,verified_oom_budgets=fallback_recipe(job),source_validation=metrics,
                     elapsed_seconds=time.monotonic()-start,initialization_reused_for_formal=False)
        hist.update(status="passed",at_end=now())
    except BaseException as exc:
        hist.update(status="failed",error=repr(exc),at_end=now())
        raise
    finally:
        write_json(path,state)
        # Disposable smoke files belong exclusively to this attempt; no formal
        # or historical checkpoint can have this destination.
        for role in ("best","last"):
            p=folder/f"{role}.pt"
            if p.exists():
                p.unlink()


def verify_predictions(a,b):
    if not a or [r["sample_id"] for r in a] != [r["sample_id"] for r in b]:
        raise ValueError("Source verification sample identity changed")
    delta = float(np.max(np.abs([r["logit"]-s["logit"] for r,s in zip(a,b,strict=True)])))
    if not math.isfinite(delta) or delta > 1e-5:
        raise RuntimeError(f"Best source prediction reload discrepancy {delta}")
    return delta



def imported_code(roots, model):
    paths = {Path(model.head.actual_module_file).resolve(),Path(__file__).resolve()}
    for mod in list(sys.modules.values()):
        name = getattr(mod,"__file__",None)
        if name and Path(name).is_absolute() and Path(name).is_relative_to(roots.code):
            p = Path(name).resolve()
            if p.suffix == ".py":
                paths.add(p)
    return {p.relative_to(roots.code).as_posix():sha(p) for p in sorted(paths)}


def job_identity(plan,job):
    ds=job["cfg"]["dataset"]
    return dict(attempt_id="issue-6",task_revision=1,run_id=job["id"],variant_id=job["cfg"]["variant_id"],
                execution_code_ref=plan["execution_code_ref"],configuration=job["cfg"],source=plan["source"],
                config_sha256=job["config_sha256"],sampling=plan["sampling"][ds],
                initialization=plan["initialization"][ds],input_identity=plan["inputs"][ds],q=bandwidths(plan,ds),
                plan_sha256=os.environ["CIRM_ISSUE6_PLAN_SHA256"])


def read_checkpoint(path,role,identity):
    ckpt=torch.load(path,map_location="cpu",weights_only=False)
    if ckpt["identity"] != identity or ckpt["checkpoint_role"] != role:
        raise ValueError(f"Checkpoint identity mismatch: {path}")
    return ckpt


def make_best(last):
    return {k:last[k] for k in ("identity","model","step","epoch","validation","source_predictions","execution_budgets",
                               "exposure","retry_id")} | dict(checkpoint_role="best",selected_on="source_val") | (
                       {"operational_runtime": last["operational_runtime"]} if "operational_runtime" in last else {})


def train(roots,plan,job,guard,device,retry_id):
    cfg = job["cfg"]
    rd, output = roots.reports/job["id"], roots.run/job["id"]
    state_path = rd/"run_manifest.json"
    state = read_json(state_path) if state_path.exists() else {"attempts":[]}
    if len(state.get("attempts",[])) != retry_id or retry_id not in (0,1):
        raise ValueError("Formal attempt already consumed; cannot silently restart")
    identity = job_identity(plan,job)
    if retry_id and state["identity"] != identity:
        raise ValueError("Resume source/config identity drift")
    budgets = recipe(job)
    if retry_id and state["attempts"][-1]["status"] == "oom":
        smoke_result=read_json(rd/"smoke.json")
        budgets = fallback_recipe(job)
        if not budgets or smoke_result.get("verified_oom_budgets") != budgets:
            raise ValueError("OOM recovery requires an already verified half-size recipe")
    last_path,best_path=output/"last.pt",output/"best.pt"
    if not retry_id and (best_path.exists() or last_path.exists()):
        raise RuntimeError("Stray prior checkpoint in untouched formal slot")
    attempt={"retry_id":retry_id,"parent_run":job["id"] if retry_id else None,"started_at":now(),
             "worker":process_identity(),"execution_budgets":budgets,"status":"running"}
    runtime = recovery_runtime(roots, plan)
    if runtime:
        attempt["operational_runtime"] = runtime
    state.setdefault("attempts",[]).append(attempt)
    state.update(status="running",run_id=job["id"],attempt_id="issue-6",task_revision=1,
                 identity=identity,actual_roots=roots.as_dict(),attempt_started_at=now(),execution_budgets=budgets)
    write_json(state_path,state)
    try:
        guard.check()
        seed_all(cuda=True)
        model = Model(roots,plan,job).to(device)
        apply_budgets(model,budgets)
        train_data=Split(roots,cfg,"source_train",model.encoder)
        validation=Split(roots,cfg,"source_val",model.encoder)
        if model.encoder.capacity != 510 or model.encoder.dtype != "bfloat16":
            raise ValueError("Encoder full-text/precision configuration changed")
        schedule=plan["sampling"][cfg["dataset"]]
        S=math.ceil(len(train_data.records)/cfg["batch_size"])
        if digest([r["sample_id"] for r in train_data.records]) != schedule["source_train_order_sha256"]:
            raise RuntimeError("Source train ordering drift")
        order=np.load(schedule["path"],allow_pickle=False)
        if order.shape != (20*S,cfg["batch_size"]) or schedule["steps_per_epoch"] != S or order.min()<0 or order.max()>=len(train_data.records):
            raise ValueError("Invalid frozen BalancedSampler schedule")
        opt=optimizer(model,cfg)
        seed_all(cuda=True)
        # Import validation metric implementation before recording execution sources.
        from common.metrics import metrics as _validate_metrics
        from cirm_attempts import adapter
        imports = imported_code(roots,model)
        effective_source = runtime["source"] if runtime else plan["source"]
        unexpected = [k for k, v in imports.items() if effective_source.get(k) != v]
        if unexpected:
            raise RuntimeError("Unregistered runtime source: "+str(unexpected))
        state.update(actual_imports=imports,source_coverage={"source_train":train_data.stats(model.encoder),"source_val":validation.stats(model.encoder)},
                     initial_training_rng=rng_summary(), precision={"encoder":"cuda_bfloat16","head_kernel":"float32",
                     "encoder_dropout":"train_on_eval_off","cudnn_deterministic":torch.backends.cudnn.deterministic,
                     "tf32_cudnn":torch.backends.cudnn.allow_tf32,"tf32_matmul":torch.backends.cuda.matmul.allow_tf32,
                     "attention":model.encoder.encoder.config._attn_implementation})
        step,stale,best_step,best_score=0,0,0,(-1.,float("-inf"))
        exposure={"samples":0,"body_tokens":0,"aux_scale_sum":0.,"active_steps":0,"zero_steps":0}
        streak={}
        if retry_id:
            if last_path.exists():
                saved=read_checkpoint(last_path,"last",identity)
                step,stale,best_step,best_score=saved["step"],saved["stale"],saved["best_step"],tuple(saved["best_score"])
                if step != saved["sampler_cursor"] or step % S or step//S != saved["epoch"] or not 0<step<=len(order):
                    raise ValueError("Invalid epoch/sampler resume cursor")
                model.load_state_dict(saved["model"],strict=True)
                opt.load_state_dict(saved["optimizer"])
                restore_rng(saved["rng"])
                exposure,streak=saved["exposure"],saved["saturation_streak"]
                # last commits the epoch first. A crash between atomic last and best
                # writes can be repaired from this exact committed selected state.
                # A reviewed status-file interruption already has a verified matching
                # best. Preserve its original bytes and provenance across the resume.
                reviewed_best = runtime and retry_id and job["id"] == "issue-6_weibo21_disasters_R1_s2021_r01"
                if best_step == step and not reviewed_best:
                    guard.check()
                    guard.storage.checkpoint(best_path,make_best(saved),"best")
                attempt.update(resumed_from=str(last_path),resume_sha256=sha(last_path),resume_step=step)
                del saved
            elif state.get("formal_success_steps",0) or (rd/"steps.jsonl").exists() or best_path.exists():
                raise RuntimeError("No complete last after confirmed formal updates")
            elif (rd/"inflight.json").exists() and state["attempts"][-2]["status"] != "oom":
                raise RuntimeError("Cannot prove no successful update after interrupted first step")
            else:
                attempt.update(resumed_from="paired_untrained_initialization",resume_step=0)
        attempt["replay_from_step"]=step+1
        attempt["previously_observed_step"]=state.get("formal_success_steps",0)
        state.update(inflight_step=None)
        write_json(state_path,state)
        for index in range(step,len(order)):
            if stale>=5:
                break
            guard.check()
            start=time.monotonic()
            indices=order[index].tolist()
            t=index+1
            scale=min(1.,max(0.,(t-S)/(2*S)))
            epoch_end=t%S==0
            write_json(rd/"inflight.json",dict(status="reserved",step=t,retry_id=retry_id,at=now(),
                                              tokens=sum(len(train_data.ids[i]) for i in indices)))
            stat=update(model,train_data,indices,device,opt,scale,bandwidths(plan,cfg["dataset"]),epoch_end=epoch_end)
            torch.cuda.synchronize(device)
            elapsed=time.monotonic()-start
            guard.longest_step=max(guard.longest_step,elapsed)
            state["formal_success_steps"]=t
            step=t
            exposure["samples"]+=stat["samples"]
            exposure["body_tokens"]+=stat["tokens"]
            exposure["aux_scale_sum"]+=scale
            exposure["active_steps"]+=int(scale>0)
            exposure["zero_steps"]+=int(stat["groups"]["zero_step"])
            record=dict(step=t,epoch=1+index//S,source_split="source_train",retry_id=retry_id,scale=scale,
                        at=now(),seconds=elapsed,**stat)
            append(rd/"steps.jsonl",record)
            write_json(rd/"live.json",record)
            write_json(rd/"inflight.json",dict(status="completed",step=t,retry_id=retry_id,at=now(),tokens=stat["tokens"]))
            if t==1:
                print(f"{job['id']} verified source_train optimizer step {t} loss={stat['loss']:.7g}",flush=True)
            if not epoch_end:
                continue
            for rep,diag in stat["groups"].get("kernel",{}).items():
                streak[rep]=streak.get(rep,0)+1 if diag["saturated"] else 0
            # Space for all future retained bests plus this run's next last is
            # admitted by the queue before this worker; recheck before validation.
            future=guard.storage.last + (guard.storage.best if not best_path.exists() else 0)
            guard.check(future=future)
            metrics,pred=evaluate(model,validation,device,guard.check)
            score=(metrics["domain_macro_f1"],-metrics["bce"])
            if not all(math.isfinite(x) for x in score):
                raise FloatingPointError("Nonfinite source validation")
            improved=score>best_score
            if improved:
                best_score,best_step,stale=score,t,0
            else:
                stale+=1
            save_start=time.monotonic()
            saved={"identity":identity,"checkpoint_role":"last","model":model.state_dict(),
                   "optimizer":opt.state_dict(),"rng":rng_state(),"sampler_cursor":t,"step":t,"epoch":t//S,
                   "stale":stale,"best_score":best_score,"best_step":best_step,"retry_id":retry_id,
                   "exposure":exposure,"saturation_streak":streak,"validation":metrics,
                   "source_predictions":pred if improved else [],"execution_budgets":budgets,
                   "budget_deadline":guard.deadline,"budget_ledger_at_save":read_json(roots.run/"gpu_ledger.json"),
                   "budget_seconds_remaining_at_save":guard.deadline-time.time()}
            guard.check()
            if runtime:
                saved["operational_runtime"] = runtime
            guard.storage.checkpoint(last_path,saved,"last")
            if improved:
                guard.check()
                guard.storage.checkpoint(best_path,make_best(saved),"best")
            guard.save_seconds=max(guard.save_seconds,time.monotonic()-save_start)
            del saved
            state.update(last_complete_step=t,selected_step=best_step,stale_epochs=stale,exposure=exposure,
                         checkpoint_save_seconds=guard.save_seconds)
            append(rd/"epochs.jsonl",dict(step=t,epoch=t//S,retry_id=retry_id,validation=metrics,improved=improved,
                                          stale=stale,exposure=exposure,saturation_streak=streak,
                                          persistent_saturation=[k for k,v in streak.items() if v>=3]))
            write_json(state_path,state)
            print(f"{job['id']} epoch {t//S}/20, source macro-F1={score[0]:.5f}, stale={stale}/5",flush=True)
        guard.check()
        selected=read_checkpoint(best_path,"best",identity)
        if selected["step"] != best_step or selected["selected_on"] != "source_val":
            raise ValueError("Selected best disagrees with final epoch state")
        model.load_state_dict(selected["model"],strict=True)
        apply_budgets(model,selected["execution_budgets"])
        reproduced,pred=evaluate(model,validation,device,guard.check)
        delta=verify_predictions(selected["source_predictions"],pred)
        jsonl(rd/"predictions_source_val.jsonl",pred)
        write_json(rd/"metrics_source_val.json",reproduced)
        state.update(status="completed",completed_at=now(),selected_step=best_step,selected_epoch=selected["epoch"],
                     selected_exposure=selected["exposure"],last_step=step,final_exposure=exposure,
                     reload_max_abs_delta=delta,metrics_source_val=reproduced,
                     best=dict(path=str(best_path),sha256=sha(best_path),status="retained_local",backed_up=False),
                     last=dict(path=str(last_path),sha256=sha(last_path),status="retained_local"))
        attempt.update(status="completed",ended_at=now())
        write_json(state_path,state)
        last_path.unlink()  # Only the completed run's own reload-verified resume file.
        state["last"]["status"]="not_retained"
        write_json(state_path,state)
    except BaseException as exc:
        status = "budget_stopped" if isinstance(exc,BudgetStop) else "failed"
        kind="oom" if isinstance(exc,torch.cuda.OutOfMemoryError) else status
        attempt.update(status=kind,ended_at=now(),error=repr(exc),last_completed_step=state.get("formal_success_steps",0))
        state.update(status=status,error=repr(exc))
        write_json(state_path,state)
        raise



def smoke_identity(job,plan):
    dataset=job["cfg"]["dataset"]
    return digest({"config":job["cfg"],"source":plan["source"],"q":bandwidths(plan,dataset),
                   "init":plan["initialization"][dataset],"fallback":fallback_recipe(job)})


def assert_smoked(roots,plan,job):
    smoke_result=read_json(roots.reports/job["id"]/"smoke.json")
    if (not smoke_result["passed"] or smoke_result["identity"] != smoke_identity(job,plan)
            or len(smoke_result["sample_ids"]) != job["cfg"]["batch_size"]
            or smoke_result.get("optimizer_steps_reserved",21) > 20
            or smoke_result["best_reload"]["max_abs_delta"] > 1e-5
            or smoke_result["last_reload"]["max_abs_delta"] > 1e-5
            or smoke_result.get("verified_oom_budgets") != fallback_recipe(job)):
        raise RuntimeError("Required verified smoke evidence differs from formal recipe")
    return smoke_result


def worker(roots, args):
    state=read_json(roots.run/"queue_state.json")
    active=read_json(roots.run/"gpu_ledger.json")["active"]
    import psutil
    if not active or not args.claim or active["claim"] != args.claim or state["claim"] != args.claim:
        raise RuntimeError("Worker requires the active exclusive queue's claim")
    if not any(p.pid == state["owner"]["pid"] and p.create_time()==state["owner"]["created_unix"]
               for p in psutil.Process().parents()):
        raise RuntimeError("Worker invocation is outside its original queue lineage")
    job_id=state["active_run"]
    if job_id != active["run_id"]:
        raise ValueError("Run identity differs between worker and ledger")
    rd=roots.reports/job_id
    write_json(rd/"worker_identity.json",dict(**process_identity(),at=now(),claim=args.claim,run_id=job_id,
                                             code=str(Path(__file__).resolve()),output=str(roots.run/job_id)))
    plan=checked_plan(roots,args.stage=="train")
    job=next(job for job in plan["jobs"] if job["id"]==job_id)
    if job["action"]!="train" or (roots.reports/"target_evaluation_lock.json").exists():
        raise RuntimeError("Source updates forbidden for reused or target-locked runs")
    installed_environment(roots)
    bind_archive(roots)
    storage=Storage(roots,plan)
    smoke_report=assert_smoked(roots,plan,job) if args.stage=="train" else {}
    guard=Guard(active["deadline"],storage,save_seconds=smoke_report.get("checkpoint_save_seconds",120.))
    try:
        guard.check()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Expected BF16-capable CUDA device")
        device=torch.device("cuda:0")
        if args.stage=="train":
            train(roots,plan,job,guard,device,state["retry_id"])
        else:
            smoke(roots,plan,job,guard,device)
    finally:
        guard.watchdog.cancel()


def queue_line(roots,message):
    text=f"{now()} {message}"
    print(text,flush=True)
    with (roots.run/"queue.log").open("a",encoding="utf-8") as f:
        print(text,file=f)


def stop_child(proc):
    import psutil
    with contextlib.suppress(psutil.NoSuchProcess):
        parent=psutil.Process(proc.pid)
        for child in reversed(parent.children(recursive=True)):
            with contextlib.suppress(psutil.NoSuchProcess):
                child.kill()
        with contextlib.suppress(psutil.NoSuchProcess):
            parent.kill()
    proc.wait(timeout=15)


def appended_progress(path, position):
    """Read only complete newly appended records. Leave a partial final line for the next poll."""
    latest = None
    if path.is_file():
        with path.open("rb") as stream:
            stream.seek(position)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                latest = line
                position += len(line)
    return (json.loads(latest) if latest else None), position


def execute(roots,plan,job,ledger,stage,state,retry_id):
    token=secrets.token_hex(24)
    phase=ledger.claim(stage,job["id"],token)
    state.update(status="running",stage=stage,active_run=job["id"],retry_id=retry_id,claim=token,observed_at=now())
    write_json(roots.run/"queue_state.json",state)
    rd=roots.reports/job["id"]
    rd.mkdir(parents=True,exist_ok=True)
    queue_line(roots,f"{job['id']} {stage} retry={retry_id}")
    cmd=[sys.executable,"-B","-u","-m","issue6.runner","worker","--stage",stage,"--claim",token]
    rc=None
    try:
        with (rd/"worker.log").open("a",encoding="utf-8") as f:
            proc=subprocess.Popen(cmd,cwd=roots.code,stdout=f,stderr=subprocess.STDOUT)
            try:
                state["worker_launcher"]=process_identity(proc.pid)
                write_json(roots.run/"queue_state.json",state)
                # The Windows venv redirector can be the child. Capture the actual
                # interpreter PID separately when the child publishes its identity.
                announced=False
                log_position=0
                while rc is None:
                    left=phase["deadline"]-time.time()
                    if left<=0:
                        raise BudgetStop("GPU stage hard deadline")
                    try:
                        rc=proc.wait(timeout=min(2,left))
                    except subprocess.TimeoutExpired:
                        ident=rd/"worker_identity.json"
                        if not announced and ident.is_file():
                            identity=read_json(ident)
                            if identity["claim"]==token:
                                state["worker"]=identity
                                write_json(roots.run/"queue_state.json",state)
                                announced=True
                        if stage=="train":
                            record, log_position = appended_progress(rd/"steps.jsonl", log_position)
                            if record is not None:
                                epoch=record["epoch"]
                                progress_key=(job["id"],retry_id,epoch)
                                if (record["retry_id"]==retry_id and list(progress_key) != state.get("displayed_epoch")):
                                    queue_line(roots,f"{job['id']} step {record['step']}, epoch {epoch}, loss {record['loss']:.6f}")
                                    state["displayed_epoch"]=list(progress_key)
            finally:
                if proc.poll() is None:
                    stop_child(proc)
    finally:
        ledger.finish(f"exit_{rc}" if rc is not None else "interrupted")
    return rc


def recovery_eligible(roots,job,state,reviewed):
    attempts=state.get("attempts",[])
    if len(attempts)!=1:
        return False
    rd,output=roots.reports/job["id"],roots.run/job["id"]
    kind=attempts[0]["status"]
    if kind=="oom" and not fallback_recipe(job):
        return False
    if kind!="oom" and not (reviewed and kind in ("interrupted","running")):
        return False
    if (output/"last.pt").is_file():
        return True
    inflight=read_json(rd/"inflight.json") if (rd/"inflight.json").is_file() else {}
    if inflight and (kind!="oom" or inflight["status"]!="reserved" or inflight["step"]!=1):
        return False
    return not ((rd/"steps.jsonl").exists() or state.get("formal_success_steps",0) or (output/"best.pt").exists())


def installed_environment(roots):
    from importlib.metadata import version
    info=read_json(roots.reports/"offline_assets.json")
    if (not info.get("passed") or Path(info["python"]).resolve()!=Path(sys.executable).resolve()
            or torch.version.cuda!=info["cuda_build"]
            or any(version(k)!=v for k,v in info["environment"].items())):
        raise RuntimeError("Offline Python/package identity drift")
    from .intake import OFFLINE
    os.environ.update(OFFLINE)


def run_queue(roots,args):
    formal=args.command=="queue"
    stage="train" if formal else "smoke"
    with ownership(roots):
        installed_environment(roots)
        plan=checked_plan(roots,formal)
        from cirm_attempts.resources import external_jobs
        if external_jobs():
            raise RuntimeError("Protected foreign training process present; queue cannot claim device")
        state={"attempt_id":"issue-6","task_revision":1,"owner":process_identity(),"started_at":now(),"stage":stage,
               "status":"starting","plan_sha256":sha(roots.reports/"run_plan.json"),"completed":[]}
        jobs=[j for j in plan["jobs"] if j["action"]=="train"]
        if formal and (roots.run/"TRAINING_COMPLETE").exists():
            if read_json(roots.run/"TRAINING_COMPLETE")["plan_sha256"]!=state["plan_sha256"]:
                raise ValueError("Completion marker belongs to a different plan")
            queue_line(roots,"TRAINING_COMPLETE already recorded")
            return
        stopped=roots.run/"BUDGET_STOPPED"
        failed=roots.run/"FAILED"
        if formal and (stopped.exists() or failed.exists() and not args.resume_reviewed):
            raise RuntimeError("Terminal record exists; inspect it before an explicitly reviewed permissible resume")
        if (roots.reports/"target_evaluation_lock.json").exists():
            raise RuntimeError("Target evaluation locked; later source updates prohibited")
        if formal:
            for job in jobs:
                assert_smoked(roots,plan,job)
        ledger=Ledger(roots,plan["preflight_gpu_seconds"])
        storage=Storage(roots,plan)
        write_json(roots.run/"queue_state.json",state)
        try:
            for pos,job in enumerate(jobs):
                rd=roots.reports/job["id"]
                manifest=rd/"run_manifest.json"
                prior=read_json(manifest) if manifest.exists() else {}
                if formal and prior.get("status")=="completed":
                    if prior.get("identity")!=job_identity(plan,job) or sha(prior["best"]["path"])!=prior["best"]["sha256"]:
                        raise ValueError("Completed run identity changed")
                    state["completed"].append(job["id"])
                    continue
                if not formal and (rd/"smoke.json").exists():
                    sm=read_json(rd/"smoke.json")
                    if sm.get("passed") and sm.get("identity")==smoke_identity(job,plan):
                        continue
                retry=0
                if formal and prior.get("attempts"):
                    reviewed_io = args.resume_reviewed and reviewed_io_eligible(roots, job, prior, plan)
                    if not args.resume_reviewed or not (reviewed_io or recovery_eligible(roots,job,prior,True)):
                        raise RuntimeError("Existing run requires an eligible, reviewed one-time recovery")
                    if reviewed_io:
                        historical = roots.run / "FAILED.retry0"
                        if historical.exists() or sha(failed) != sha(roots.reports/"recovery_r1/before/FAILED.json"):
                            raise RuntimeError("Prior failure marker differs from the reviewed incident")
                        failed.rename(historical)
                    retry=1
                elif formal:
                    write_json(manifest,dict(attempt_id="issue-6",task_revision=1,run_id=job["id"],status="pending",
                                             identity=job_identity(plan,job),attempts=[]))
                # Future retained bests + transient previous/new last + metadata.
                # This is a peak projection, distinct from today's additional .tmp.
                storage=Storage(roots,plan)
                needed=(len(jobs)-pos+1)*storage.best+2*storage.last if formal else storage.best+storage.last
                storage.check(future=needed)
                while True:
                    rc=execute(roots,plan,job,ledger,stage,state,retry)
                    current=read_json(manifest) if formal and manifest.exists() else {}
                    if rc==0:
                        if formal and current.get("status")!="completed":
                            raise RuntimeError("Worker exit 0 without completed manifest")
                        if not formal:
                            assert_smoked(roots,plan,job)
                        break
                    if rc==75 or current.get("status")=="budget_stopped":
                        raise BudgetStop(f"{job['id']} worker budget or storage stop")
                    if formal and rc==42 and retry==0 and recovery_eligible(roots,job,current,False):
                        retry=1
                        continue
                    raise RuntimeError(f"{job['id']} {stage} exit={rc}; inspect {rd/'worker.log'}")
                state["completed"].append(job["id"])
                write_json(roots.run/"queue_state.json",state)
            marker="TRAINING_COMPLETE" if formal else "SMOKE_COMPLETE"
            state.update(status=marker,ended_at=now(),active_run=None,charged_gpu_seconds=ledger.spent())
            write_json(roots.run/marker,state)
            write_json(roots.run/"queue_state.json",state)
            queue_line(roots,marker)
        except BaseException as exc:
            marker="BUDGET_STOPPED" if isinstance(exc,BudgetStop) else "FAILED"
            state.update(status=marker,ended_at=now(),error=repr(exc),charged_gpu_seconds=ledger.spent())
            write_json(roots.run/(marker if formal else "SMOKE_"+marker),state)
            write_json(roots.run/"queue_state.json",state)
            queue_line(roots,f"{marker} {exc}")
            raise


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=("smoke","queue","worker"))
    ap.add_argument("--stage",choices=("smoke","train"))
    ap.add_argument("--claim")
    ap.add_argument("--resume-reviewed",action="store_true",help="User-woken inspected non-OOM/partial recovery only")
    args=ap.parse_args()
    roots=Roots.create()
    if args.command=="worker":
        worker(roots,args)
    else:
        run_queue(roots,args)


if __name__=="__main__":
    try:
        main()
    except BaseException as exc:
        if isinstance(exc,SystemExit):
            raise
        traceback.print_exc()
        raise SystemExit(75 if isinstance(exc,BudgetStop) else 42 if isinstance(exc,torch.cuda.OutOfMemoryError) else 1)
