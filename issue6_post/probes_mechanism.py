"""Frozen-source diagnostics. Inputs are FP32 best caches; no model fitting."""
import hashlib
import itertools

import numpy as np
import torch

from cirm_attempts.diagnostics import expert_diagnostics
from cirm_attempts.issue6_methods import ALPHAS


def kernel_rows(cache,split):
    y,d=cache["y"],cache["d"]
    if split=="source_train":
        return np.arange(len(y))
    ids=cache["sample_id"]
    def sort_key(i):
        return hashlib.sha256(("2021|mmd-diagnostic|"+str(ids[i])).encode()).digest(),str(ids[i])
    return np.array([i for domain in sorted(set(d.tolist())) for label in (0,1)
                     for i in sorted(np.flatnonzero((d==domain)&(y==label)),key=sort_key)[:128]],dtype=int)


def dispersion(x,y):
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite source representation")
    def stats(values):
        if len(values)==0:
            return None
        norm=np.linalg.norm(values,axis=1)
        return dict(n=len(values),norm_mean=float(norm.mean()),norm_median=float(np.median(norm)),
                    variance_per_coordinate_mean=float(values.var(axis=0,ddof=0).mean()))
    classes={str(label):stats(x[y==label]) for label in (0,1)}
    center=float(np.linalg.norm(x[y==0].mean(0)-x[y==1].mean(0))) if all(classes.values()) else None
    return dict(pooled=stats(x),within_class=classes,class_center_distance_l2=center)


def kernel_summary(values,y,d,q,nd):
    """Exact off-diagonal median and biased MMD, FP32 blocks of <=256²."""
    if not np.isfinite(q) or q<=1e-12 or not np.isfinite(values).all():
        raise FloatingPointError("Invalid source kernel inputs")
    x=torch.from_numpy(np.ascontiguousarray(values,dtype=np.float32))
    membership=torch.nn.functional.one_hot(torch.as_tensor(y*nd+d,dtype=torch.int64),2*nd).float()
    sums=torch.zeros((2*nd,2*nd),dtype=torch.float32)
    positives=[]
    low=np.zeros(6,dtype=np.int64)
    high=low.copy()
    n_pairs=0
    width=torch.tensor(ALPHAS,dtype=torch.float32)[:,None,None]
    for i in range(0,len(x),256):
        a=x[i:i+256]
        ma=membership[i:i+256]
        for j in range(i,len(x),256):
            b=x[j:j+256]
            mb=membership[j:j+256]
            ds=torch.cdist(a,b,p=2,compute_mode="donot_use_mm_for_euclid_dist").square_()
            if not torch.isfinite(ds).all():
                raise FloatingPointError("Nonfinite pair distance in source subset")
            bands=torch.exp((-0.5/q)*ds.unsqueeze(0)/width)
            kernel=bands.mean(0)
            block=ma.T@kernel@mb
            sums+=block
            if i!=j:
                sums+=block.T
                flat=ds.flatten()
                selected=torch.cat([bands,kernel.unsqueeze(0)]).flatten(1)
            else:
                ii,jj=torch.triu_indices(len(a),len(b),offset=1)
                flat=ds[ii,jj]
                selected=torch.cat([bands,kernel.unsqueeze(0)])[:,ii,jj]
            positives.append(flat[flat>0].numpy())
            n_pairs+=len(flat)
            low+=(selected<1e-4).sum(1).numpy()
            high+=(selected>.9999).sum(1).numpy()
    pos=np.concatenate(positives)
    med=float(np.median(pos)) if len(pos) else 0.
    ratio=med/q
    counts=membership.sum(0).numpy().astype(int)
    group_means=sums.numpy()/np.maximum(1,counts).astype("float32")[:,None]/np.maximum(1,counts).astype("float32")[None,:]
    classes={}
    for label in (0,1):
        pairs=[]
        for a,b in itertools.combinations(range(nd),2):
            u,v=label*nd+a,label*nd+b
            if min(counts[u],counts[v])<2:
                continue
            raw=float(group_means[u,u]+group_means[v,v]-2*group_means[u,v])
            if not np.isfinite(raw) or raw < -1e-6:
                raise FloatingPointError(f"Invalid source subset raw MMD {label}/{a}/{b} = {raw}")
            pairs.append(dict(domains=[a,b],positions=[int(counts[u]),int(counts[v])],raw=raw,mmd=max(0.,raw)))
        classes[str(label)]=dict(pairs=pairs,mean=float(np.mean([p["mmd"] for p in pairs])) if pairs else None)
    means=[v["mean"] for v in classes.values() if v["mean"] is not None]
    diagnostics={}
    for i,name in enumerate([str(a) for a in ALPHAS]+["five_kernel_mean"]):
        diagnostics[name]=dict(low_fraction=float(low[i]/n_pairs) if n_pairs else None,
                               high_fraction=float(high[i]/n_pairs) if n_pairs else None,
                               extreme_fraction=float((low[i]+high[i])/n_pairs) if n_pairs else None)
    return dict(q=q,positive_offdiagonal_median_sqdist=med,positive_pairs=len(pos),pairs=n_pairs,
                zero_pairs=n_pairs-len(pos),scale_ratio=ratio,constant_representation=len(pos)==0,
                scale_drift=ratio<1e-3 or ratio>1e3,extremes=diagnostics,
                saturation_warning=bool(n_pairs and (low[-1]+high[-1])/n_pairs>.95),
                conditional_mmd=float(np.mean(means)) if means else None,classes=classes)


def route_stats(gates):
    if not len(gates):
        return None
    return dict(n=len(gates),mean_gate=gates.mean(0).tolist(),
                top1_fraction=(np.bincount(gates.argmax(1),minlength=5)/len(gates)).tolist(),
                mean_entropy=float(-(gates*np.log(np.maximum(gates,1e-30))).sum(1).mean()))


def diagnose(caches,protocol,q,nd):
    torch.set_num_threads(4)
    result=dict(representation_stats={},kernel={},kernel_sample_ids={})
    for split,cache in caches.items():
        y,d=cache["y"],cache["d"]
        rows=kernel_rows(cache,split)
        result["kernel_sample_ids"][split]=cache["sample_id"][rows].tolist()
        result["representation_stats"][split]={r:dispersion(cache[r],y) for r in protocol["representations_order"]}
        result["kernel"][split]={r:kernel_summary(cache[r][rows],y[rows],d[rows],q[r],nd)
                                 for r in protocol["core_representations"]}
    val=caches["source_val"]
    if "expert_logits" not in val:
        val["expert_logits"]=np.column_stack([val[f"expert_logit_{i}"].reshape(-1) for i in range(5)])
    interventions,pairs,_=expert_diagnostics(val)
    for row in interventions:
        corr=row.get("logit_correlation")
        if corr is not None and not np.isfinite(corr):
            row["logit_correlation"]=None
    # The legacy report treats near-constant scores as constant. For the frozen
    # Issue 6 pair metric use an exact constant check on the cached values.
    for pair in pairs:
        a,b=val["expert_logits"][:,pair["expert_i"]],val["expert_logits"][:,pair["expert_j"]]
        pair["logit_correlation"]=float(np.corrcoef(a,b)[0,1]) if np.ptp(a) and np.ptp(b) else None
    result["expert_interventions"]=interventions
    result["expert_pairs"]=pairs
    g,y,d=val["g"],val["y"],val["d"]
    result["router"]=dict(all=route_stats(g),by_domain_label={
        f"{domain}:{label}":route_stats(g[(d==domain)&(y==label)]) for domain in range(nd) for label in (0,1)})
    return result
