"""Frozen probe logic on synthetic arrays; no fit, optimizer update or real representation is used."""
import hashlib
import itertools
import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from issue6_post.probes import PLAN, PROTOCOL, PROTOCOL_SHA, register_claim, schedule
from issue6_post.probes_fit import fit, metrics, standardize, tune_update
from issue6_post.probes_mechanism import kernel_rows, kernel_summary


def test_frozen_slots_first_core_and_exclusive_claim(tmp_path):
    assert hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()==PROTOCOL_SHA
    slots=schedule(json.loads(PROTOCOL.read_bytes()),json.loads(PLAN.read_bytes()))
    assert len({x["slot_id"] for x in slots})==480
    assert all(s["representation"] in ("c","e_all","z") for s in slots[:120])
    assert all(s["kind"]=="linear_domain" for s in slots[120:])
    p=tmp_path/"claim.json"
    register_claim(p,{"first":True})
    with pytest.raises(FileExistsError):
        register_claim(p,{"first":False})
    assert json.loads(p.read_bytes())=={"first":True}


def test_fit_only_population_scaling_strict_best_and_independent_patience():
    x=np.array([[1.,1.],[1.,3.]])
    fit,tune,val=standardize(x,np.array([[4.,5.]]),np.array([[7.,0.]]),np.float64)
    np.testing.assert_allclose(fit,[[0,-1],[0,1]])
    np.testing.assert_allclose(tune,[[3,3]])
    np.testing.assert_allclose(val,[[6,-2]])
    saved=(float("inf"),0,float("inf"),0)
    for i,value in enumerate([1.,.99995,.99995,.99989],start=1):
        saved=tune_update(value,i,*saved)
        expected=[(1.,1,1.,0),(.99995,2,1.,1),(.99995,2,1.,2),(.99989,4,.99989,0)][i-1]
        assert saved==expected


def test_missing_groups_and_continuous_task_auc_without_running_fit():
    train={"y":np.array([0,0,1]),"d":np.array([0,0,1]),"role":np.array(["probe_fit","probe_tune","probe_fit"])}
    val={"y":np.array([0,1]),"d":np.array([0,1])}
    s=dict(kind="linear_domain",representation="c",condition="y0",num_domains=2)
    assert fit(s,train,val,None,0.)["status"]=="unavailable"
    y=np.array([0,1,0,1]); p=np.array([.55,.7,.65,.6])
    got=metrics(y,p>=.5,[0,1],p)
    assert got["auroc"]==pytest.approx(roc_auc_score(y,p)) and got["auroc"] != .5


def test_blockwise_biased_conditional_mmd_positive_median_and_sampling():
    rng=np.random.default_rng(2021)
    x=rng.normal(size=(270,3)).astype("float32")
    x[1]=x[0]
    y=np.repeat([0,1],135)
    d=np.resize([0,1,2],len(x))
    stats=kernel_summary(x,y,d,2.,3)
    a=x.astype("float64")
    dist=((a[:,None,:]-a[None,:,:])**2).sum(2)
    upper=dist[np.triu_indices(len(x),k=1)]
    kval=np.mean([np.exp(-dist/(2*k*2.)) for k in (.25,.5,1,2,4)],axis=0)
    classes=[]
    for label in (0,1):
        pairs=[]
        for da,db in itertools.combinations(range(3),2):
            ia,ib=np.flatnonzero((y==label)&(d==da)),np.flatnonzero((y==label)&(d==db))
            pairs.append(kval[np.ix_(ia,ia)].mean()+kval[np.ix_(ib,ib)].mean()-2*kval[np.ix_(ia,ib)].mean())
        classes.append(np.mean(pairs))
    assert stats["conditional_mmd"]==pytest.approx(np.mean(classes),abs=1e-5)
    assert stats["zero_pairs"]==1
    assert stats["positive_offdiagonal_median_sqdist"]==pytest.approx(np.median(upper[upper>0]),rel=1e-5)
    cache=dict(y=np.zeros(200,int),d=np.zeros(200,int),sample_id=np.array([f"id{i}" for i in range(200)]))
    assert len(kernel_rows(cache,"source_train"))==200
    ids=cache["sample_id"][kernel_rows(cache,"source_val")].tolist()
    assert ids==sorted(cache["sample_id"],key=lambda sid:hashlib.sha256(("2021|mmd-diagnostic|"+sid).encode()).digest())[:128]
