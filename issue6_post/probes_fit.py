"""One bounded CPU probe fit. Inputs are the two verified source representation caches."""
import copy
import math
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from cirm_attempts.assets import write_json


def masks(cache, condition, role=None):
    take = np.ones(len(cache["y"]), dtype=bool) if role is None else cache["role"] == role
    if condition != "all":
        take &= cache["y"] == int(condition[1])
    return take


def standardize(fit, tune, val, dtype):
    fit = np.ascontiguousarray(fit, dtype=dtype)
    if not all(np.isfinite(x).all() for x in (fit,tune,val)):
        raise ValueError("Nonfinite source representations")
    mean, std = fit.mean(0), fit.std(0, ddof=0)
    std[std<1e-12] = 1
    return tuple(np.ascontiguousarray((a.astype(dtype, copy=False)-mean)/std) for a in (fit,tune,val))


def metrics(target, predicted, classes, score=None):
    if score is not None:
        return dict(macro_f1=float(f1_score(target,predicted,labels=[0,1],average="macro",zero_division=0)),
                    auroc=float(roc_auc_score(target,score)),accuracy=float(accuracy_score(target,predicted)),
                    threshold=.5,n=len(target))
    recalls=[float(np.mean(predicted[target==c]==c)) for c in classes]
    return dict(balanced_accuracy=float(np.mean(recalls)),domain_recall=dict(zip(map(str,classes),recalls)),
                expected_domains=len(classes),chance=1/len(classes),n=len(target))


def tune_update(tune,epoch,best,best_epoch,reference,stale):
    if tune < best:
        best,best_epoch=tune,epoch
    if reference-tune >= 1e-4:
        reference,stale=tune,0
    else:
        stale+=1
    return best,best_epoch,reference,stale


def mlp(x,y,xt,yt,xv,classes,curve_file,deadline):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2021)
    model=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,len(classes)))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=1e-4)
    x,xt,xv=map(torch.from_numpy,(x,xt,xv))
    y,yt=map(torch.from_numpy,(y,yt))
    generator=torch.Generator().manual_seed(2021)
    best_state=None
    best_epoch,stale=0,0
    best,reference=float("inf"),float("inf")
    history=[]
    stop="epoch_limit"
    for epoch in range(1,201):
        # Leave time within the claimed slot to restore best and save predictions.
        if time.time() >= deadline-1.5:
            stop="time_limit"
            break
        model.train()
        shuffled=torch.randperm(len(x),generator=generator)
        train_loss=0.
        for ix in shuffled.split(64):
            if time.time() >= deadline-1.5:
                stop="time_limit"
                break
            optimizer.zero_grad(set_to_none=True)
            ce=F.cross_entropy(model(x[ix]),y[ix])
            if not torch.isfinite(ce):
                raise FloatingPointError("Nonfinite MLP training CE")
            ce.backward()
            optimizer.step()
            train_loss+=len(ix)*ce.item()
        if stop=="time_limit":
            break
        model.eval()
        with torch.no_grad():
            tune=float(F.cross_entropy(model(xt),yt))
        if not math.isfinite(tune):
            raise FloatingPointError("Nonfinite MLP tune CE")
        best,best_epoch,reference,stale=tune_update(tune,epoch,best,best_epoch,reference,stale)
        if best_epoch==epoch:
            best_state=copy.deepcopy(model.state_dict())
        history.append(dict(epoch=epoch,train_ce=train_loss/len(x),tune_ce=tune,
                            best_epoch=best_epoch,patience_reference_ce=reference,stale=stale))
        write_json(curve_file,dict(epochs=history,best_epoch=best_epoch,strict_best_tune_ce=best))
        if stale>=15:
            stop="patience"
            break
    evidence=dict(stop=stop,epochs=len(history),best_epoch=best_epoch,
                  strict_best_tune_ce=best if best_state else None,curve_path=str(curve_file))
    if best_state is None:
        return None,False,evidence
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Nonfinite final MLP parameters")
    model.load_state_dict(best_state)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Nonfinite selected MLP parameters")
    with torch.no_grad():
        scores=model(xv)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite selected MLP predictions")
        predicted=scores.argmax(1).numpy()
    return predicted,stop=="patience",evidence


def fit(slot, train, val, curve_path, deadline):
    role,rep,condition=slot["kind"],slot["representation"],slot["condition"]
    train_fit=masks(train,condition,"probe_fit")
    train_tune=masks(train,condition,"probe_tune")
    val_test=masks(val,condition)
    task=role=="linear_task"
    label="y" if task else "d"
    categories=list(range(2 if task else slot["num_domains"]))
    y,yt,yv=(cache[label][mask].astype("int64",copy=False) for cache,mask in (
        (train,train_fit),(train,train_tune),(val,val_test)))
    counts={name:{str(c):int((labels==c).sum()) for c in categories}
            for name,labels in (("probe_fit",y),("probe_tune",yt),("source_val",yv))}
    required=["probe_fit","source_val"]+ (["probe_tune"] if role=="mlp_domain" else [])
    if any(min(counts[k].values())==0 for k in required):
        return dict(status="unavailable",reason="missing_expected_group",counts=counts,
                    converged=False,evaluable=False,metrics={})
    dtype=np.float32 if role=="mlp_domain" else np.float64
    x,xt,xv=standardize(train[rep][train_fit],train[rep][train_tune],val[rep][val_test],dtype)
    score=None
    if role=="mlp_domain":
        predicted,converged,evidence=mlp(x,y,xt,yt,xv,categories,curve_path,deadline)
        if predicted is None:
            return dict(status="timeout",counts=counts,converged=False,evaluable=False,metrics={},fit=evidence)
    else:
        classifier=LogisticRegression(C=1,solver="lbfgs",tol=1e-4,max_iter=1000,class_weight=None,random_state=2021)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            classifier.fit(x,y)
        if not (np.isfinite(classifier.coef_).all() and np.isfinite(classifier.intercept_).all()):
            raise FloatingPointError("Nonfinite fitted linear parameters")
        converged=(not any(issubclass(w.category,ConvergenceWarning) for w in captured)
                   and int(max(classifier.n_iter_))<1000)
        evidence={"n_iter":classifier.n_iter_.tolist(),"warnings":[str(w.message) for w in captured]}
        if task:
            index=classifier.classes_.tolist().index(1)
            score=classifier.predict_proba(xv)[:,index]
            if not np.isfinite(score).all():
                raise FloatingPointError("Nonfinite linear task scores")
            predicted=(score>=.5).astype(int)
        else:
            predicted=classifier.predict(xv)
    result=metrics(yv,predicted,categories,score)
    return dict(status="completed",converged=bool(converged),evaluable=True,counts=counts,metrics=result,
                fit=evidence,validation_predictions=predicted.tolist(),
                **({"validation_p_fake":score.tolist()} if task else {}))
