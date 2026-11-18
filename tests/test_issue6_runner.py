"""CPU checks of Issue 6 ownership, hard limits and source-only checkpoint recovery."""
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cirm_attempts.assets import digest, read_json, sha, write_json
from issue6 import resources, runner


@pytest.fixture
def roots(tmp_path):
    code=tmp_path/"worktree"
    out=code/"outputs/issue-6"
    out.mkdir(parents=True)
    return resources.Roots(code,tmp_path/"protected",out,code/"archive")


def test_exclusive_releases_and_denies_second_owner(roots):
    with resources.ownership(roots):
        with pytest.raises(OSError):
            with resources.ownership(roots):
                pass
    with resources.ownership(roots):
        assert (roots.run/"issue-6.lock").is_file()


def test_conservative_stage_charge_and_monotonic_caps(roots,monkeypatch):
    ledger=resources.Ledger(roots,19.)
    tick=[1_000_000.]
    monkeypatch.setattr(resources.time,"time",lambda:tick[0])
    stage=ledger.claim("smoke","r","token")
    tick[0]+=11
    with pytest.raises(RuntimeError):
        ledger.claim("train","r","another")
    ledger.finish("failed")
    assert ledger.spent()==30
    stage=ledger.claim("train","r","token2")
    assert stage["deadline"]==tick[0]+44*3600-30
    tick[0]=stage["deadline"]+500
    recovered=resources.Ledger(roots,19)
    assert recovered.spent()==44*3600
    with pytest.raises(resources.BudgetStop):
        recovered.claim("train","r","extra")


def test_storage_peak_includes_checkout_tmp_and_future(roots,monkeypatch):
    (roots.code/"one").write_bytes(b"123")
    (roots.run/"two").write_bytes(b"12")
    storage=resources.Storage(roots,{})
    floor=25*resources.GIB+storage.best+storage.last
    monkeypatch.setattr(resources.shutil,"disk_usage",lambda _:SimpleNamespace(free=floor+30))
    assert storage.check(extra=10)["used"]==5
    with pytest.raises(resources.BudgetStop):
        storage.check(extra=11,future=31)
    with pytest.raises(ValueError):
        storage.checkpoint(roots.asset/"best.pt",{},"best")


def test_rejected_save_preserves_previous_checkpoint(roots,monkeypatch):
    storage=resources.Storage(roots,{})
    path=roots.run/"best.pt"
    path.write_bytes(b"original")
    def interrupted(payload,temp):
        Path(temp).write_bytes(b"incomplete")
        raise OSError("interrupted")
    monkeypatch.setattr(torch,"save",interrupted)
    with pytest.raises(OSError):
        storage.checkpoint(path,{"model":torch.ones(1)},"best")
    assert path.read_bytes()==b"original"
    assert (roots.run/"best.pt.tmp").exists()


def test_uncertain_first_step_and_one_retry_gate(roots):
    job={"id":"run","cfg":{"encoder_token_budget":2048,"downstream_token_budget":4096},
         "oom_budgets":{"encoder_token_budget":1024,"downstream_token_budget":2048}}
    rd=roots.reports/"run"
    state={"attempts":[{"status":"running"}]}
    write_json(rd/"inflight.json",dict(step=1,status="reserved"))
    assert not runner.recovery_eligible(roots,job,state,True)
    state["attempts"][0]["status"]="oom"
    assert runner.recovery_eligible(roots,job,state,False)
    runner.append(rd/"steps.jsonl",{"step":1})
    assert not runner.recovery_eligible(roots,job,state,False)
    (roots.run/"run").mkdir()
    (roots.run/"run"/"last.pt").touch()
    assert runner.recovery_eligible(roots,job,state,False)
    state["attempts"].append({"status":"oom"})
    assert not runner.recovery_eligible(roots,job,state,True)


def test_formal_epoch_commit_recovery_keeps_patience_and_best(roots,monkeypatch):
    """Injected interruption after epoch 2, compared to frozen source tie-break."""
    rd=roots.reports/"run"
    cfg=dict(cell="R0",dataset="weibo21",variant_id="stub",batch_size=2,encoder_token_budget=16,downstream_token_budget=32)
    job={"id":"run","cfg":cfg,"config_sha256":"unit"}
    order=np.tile(np.array([[0,1]],dtype=np.int32),(20,1))
    orderpath=roots.run/"order.npy"
    np.save(orderpath,order)
    plan={"execution_code_ref":"a"*40,"source":{"stub":"test"},"sampling":{"weibo21":{"path":str(orderpath),
          "steps_per_epoch":1,"source_train_order_sha256":digest(["one","two"])}},
          "inputs":{"weibo21":{}},"initialization":{"weibo21":{}},"q":{"weibo21":{"c":1.,"e_all":1.,"z":1.}}}
    monkeypatch.setenv("CIRM_ISSUE6_PLAN_SHA256","b"*64)
    monkeypatch.setitem(sys.modules,"common.metrics",SimpleNamespace(metrics=lambda *a:None))
    monkeypatch.setattr(runner,"imported_code",lambda *args:{"stub":"test"})
    monkeypatch.setattr(runner,"seed_all",lambda **kw:None)
    monkeypatch.setattr(torch.cuda,"synchronize",lambda *a:None)
    monkeypatch.setattr(runner,"optimizer",lambda model,cfg:torch.optim.SGD(model.parameters(),lr=.01))
    class Tiny(torch.nn.Module):
        def __init__(self,*args):
            super().__init__()
            self.head=torch.nn.Linear(1,1)
            self.encoder=SimpleNamespace(token_budget=16,capacity=510,dtype="bfloat16",
                         encoder=SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa")))
            self.downstream_token_budget=32
    monkeypatch.setattr(runner,"Model",Tiny)
    source=SimpleNamespace(records=[{"sample_id":"one"},{"sample_id":"two"}],ids=[[1],[2]],stats=lambda _:{})
    monkeypatch.setattr(runner,"Split",lambda *args:source)
    calls=[0]
    def update(*args,**kwargs):
        calls[0]+=1
        if calls[0]==3:
            raise torch.cuda.OutOfMemoryError("simulated")
        return {"loss":.5,"samples":2,"tokens":2,"groups":{"zero_step":True}}
    monkeypatch.setattr(runner,"update",update)
    met=dict(domain_macro_f1=.75,bce=.6)
    predictions=[dict(sample_id="one",logit=.4),dict(sample_id="two",logit=-.4)]
    monkeypatch.setattr(runner,"evaluate",lambda *args:(met,predictions))
    guard=SimpleNamespace(storage=resources.Storage(roots,{}),check=lambda *a,**kw:None,
                          save_seconds=1,longest_step=1,deadline=time.time()+3600)
    write_json(roots.run/"gpu_ledger.json",{"active":{"run_id":"run"}})
    with pytest.raises(torch.cuda.OutOfMemoryError):
        runner.train(roots,plan,job,guard,torch.device("cpu"),0)
    manifest=read_json(rd/"run_manifest.json")
    assert manifest["last_complete_step"]==2
    job["oom_budgets"]={"encoder_token_budget":8,"downstream_token_budget":32}
    write_json(rd/"smoke.json",{"verified_oom_budgets":job["oom_budgets"]})
    runner.train(roots,plan,job,guard,torch.device("cpu"),1)
    final=read_json(rd/"run_manifest.json")
    assert final["status"]=="completed"
    assert final["selected_step"]==1 and final["last_step"]==6 and final["stale_epochs"]==5
    assert final["last"]["status"]=="not_retained" and not Path(final["last"]["path"]).exists()
    assert final["attempts"][1]["resume_step"]==2 and final["selected_exposure"]["samples"]==2
    assert sha(final["best"]["path"])==final["best"]["sha256"]
    assert final["final_exposure"]["samples"]==12


def test_console_tail_defers_partial_progress_record(tmp_path):
    path = tmp_path / "steps.jsonl"
    path.write_bytes(b'{"step": 1}\n{"step":')
    record, pos = runner.appended_progress(path, 0)
    assert record == {"step": 1}
    assert runner.appended_progress(path, pos) == (None, pos)
    with path.open("ab") as stream:
        stream.write(b' 2}\n')
    record, pos = runner.appended_progress(path, pos)
    assert record == {"step": 2}
    assert pos == path.stat().st_size
