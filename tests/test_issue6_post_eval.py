"""Read-only tests of Issue 6 evaluation gates, using synthetic target rows only."""
from pathlib import Path
from contextlib import nullcontext

import pytest
import torch

from cirm_attempts.assets import bind_archive, jsonl, read_json, sha, write_json
from issue6_post import evaluate as ev


class Guard:
    def cpu_audit(self):
        return nullcontext()
    def check(self,*args,**kwargs):
        return None


def fixture_rows():
    # Correct probabilities are scalar FP32 (same operation that authored each row).
    specs=[("a",0,1.5),("b",0,-2.),("c",1,3.),("d",1,-1.)]
    return [dict(sample_id=i,label=y,domain="holdout",logit=x,p_fake=torch.tensor(x).sigmoid().item(),
                 prediction=int(x>=0),body_tokens=1) for i,y,x in specs]


def test_scores_and_duplicate_rejection():
    bind_archive(ev.ROOT)
    rows=fixture_rows()
    m=ev.metric_record(rows)
    assert m["n"]==4 and m["confusion_matrix"]==[[1,1],[1,1]]
    assert m["macro_f1"]==.5 and m["auroc"]==.75
    with pytest.raises(ValueError,match="unique"):
        ev.metric_record([*rows,rows[0]])
    only_true=ev.metric_record(rows[:2])
    assert only_true["auroc"] is None and only_true["fake_news_recall"] is None
    assert only_true["confusion_matrix"]==[[1,1],[0,0]]
    rows[1]["prediction"]=1
    with pytest.raises(ValueError,match="threshold"):
        ev.metric_record(rows)


def test_lock_required_before_any_target_loader(monkeypatch,tmp_path):
    from issue6_post import verify
    monkeypatch.setattr(verify,"verify_seal",lambda:{})
    monkeypatch.setattr(ev,"LOCK",tmp_path/"uncreated-lock.json")
    monkeypatch.setattr(ev,"load_best",lambda *_:pytest.fail("Target forward before all-eight lock"))
    with pytest.raises(FileNotFoundError):
        ev.target({"jobs":[]},{"id":"new"},Guard())


def test_historical_target_is_reused_exactly_without_forward(monkeypatch,tmp_path):
    bind_archive(ev.ROOT)
    monkeypatch.setattr(ev,"REPORT",tmp_path/"reports")
    lock=tmp_path/"lock.json"
    write_json(lock,{"threshold":.5})
    monkeypatch.setattr(ev,"LOCK",lock)
    old=tmp_path/"old"
    (ev.REPORT/"new").mkdir(parents=True)
    predpath=old/"predictions_target_test.jsonl"
    rows=fixture_rows()
    jsonl(predpath,rows)
    expected=ev.metric_record(rows)
    old_result=old/"target_result.json"
    write_json(old_result,dict(best_sha256="oldbest",run_id="old",threshold=.5,target_metrics=expected))
    row=dict(prediction_source="historical_reuse",prediction_source_sha256=sha(predpath),
             historical_result_sha256=sha(old_result))
    ident=dict(source_report_dir=str(old),best_sha256="oldbest",run_id="new",training_run_id="old")
    monkeypatch.setattr(ev,"target_row",lambda *a:(row,ident,{},{"matched":True}))
    monkeypatch.setattr(ev,"audit_target_rows",lambda predictions,plan,job:ev.metric_record(predictions))
    monkeypatch.setattr(ev,"load_best",lambda *a:pytest.fail("Historical target was forwarded again"))
    job=dict(id="new",action="reuse")
    ev.target({},job,Guard())
    result=read_json(ev.REPORT/"new"/"target_result.json")
    assert result["predictions_sha256"]==sha(predpath)
    assert Path(result["predictions_path"]).read_bytes()==predpath.read_bytes()
    assert result["target_metrics"]==expected
    ev.target({},job,Guard())
    assert len(read_json(ev.REPORT/"new"/"target_evaluation_claim.json")["attempts"])==1
    (ev.REPORT/"new"/"predictions_target_test.jsonl").write_text("drift",encoding="utf-8")
    with pytest.raises(RuntimeError,match="incompatible"):
        ev.target({},job,Guard())
