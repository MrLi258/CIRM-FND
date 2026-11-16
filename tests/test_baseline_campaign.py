from pathlib import Path
import subprocess, sys, json
import pytest
from scripts import run_baseline_campaign as b

def test_queue_scope_and_identity():
    c=b.make_configs()
    assert len(c)==297
    assert len({(x['model_id'],x['dataset'],x['target_domain'],x['seed']) for x in c})==297
    assert sum(x['dataset']=='weibo21' for x in c)==216
    assert {x['model_id'] for x in c}=={'erm','textcnn','bigru','plain_moe','eann_text','vrex','groupdro','dear','mermaid'}
    assert all(x['steps'] is None and x['max_train_samples'] is None and x['max_val_samples'] is None and x['epochs']==20 for x in c)

def test_resource_reserve():
    ok=dict(project_gib=59,free_disk_gib=42,active_checkpoint_gib=3,token_cache_gib=7,ram_available_gib=15)
    b.resource_guard(ok)
    for key,v in [('project_gib',76),('free_disk_gib',27),('active_checkpoint_gib',23),('token_cache_gib',12),('ram_available_gib',7)]:
        with pytest.raises(AssertionError): b.resource_guard(dict(ok,**{key:v}))

def test_cross_process_lock_serializes_and_releases(tmp_path):
    out=tmp_path/'events.jsonl'
    code="""import sys,time,json
from common.runtime_locks import shared_lock
with shared_lock('baseline_test'):
 with open(sys.argv[1],'a') as f:
  f.write(json.dumps(['start',sys.argv[2]])+'\\n'); f.flush()
  time.sleep(.2)
  f.write(json.dumps(['end',sys.argv[2]])+'\\n')
"""
    ps=[subprocess.Popen([sys.executable,'-c',code,str(out),str(i)]) for i in range(3)]
    assert all(p.wait(timeout=30)==0 for p in ps)
    rows=[json.loads(x) for x in out.read_text().splitlines()]
    for i in range(0,6,2): assert rows[i][0]=='start' and rows[i+1]==['end',rows[i][1]]
