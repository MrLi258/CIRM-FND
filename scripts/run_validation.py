"""Execute local validation serially after weights and hardware are ready."""
import sys,subprocess,os,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
def execute(args,name):
    command=[sys.executable,*args];log=ROOT/'reports'/f'{name}.log'
    with open(log,'w',encoding='utf-8') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONIOENCODING='utf-8'))
    with open(ROOT/'reports/EXECUTED_COMMANDS.jsonl','a',encoding='utf-8') as f:f.write(json.dumps({'command':subprocess.list2cmdline(command),'returncode':r.returncode,'log':str(log)})+'\n')
    print(name,r.returncode,flush=True);return r.returncode
if __name__=='__main__':
    assert execute(['scripts/doctor.py','--verify-cuda'],'doctor')==0
    rc=execute(['-m','pytest','tests','-q'],'pytest');write_json(ROOT/'reports/TEST_RESULTS.json',{'passed':rc==0,'exit_code':rc,'log':'reports/pytest.log'});assert rc==0
    execute(['scripts/audit_protocol.py','--all'],'protocol')
    execute(['scripts/calibrate_resources.py','--suite','smoke_core_weibo21','--device','auto'],'calibration_core')
    for suite in ['smoke_core_weibo21','smoke_reference','smoke_recent_weibo21','smoke_cirm_ablations','pilot_weibo21']:
        execute(['scripts/run_suite.py','--suite',suite,'--device','auto','--resume'],suite)
    for suite in ['full_weibo21_dg','full_en3_dg','full_cirm_ablations']:execute(['scripts/run_suite.py','--suite',suite,'--dry-run'],suite)
    execute(['scripts/build_acceptance_report.py'],'acceptance');execute(['scripts/final_resource_report.py'],'resources')
