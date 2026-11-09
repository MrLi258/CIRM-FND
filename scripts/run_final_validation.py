import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_validation import execute
from common.io import *

def main():
    rc=execute(['-m','pytest','tests','-q'],'pytest_final')
    write_json(ROOT/'reports/TEST_RESULTS.json',{'passed':rc==0,'exit_code':rc,'log':'reports/pytest_final.log'})
    assert rc==0
    for args,name in [(['scripts/probe_encoder_resources.py'],'encoder_resource_probe'),(['scripts/recheck_saved_runs.py'],'reload_all_current_code'),(['scripts/audit_runs.py','--all'],'run_audit_final'),(['scripts/audit_protocol.py','--all'],'protocol_final')]:assert execute(args,name)==0
    for suite in ['full_weibo21_dg','full_en3_dg','full_cirm_ablations']:assert execute(['scripts/run_suite.py','--suite',suite,'--dry-run'],'final_'+suite)==0
    for i in range(3):assert execute(['scripts/run_suite.py','--suite','full_cirm_ablations','--dry-run','--shard-count','3','--shard-index',str(i)],'final_ablation_shard'+str(i))==0
    for args,name in [(['scripts/build_acceptance_report.py'],'acceptance_final'),(['scripts/collect_results.py'],'collect_final'),(['scripts/final_resource_report.py'],'resources_final')]:assert execute(args,name)==0
if __name__=='__main__':main()
