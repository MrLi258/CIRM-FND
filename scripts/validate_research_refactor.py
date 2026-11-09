"""Validate the scientific-code refactor without starting formal campaigns."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import ROOT,read_json,write_json,rows,sha
from common.registry import DIRECTORIES
from common.training import code_hash


def execute(args,name):
    command=[sys.executable,*args];log=ROOT/'reports/refactor'/(name+'.log')
    start=time.perf_counter()
    with log.open('w',encoding='utf-8') as f:
        proc=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONIOENCODING='utf-8'))
    result={'command':subprocess.list2cmdline(command),'returncode':proc.returncode,'elapsed_wall_seconds':time.perf_counter()-start,'log':str(log)}
    with (ROOT/'reports/EXECUTED_COMMANDS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
    assert proc.returncode==0,log.read_text(encoding='utf-8')[-5000:]
    print(name,'passed',round(result['elapsed_wall_seconds'],2),'seconds',flush=True)
    return result


def main():
    argparse.ArgumentParser(description=__doc__).parse_args();results=[]
    results.append(execute(['scripts/check_refactor_equivalence.py'],'equivalence_final'))
    results.append(execute(['-m','pytest','tests','-q'],'pytest_final'))
    cirm=execute(['CIRM-FND/train.py','--config','CIRM-FND/configs/smoke.yaml','--device','auto'],'cirm_fresh_smoke');results.append(cirm)
    cirm_run=Path(next(line[8:] for line in Path(cirm['log']).read_text(encoding='utf-8').splitlines() if line.startswith('RUN_DIR ')))
    # Keep historical proofs when replacing the report with current-version proofs.
    shutil.copy2(ROOT/'reports/PHASE_RESUME_CHECK.json',ROOT/'reports/refactor/PHASE_RESUME_CHECK_before.json')
    results.append(execute(['scripts/verify_phase_resume.py'],'phases_current_code'))
    predictions=rows(cirm_run/'predictions_source_val.jsonl')[:2];ids={r['sample_id'] for r in predictions}
    source=rows(ROOT/'data/splits/weibo21/weibo21_lodo_v1/politics/source_val.jsonl')
    text={r['sample_id']:r['text'] for r in source if r['sample_id'] in ids}
    input_file=ROOT/'reports/refactor/source_prediction_input.txt';input_file.write_text('\n'.join(' '.join(text[r['sample_id']].splitlines()) for r in predictions),encoding='utf-8')
    results.append(execute(['scripts/predict.py','--run-dir',str(cirm_run),'--text-file',str(input_file),'--device','auto'],'public_predict'))
    obj=json.loads(Path(results[-1]['log']).read_text(encoding='utf-8'));assert len(obj['results'])==2 and all(0<=r['p_fake']<=1 for r in obj['results'])
    for directory in DIRECTORIES.values():
        for entry in ['train.py','evaluate.py']:
            results.append(execute([directory+'/'+entry,'--help'],directory+'_'+entry.replace('.py','')+'_help'))
    for suite in ['full_weibo21_dg','full_en3_dg','full_cirm_ablations']:
        old=ROOT/'reports/queues'/suite/'queue.json'
        if old.exists():shutil.copy2(old,ROOT/'reports/refactor'/('queue_before_'+suite+'.json'))
        results.append(execute(['scripts/run_suite.py','--suite',suite,'--dry-run'],'queue_'+suite))
    for i in range(3):results.append(execute(['scripts/run_suite.py','--suite','full_cirm_ablations','--shard-count','3','--shard-index',str(i),'--dry-run'],'ablation_shard_'+str(i)))
    results.append(execute(['scripts/document_experiments.py'],'write_docs'))
    results.append(execute(['scripts/document_experiments.py','--check'],'check_docs'))
    results.append(execute(['scripts/audit_runs.py','--all'],'audit_runs'))
    assert all(sha(r['Path'])==r['Hash'].lower() for r in read_json(ROOT/'reports/original_files.json'))
    assert not list(ROOT.glob('*/outputs/**/metrics_target_test.json'))
    report={'passed':True,'code_hash':code_hash(),'commands':results,'cirm_fresh_run':str(cirm_run.relative_to(ROOT)),'cirm_wall_seconds':cirm['elapsed_wall_seconds'],'public_predict_sample_ids':list(ids),'old_run_recheck':read_json(ROOT/'reports/CURRENT_CODE_RELOAD_CHECK.json'),'numerics':read_json(ROOT/'reports/refactor/NUMERICAL_EQUIVALENCE.json'),'phase_resume':read_json(ROOT/'reports/PHASE_RESUME_CHECK.json'),'formal_target_evaluations':0,'original_files_unchanged':True}
    assert report['old_run_recheck']['runtime_code_hash']==report['code_hash']
    write_json(ROOT/'reports/refactor/REFACTOR_CHECK.json',report)
    print('Refactor acceptance passed',flush=True)


if __name__=='__main__':main()
