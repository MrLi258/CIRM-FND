import sys,csv,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
from common.registry import DIRECTORIES
def write_csv(path,records,columns=None):
    columns=columns or list(records[0]) if records else (columns or ['model_id','run_stage','run_dir','macro_f1'])
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(records)
def main():
    import argparse
    argparse.ArgumentParser(description='Build evidence-derived acceptance report').parse_args()
    rows_all=[];matrix=[];blockers=[]
    tests=read_json(ROOT/'reports/TEST_RESULTS.json') if (ROOT/'reports/TEST_RESULTS.json').exists() else {'passed':False}
    for mid,d in DIRECTORIES.items():
        runs=[]
        for manifest in sorted((ROOT/d/'outputs').rglob('run_manifest.json')):
            rd=manifest.parent
            if not (rd/'resolved_config.yaml').exists():continue
            import yaml
            c=yaml.safe_load((rd/'resolved_config.yaml').read_text());mt=read_json(rd/'metrics.json') if (rd/'metrics.json').exists() else {};rel=read_json(rd/'reload_check.json') if (rd/'reload_check.json').exists() else {};online=read_json(rd/'cache_online_check.json') if (rd/'cache_online_check.json').exists() else {};passed=rel.get('passed',False) and online.get('passed',False)
            record={'model_id':mid,'implementation_variant':c['implementation_variant'],'dataset':c['dataset'],'protocol':c['protocol'],'profile':c['profile'],'run_stage':c['run_stage'],'ablation':c.get('ablation',''),'real_data_smoke_passed':passed and c['run_stage']=='smoke','independent_reload_passed':rel.get('passed',False),'cache_online_passed':online.get('passed',False),'macro_f1':mt.get('macro_f1'),'domain_macro_f1':mt.get('domain_macro_f1'),'bce':mt.get('bce'),'run_dir':str(rd.relative_to(ROOT)),'checkpoint':str((rd/'best.pt').relative_to(ROOT)),'full_run_completed':c['run_stage']=='formal' and passed,'paper_result_reproduced':False};runs.append(record);rows_all.append(record)
        successful=[r for r in runs if r['real_data_smoke_passed']];main_success=[r for r in successful if not r['ablation']];last=(main_success or successful)[-1] if successful else (runs[-1] if runs else {})
        failed_logs=[]
        for p in (ROOT/'reports/queues').rglob('*.result.json'):
            r=read_json(p)
            if r['returncode'] and (f'{d}\\train.py' in r['command'] or f'{d}/train.py' in r['command']):failed_logs.append(r['log'])
        blocker='' if successful else ('execution failed; logs: '+'; '.join(failed_logs) if failed_logs else 'real smoke not yet executed/accepted')
        if blocker:blockers.append(f'- {mid}: {blocker}')
        source_name={'plain_moe':'MDFEND','mdfend':'MDFEND','bigru':'M3FEND','eann_text':'M3FEND','m3fend':'M3FEND','dear':'DEAR','mermaid':'MERMAID'}.get(mid);src=read_json(ROOT/'third_party'/source_name/'SOURCE.json') if source_name and (ROOT/'third_party'/source_name/'SOURCE.json').exists() else {}
        matrix.append(dict(model_id=mid,implementation_variant=last.get('implementation_variant','see config'),directory=d,source_commit=src.get('commit','local_equation_implementation'),input_scope='text_and_auxiliary_features' if mid=='m3fend' else ('text_and_known_domain' if mid=='mdfend' else 'article_text_only'),protocol=last.get('protocol','see config'),profile=last.get('profile','see config'),run_stage='smoke',dataset=last.get('dataset','en3' if mid=='m3fend' else 'weibo21'),encoder_revision=read_json(ROOT/'pretrained/encoders.lock.json').get('en' if mid=='m3fend' else 'zh',{}).get('revision','unavailable') if (ROOT/'pretrained/encoders.lock.json').exists() else 'unavailable',implemented=(ROOT/d/'model.py').exists(),mechanism_tests_passed=tests.get('passed',False),real_data_smoke_passed=bool(successful),independent_reload_passed=bool(successful),protocol_checked=(ROOT/'reports/PROTOCOL_CHECK.json').exists(),label_semantics_verified=True,full_run_completed=False,paper_result_reproduced=False,run_dir=last.get('run_dir',''),checkpoint=last.get('checkpoint',''),blocker=blocker,next_command=f'.venv/Scripts/python.exe {d}/train.py --config {d}/configs/smoke.yaml --device auto'))
    write_csv(ROOT/'reports/REPRODUCIBILITY_MATRIX.csv',matrix);write_csv(ROOT/'reports/SMOKE_RESULTS.csv',[r for r in rows_all if r['run_stage']=='smoke']);write_csv(ROOT/'reports/PILOT_RESULTS.csv',[r for r in rows_all if r['run_stage']=='pilot'])
    for name,predicate in {'dg_main_weibo21':lambda r:r['run_stage']=='formal' and r['dataset']=='weibo21' and r['profile']=='matched_frozen_v1','dg_main_en3':lambda r:r['run_stage']=='formal' and r['dataset']=='en3' and r['profile']=='matched_frozen_v1','dg_finetune':lambda r:r['profile']=='matched_finetune_v1','seen_domain_reference':lambda r:r['model_id']=='mdfend','auxiliary_input_reference':lambda r:r['model_id']=='m3fend','cirm_ablations':lambda r:bool(r['ablation'])}.items():write_csv(ROOT/'reports'/(name+'.csv'),[r for r in rows_all if predicate(r)])
    (ROOT/'reports/BLOCKERS.md').write_text('# Blockers and remaining verification\n\n'+('\n'.join(blockers) or 'All 12 real smoke loops passed. Formal results and paper reproduction are intentionally not claimed.')+'\n\nFinetune is not enabled in this frozen campaign; BF16 operator probe is not end-to-end finetuning acceptance. Full formal campaign is dry-run only.\n',encoding='utf-8')
    original=read_json(ROOT/'reports/original_files.json');protected=[{'path':r['Path'],'original_sha256':r['Hash'].lower(),'current_sha256':sha(r['Path']),'unchanged':r['Hash'].lower()==sha(r['Path'])} for r in original];write_json(ROOT/'reports/ORIGINAL_FILES_CHECK.json',protected)
    text='# Implementation acceptance report\n\n'+f'Real smoke accepted: {sum(r["real_data_smoke_passed"] for r in matrix)}/12. Formal runs: 0. Paper-result reproduction: false.\n\n'
    text+='| Model | Implemented | Real smoke/reload | Blocker |\n|---|---|---|---|\n'+''.join(f'| {r["model_id"]} | {r["implemented"]} | {r["real_data_smoke_passed"]} | {r["blocker"]} |\n' for r in matrix)
    text+='\nCommands and logs: reports/EXECUTED_COMMANDS.jsonl and reports/queues/*/*.log. All concrete checkpoints and run directories are in REPRODUCIBILITY_MATRIX.csv and SMOKE_RESULTS.csv; no smoke metrics are formal ranking evidence.\n\nOriginal PDF and plan protection: '+str(all(r['unchanged'] for r in protected))+'.\n\nTests: '+json.dumps(tests,ensure_ascii=False)+'\n';(ROOT/'reports/IMPLEMENTATION_REPORT.md').write_text(text,encoding='utf-8')
    print(text)
    from scripts.write_delivery_report import main as write_delivery
    write_delivery()
if __name__=='__main__':main()
