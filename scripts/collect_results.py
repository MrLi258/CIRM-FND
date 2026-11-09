"""Aggregate completed formal target evaluations, never smoke source scores."""
import sys,collections,statistics,csv,yaml
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *

def summarize(records):
    groups=collections.defaultdict(list)
    for r in records:
        key=tuple(r[k] for k in ['model_id','implementation_variant','dataset','protocol','profile','ablation'])
        groups[key].append(r)
    result=[]
    for key,items in groups.items():
        by_seed=collections.defaultdict(dict)
        for r in items:
            assert r['target_domain'] not in by_seed[r['seed']],'duplicate formal model/domain/seed; select a frozen campaign explicitly'
            by_seed[r['seed']][r['target_domain']]=r['macro_f1']
        seed_means={seed:statistics.mean(domains.values()) for seed,domains in by_seed.items()}
        expected=9 if key[2]=='weibo21' else 3
        result.append(dict(zip(['model_id','implementation_variant','dataset','protocol','profile','ablation'],key),seed_domain_means=seed_means,mean_macro_f1=statistics.mean(seed_means.values()),std_across_seed_means=statistics.stdev(seed_means.values()) if len(seed_means)>1 else None,worst_domain_macro_f1=min(statistics.mean([v[d] for v in by_seed.values() if d in v]) for d in {d for v in by_seed.values() for d in v}),domain_seed_matrix=dict(by_seed),complete_3seed_campaign=len(by_seed)==3 and all(len(v)==expected for v in by_seed.values())))
    return result

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--run-root',default=str(ROOT));a=p.parse_args();records=[]
    for path in Path(a.run_root).glob('*/outputs/**/metrics_target_test.json'):
        rd=path.parent;c=yaml.safe_load((rd/'resolved_config.yaml').read_text());assert c['run_stage']=='formal' and (rd/'protocol_frozen.json').exists()
        if c['protocol']=='upstream_seen_domain':continue
        records.append({k:c.get(k,'') for k in ['model_id','implementation_variant','dataset','protocol','profile','ablation','seed','target_domain']}|read_json(path)|{'run_dir':str(rd.relative_to(ROOT))})
    write_json(ROOT/'reports/FORMAL_AGGREGATE.json',{'formal_target_runs':len(records),'groups':summarize(records),'aggregation':'equal domains within each seed, then mean/sample SD across seed means; no source/smoke metrics'})
    for name,predicate in {'dg_main_weibo21':lambda r:r['dataset']=='weibo21' and r['profile']=='matched_frozen_v1' and not r['ablation'],'dg_main_en3':lambda r:r['dataset']=='en3' and r['profile']=='matched_frozen_v1' and not r['ablation'],'dg_finetune':lambda r:r['profile']=='matched_finetune_v1'}.items():
        selected=[r for r in records if predicate(r)];cols=['model_id','implementation_variant','dataset','protocol','profile','ablation','seed','target_domain','macro_f1','accuracy','bce','auroc','run_dir']
        with (ROOT/'reports'/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(selected)
    print('Formal target runs aggregated:',len(records))
if __name__=='__main__':main()
