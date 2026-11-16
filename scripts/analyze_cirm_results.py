"""Read-only post-run diagnosis; writes summaries only, never selects/tunes a model."""
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import json, math, statistics, collections, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
F = ROOT / 'reports/cirm_full_20261109'
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def lines(p):
    with open(p,encoding='utf-8-sig') as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def mean(xs): return statistics.mean(xs) if xs else None
def predictions(p):
    rows=list(lines(p)); cm=[[0,0],[0,0]]; prob=[[],[]]
    domains=collections.defaultdict(lambda:[0,0])
    for r in rows:
        cm[r['label']][r['prediction']]+=1
        prob[r['label']].append(r['p_fake'])
        domains[r['domain']][r['label']]+=1
    n=len(rows); real=sum(cm[0]); fake=sum(cm[1])
    return dict(n=n,confusion_true_rows_pred_columns=cm,true_fake_rate=fake/n,pred_fake_rate=sum(r[1] for r in cm)/n,
                p_fake_mean_given_real=mean(prob[0]),p_fake_mean_given_fake=mean(prob[1]),
                always_real_macro_f1=real/(n+real),class_counts_by_domain=dict(domains))
campaign=read(F/'campaign.json'); result=[]; by_variant=collections.defaultdict(list)
for job in campaign['jobs']:
    cfg=job['cfg']; variant=cfg.get('ablation','full' if cfg['model_id']=='cirm_fnd' else 'plain_moe')
    rd=Path(read(F/'results'/f"{job['job_id']}.json")['run_dir'])
    diag=read(rd/'training_diagnostics.json'); src=read(rd/'metrics.json'); target=read(rd/'metrics_target_test.json')
    row=dict(job_id=job['job_id'],dataset=cfg['dataset'],variant=variant,target=cfg['target_domain'],seed=cfg['seed'],
             source_f1=src['domain_macro_f1'],target_f1=target['macro_f1'],auroc=target['auroc'],
             means=diag['means'],expert_mean=diag.get('expert_mean'),run_dir=str(rd))
    by_variant[(cfg['dataset'],variant)].append(row)
    if variant=='full':
        row['predictions_target']=predictions(rd/'predictions_target_test.jsonl')
        if cfg['dataset']=='en3':row['predictions_source']=predictions(rd/'predictions_source_val.jsonl')
        # Inspect original training log exactly at the SOURCE-selected checkpoint.
        with zipfile.ZipFile(rd/'checkpoints_and_training_log.zip') as z:
            with z.open('train_log.jsonl') as f:
                for raw in f:
                    stat=json.loads(raw)
                    if stat['step']==src['step']:
                        row['source_selected_step_diagnostics']={k:v for k,v in stat.items() if k!='sample_ids'}
                        break
        print('DIAG',job['job_id'],flush=True)
    result.append(row)
summaries=[]
keys=['cls','mask_mean','perturb_relative','donor_ratio','route','prediction','weighted_route','weighted_prediction','weighted_specialization','domain_specific','domain_adv','sample_entropy','batch_entropy','prediction_delta']
for (dataset,variant),rows in by_variant.items():
    stats={k:mean([r['means'][k] for r in rows if k in r['means']]) for k in keys}
    summaries.append(dict(dataset=dataset,variant=variant,n=len(rows),source_f1=mean([r['source_f1'] for r in rows]),target_f1=mean([r['target_f1'] for r in rows]),mean_of_run_diagnostics=stats))
english=[]
for target in ['covid','gossipcop','politifact']:
    rr=[r for r in result if r['dataset']=='en3' and r['target']==target]
    english.append(dict(target=target,source_f1=mean([r['source_f1'] for r in rr]),target_f1=mean([r['target_f1'] for r in rr]),auroc=mean([r['auroc'] for r in rr]),
      true_fake_rate=rr[0]['predictions_target']['true_fake_rate'],pred_fake_rate=mean([r['predictions_target']['pred_fake_rate'] for r in rr]),
      always_real_macro_f1=rr[0]['predictions_target']['always_real_macro_f1'],
      best_step_mask=mean([r['source_selected_step_diagnostics']['mask_mean'] for r in rr]),
      best_step_perturb=mean([r['source_selected_step_diagnostics']['perturb_relative'] for r in rr]),
      best_step_domain_adv_ce=mean([r['source_selected_step_diagnostics']['domain_adv'] for r in rr]),
      best_step_weighted_route=mean([r['source_selected_step_diagnostics']['weighted_route'] for r in rr]),
      best_step_weighted_prediction=mean([r['source_selected_step_diagnostics']['weighted_prediction'] for r in rr])))
# Exact tokenizer lengths with frozen local tokenizer, no online download/inference.
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(ROOT/'pretrained/en/tokenizer.json')); tok.no_truncation(); tok.no_padding()
lengths=collections.defaultdict(list); counts=collections.defaultdict(collections.Counter)
records=list(lines(ROOT/'data/processed/en3/dg_records.jsonl'))
for pos in range(0,len(records),64):
    chunk=records[pos:pos+64]
    encoded=tok.encode_batch([r['text'] for r in chunk])
    for r,e in zip(chunk,encoded):lengths[r['domain']].append(len(e.ids));counts[r['domain']][str(r['class_id'])]+=1
length_report={d:dict(n=len(v),labels=dict(counts[d]),over_128_rate=sum(x>128 for x in v)/len(v),median_tokens=statistics.median(v),mean_tokens=mean(v)) for d,v in lengths.items()}
out=dict(scope='Post-hoc diagnosis of saved outputs; no threshold search, model change or retraining. Log means include warmup; checkpoint diagnostics are a single training batch, not validation-wide statistics.',english=english,english_token_lengths=length_report,groups=summaries,runs=result)
(F/'CAUSE_ANALYSIS.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'english':english,'lengths':length_report,'full_groups':[s for s in summaries if s['variant']=='full']},ensure_ascii=False),flush=True)
