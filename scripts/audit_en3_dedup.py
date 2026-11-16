"""Explain existing English reference-to-DG reduction without modifying any data."""
import json,collections
from pathlib import Path
R=Path(__file__).resolve().parents[1];D=R/'data/processed/en3';F=R/'reports/cirm_full_20261109'
def rows(p):
    with open(p,encoding='utf-8-sig') as f:
        for x in f:
            if x.strip():yield json.loads(x)
groups=collections.defaultdict(list)
for r in rows(D/'reference_records.jsonl'):groups[r['group_id']].append(r)
counts=collections.defaultdict(collections.Counter)
for items in groups.values():
    conflict=len({x['class_id'] for x in items})>1;cross=len({x['domain'] for x in items})>1
    for r in items:counts[r['domain']]['reference_records']+=1
    if conflict or cross:
        reason='conflicting_label' if conflict else 'cross_domain_duplicate'
        for r in items:counts[r['domain']][reason]+=1
    else:
        d=items[0]['domain'];counts[d]['dg_unique']+=1;counts[d]['duplicate_copies_merged']+=len(items)-1
actual=collections.Counter(r['domain'] for r in rows(D/'dg_records.jsonl'))
for d,c in counts.items():assert c['dg_unique']==actual[d]
folds={}
for target in ['covid','gossipcop','politifact']:
    source=list(rows(R/'data/splits/en3/en3_m3fend_lodo_v1'/target/'source_train.jsonl'))
    domain_counts=collections.defaultdict(collections.Counter)
    for r in source:domain_counts[r['domain']][str(r['class_id'])]+=1
    folds[target]=dict(source_counts={k:dict(v) for k,v in domain_counts.items()},balanced_fake_prior=sum(v['1']/sum(v.values()) for v in domain_counts.values())/len(domain_counts))
out=dict(reference_to_dg={k:dict(v) for k,v in counts.items()},source_training_folds=folds)
(F/'EN3_DATA_DIAGNOSTICS.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out))
