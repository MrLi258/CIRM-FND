import sys,argparse,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['all','weibo21','en3'],default='all');a=p.parse_args();result={};candidates=[]
    for ds in ['weibo21','en3'] if a.dataset=='all' else [a.dataset]:
        rr=rows(ROOT/'data/processed'/ds/'reference_records.jsonl');groups=collections.defaultdict(list)
        for r in rr:groups[r['text_sha256']].append(r)
        overlaps=[{'group':g,'sample_ids':[r['sample_id'] for r in v],'splits':sorted({r['original_split'] for r in v})} for g,v in groups.items() if len({r['original_split'] for r in v})>1]
        jsonl(ROOT/'reports'/(ds+'_reference_overlap.jsonl'),overlaps);result[ds]={'reference_overlap_groups':len(overlaps),'original_split_policy':'reported, not silently cleaned'}
        prefixes=collections.defaultdict(list)
        for r in rows(ROOT/'data/processed'/ds/'dg_records.jsonl'):
            if len(r['text'])>=128:prefixes[r['text'][:128]].append(r['sample_id'])
        candidates.extend({'dataset':ds,'sample_ids':ids,'rule':'same normalized first 128 characters; candidate only'} for ids in prefixes.values() if len(ids)>1)
    jsonl(ROOT/'reports/near_duplicate_candidates.jsonl',candidates);write_json(ROOT/'reports/REFERENCE_AUDIT.json',result)
if __name__=='__main__':main()
