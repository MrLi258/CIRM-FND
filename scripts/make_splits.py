import sys,argparse,random,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--protocol',required=True); p.add_argument('--all-targets',action='store_true'); p.add_argument('--split-seed',type=int,default=2021); a=p.parse_args()
    reference=a.protocol=='upstream_seen_domain'; view='reference_records' if reference else 'dg_records'; data=ROOT/'data/processed'/a.dataset/(view+'.jsonl'); rr=rows(data); domains=sorted({r['domain'] for r in rr})
    for target in ['seen'] if reference else domains:
        out=ROOT/'data/splits'/a.dataset/a.protocol/target; out.mkdir(parents=True,exist_ok=True); split={'source_train':[],'source_val':[],'target_test':[]}
        source=[d for d in domains if d!=target]
        if reference:
            for r in rr: split[{'train':'source_train','val':'source_val','test':'target_test'}[r['original_split']]].append(r['sample_id'])
        else:
            strata=collections.defaultdict(list)
            for r in rr:
                if r['domain']==target: split['target_test'].append(r['sample_id'])
                else: strata[(r['domain'],r['class_id'])].append(r['sample_id'])
            rng=random.Random(a.split_seed)
            for k,ids in sorted(strata.items()):
                ids.sort(); rng.shuffle(ids); n=max(1,round(len(ids)*.2)); split['source_val']+=ids[:n]; split['source_train']+=ids[n:]
        byid={r['sample_id']:r for r in rr}
        for k,ids in split.items():
            (out/(k+'.ids')).write_text('\n'.join(sorted(ids))+'\n',encoding='utf-8')
            jsonl(out/(k+'.jsonl'),[byid[i] for i in sorted(ids)])
        write_json(out/'source_domain_mapping.json',{d:i for i,d in enumerate(source)})
        write_json(out/'manifest.json',{'dataset':a.dataset,'protocol':a.protocol,'target':target,'source_domains':source,'split_seed':a.split_seed,'data_view':view,'data_hash':sha(data),'label_mapping_hash':sha(data.parent/'label_mapping.json'),'cleaning':'nfc_newline_strip_v1','group_rule':'exact_normalized_text_sha256','id_hashes':{k:sha(out/(k+'.ids')) for k in split}})
    print('splits written',a.dataset,a.protocol)
if __name__=='__main__': main()
