import sys,argparse,unicodedata,hashlib,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
MAP={'科技':'science','军事':'military','教育考试':'education','灾难事故':'disasters','政治':'politics','医药健康':'health','财经商业':'finance','文体娱乐':'entertainment','社会生活':'society'}
COUNTS={'science':[143,93],'military':[121,222],'education':[243,248],'disasters':[185,591],'politics':[306,546],'health':[485,515],'finance':[959,362],'entertainment':[1000,440],'society':[1198,1471]}
def main():
    import pandas as pd,numpy as np
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['weibo21','en3'],required=True); p.add_argument('--keep-reference-features',action='store_true'); a=p.parse_args()
    base=ROOT/'data/processed'/a.dataset; ref=[]; quarantine=[]; side={}; fields={}; nraw=0
    for split in ['train','val','test']:
        raw=pd.read_pickle(ROOT/'data/raw'/a.dataset/(split+'.pkl')); print(split,raw.shape,list(raw.columns),flush=True); nraw+=len(raw)
        for i,(_,r) in enumerate(raw.iterrows()):
            sid=f'{a.dataset}:released_v1:{split}:{i}'; domain=MAP.get(r.category) if a.dataset=='weibo21' else str(r.category).lower()
            if not domain or not isinstance(r.content,str) or not r.content.strip() or r.label not in [0,1]: quarantine.append({'sample_id':sid,'reason':'unknown_domain_or_invalid_record'}); continue
            txt=r.content; norm=unicodedata.normalize('NFC',txt.replace('\r\n','\n').replace('\r','\n')).strip(); h=hashlib.sha256(norm.encode()).hexdigest()
            ref.append(dict(sample_id=sid,text=txt,normalized_text=norm,label_raw=int(r.label),class_id=int(r.label),label_fake=int(r.label),domain_raw=str(r.category),domain=domain,original_split=split,text_sha256=h,group_id=h,dataset_version=a.dataset+'_released_v1'))
            if a.dataset=='en3':
                aux={}
                for k in raw.columns:
                    if k in ['content','label','category']: continue
                    try:
                        v=np.asarray(r[k],dtype=np.float32)
                        if v.ndim and np.isfinite(v).all(): aux[k]=v.tolist(); fields[k]=list(v.shape)
                    except (ValueError,TypeError): pass
                side[sid]=aux
    counts={d:[sum(r['domain']==d and r['label_raw']==y for r in ref) for y in [0,1]] for d in sorted({r['domain'] for r in ref})}
    if a.dataset=='weibo21': assert counts==COUNTS,(counts,COUNTS)
    groups=collections.defaultdict(list)
    for r in ref: groups[r['group_id']].append(r)
    dg=[]; dedup=[]
    for group,items in sorted(groups.items()):
        conflict=len({r['class_id'] for r in items})>1; cross=len({r['domain'] for r in items})>1
        if conflict or cross:
            quarantine.extend({'sample_id':r['sample_id'],'reason':'conflicting_label' if conflict else 'cross_domain_duplicate','group_id':group} for r in items); continue
        r=dict(sorted(items,key=lambda x:x['sample_id'])[0]); r['text']=r.pop('normalized_text'); r['merged_source_ids']=[x['sample_id'] for x in items]; dg.append(r)
        if len(items)>1: dedup.append({'group_id':group,'members':r['merged_source_ids']})
    jsonl(base/'reference_records.jsonl',ref); jsonl(base/'dg_records.jsonl',dg); jsonl(base/'quarantine.jsonl',quarantine); jsonl(base/'dedup_report.jsonl',dedup)
    if side: jsonl(base/'auxiliary_sidecar.jsonl',[{'sample_id':k,**v} for k,v in side.items()])
    mapping={'raw_to_fake':{'0':0,'1':1},'verified':True,'evidence':'MDFEND Table 1 exact domain counts' if a.dataset=='weibo21' else 'M3FEND paper section 3.1 and fixed loader direct integer labels','source':'https://arxiv.org/pdf/2201.00987' if a.dataset=='weibo21' else 'https://www.cs.emory.edu/~kshu5/files/TKDE_M3FEND.pdf'}
    write_json(base/'label_mapping.json',mapping); write_json(base/'data_audit.json',{'raw':nraw,'reference':len(ref),'dg':len(dg),'quarantine':len(quarantine),'counts':counts,'auxiliary_shapes':fields,'near_duplicate_policy':'audit pending; no near-duplicate removal','reference_hash':sha(base/'reference_records.jsonl'),'dg_hash':sha(base/'dg_records.jsonl')})
    pd.DataFrame([{'domain':d,'real':v[0],'fake':v[1]} for d,v in counts.items()]).to_csv(base/'domain_label_counts.csv',index=False)
    print('Prepared',a.dataset,len(ref),len(dg),fields)
if __name__=='__main__': main()
