import sys,argparse,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.parse_args();checked=[]
    for manifest in (ROOT/'data/splits').rglob('manifest.json'):
        m=read_json(manifest);p=manifest.parent;split={name:rows(p/(name+'.jsonl')) for name in m['id_hashes']}
        for name,h in m['id_hashes'].items():
            assert sha(p/(name+'.ids'))==h
            assert {r['sample_id'] for r in split[name]}==set((p/(name+'.ids')).read_text().splitlines())
        if m['protocol']!='upstream_seen_domain':
            for field in ['sample_id','group_id']:
                tr,va,te=[{r[field] for r in split[k]} for k in ['source_train','source_val','target_test']];assert not tr&va and not tr&te and not va&te,(manifest,field)
            assert all(r['domain']!=m['target'] for k in ['source_train','source_val'] for r in split[k])
            assert all(r['domain']==m['target'] for r in split['target_test'])
        else:
            for k,original in [('source_train','train'),('source_val','val'),('target_test','test')]:assert all(r['original_split']==original for r in split[k])
        checked.append({'dataset':m['dataset'],'protocol':m['protocol'],'target':m['target'],'counts':{k:len(v) for k,v in split.items()},'passed':True})
    write_json(ROOT/'reports/PROTOCOL_CHECK.json',{'returncode':0,'passed':True,'manifests':checked,'target_model_scores_accessed':False});print('Protocol audit passed:',len(checked),'manifests')
if __name__=='__main__':main()
