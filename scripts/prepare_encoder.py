import sys,argparse,urllib.request,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
def main():
    p=argparse.ArgumentParser(); p.add_argument('--language',choices=['zh','en'],required=True); a=p.parse_args(); repo={'zh':'hfl/chinese-roberta-wwm-ext','en':'FacebookAI/roberta-base'}[a.language]
    lockpath=ROOT/'pretrained/encoders.lock.json'; locks=read_json(lockpath) if lockpath.exists() else {}
    api=json.load(urllib.request.urlopen('https://huggingface.co/api/models/'+repo+'?blobs=true',timeout=60)); rev=locks.get(a.language,{}).get('revision',api['sha']); dest=ROOT/'pretrained'/a.language
    names=[x['rfilename'] for x in api['siblings']]; needed=['config.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','vocab.json','merges.txt','tokenizer.json']; needed=[n for n in needed if n in names]; needed+=['model.safetensors' if 'model.safetensors' in names else 'pytorch_model.bin']
    assets={}
    for n in needed:
        url=f'https://huggingface.co/{repo}/resolve/{rev}/{n}?download=true';meta=next(x for x in api['siblings'] if x['rfilename']==n)
        if 'lfs' in meta:
            ranged_download(url,dest/n,meta['lfs']['size'],meta['lfs']['sha256']);info={'sha256':sha(dest/n),'bytes':(dest/n).stat().st_size}
        else:info=download(url,dest/n)
        assets[n]=info['sha256'];print(n,info['bytes'],flush=True)
    locks=read_json(lockpath) if lockpath.exists() else {}
    locks[a.language]={'repo':repo,'revision':rev,'path':str(dest.relative_to(ROOT)),'assets':assets}; write_json(lockpath,locks)
    from transformers import AutoModel,AutoTokenizer
    m=AutoModel.from_pretrained(dest,local_files_only=True); t=AutoTokenizer.from_pretrained(dest,local_files_only=True)
    print('REAL PRETRAINED LOADED',repo,rev,sum(v.numel() for v in m.parameters()),len(t))
if __name__=='__main__': main()
