import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--load',action='store_true');a=p.parse_args();locks=read_json(ROOT/'pretrained/encoders.lock.json');results={}
    for lang,entry in locks.items():
        for name,h in entry['assets'].items():assert sha(ROOT/entry['path']/name)==h,(lang,name)
        result={'revision':entry['revision'],'hashes_passed':True,'loaded':False}
        if a.load:
            from transformers import AutoModel,AutoTokenizer
            model,info=AutoModel.from_pretrained(ROOT/entry['path'],local_files_only=True,output_loading_info=True,attn_implementation='eager');tokenizer=AutoTokenizer.from_pretrained(ROOT/entry['path'],local_files_only=True);result.update(loaded=True,parameters=sum(p.numel() for p in model.parameters()),hidden_size=model.config.hidden_size,loading_info=info);assert not [k for k in info['missing_keys'] if 'pooler' not in k];del model
        results[lang]=result
    write_json(ROOT/'reports/ENCODER_CHECK.json',results);print(json.dumps(results,indent=2))
if __name__=='__main__':main()
