"""Measure real source encoder extraction; no target reads or cached-H substitutions."""
import sys,time,torch,psutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.training import config,seed_all,device_for,encoder_identity,select_records
from common.io import *
from transformers import AutoTokenizer,AutoModel

def main():
    import argparse
    argparse.ArgumentParser().parse_args();seed_all(2021);results=[];device=device_for('auto')
    for cp in ['ERM/configs/smoke.yaml','MDFEND/configs/smoke.yaml','M3FEND/configs/smoke.yaml']:
        c=config(cp);r=select_records(c,'source_train')[:16];lock=encoder_identity(c);tokenizer=AutoTokenizer.from_pretrained(ROOT/lock['path'],local_files_only=True);m=AutoModel.from_pretrained(ROOT/lock['path'],local_files_only=True,attn_implementation='eager').to(device).eval();m.requires_grad_(False)
        inputs=tokenizer([x['text'] for x in r],padding='max_length',truncation=True,max_length=c['max_length'],return_tensors='pt').to(device)
        torch.cuda.reset_peak_memory_stats(device);torch.cuda.synchronize(device);tick=time.perf_counter()
        for _ in range(3):
            with torch.no_grad():h=m(**inputs).last_hidden_state*inputs.attention_mask.unsqueeze(-1);stored=h.half().cpu()
        torch.cuda.synchronize(device)
        row={'dataset':c['dataset'],'max_length':c['max_length'],'batch_size':len(r),'encoder_revision':lock['revision'],'steps':3,'seconds_per_batch':(time.perf_counter()-tick)/3,'peak_allocated_gib':torch.cuda.max_memory_allocated(device)/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved(device)/2**30,'free_vram_gib':torch.cuda.mem_get_info(device)[0]/2**30,'ram_gib':psutil.Process().memory_info().rss/2**30,'compute_dtype':'float32','storage_dtype':'float16','sample_ids':[x['sample_id'] for x in r]}
        assert row['peak_reserved_gib']<12 and row['free_vram_gib']>=2 and row['ram_gib']<12
        results.append(row);del m,h,stored,inputs;torch.cuda.empty_cache();print(c['dataset'],c['max_length'],row['peak_reserved_gib'],flush=True)
    write_json(ROOT/'reports/ENCODER_RESOURCE_PROBE.json',{'passed':True,'probes':results,'target_accessed':False})
if __name__=='__main__':main()
