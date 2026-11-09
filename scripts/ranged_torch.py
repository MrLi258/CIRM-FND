"""Verified official wheel, resumable bounded-memory range transfer."""
import sys,re,urllib.request,concurrent.futures,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
url='https://download-r2.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp311-cp311-win_amd64.whl'
expected='138c66dcd0ed2f07aafba3ed8b7958e2bed893694990e0b4b55b6b2b4a336aa6'
total=3273066072; chunk=8*1024*1024;folder=ROOT/'cache/wheels/torch_parts';folder.mkdir(parents=True,exist_ok=True)
def part(i):
    start=i*chunk;end=min(total,start+chunk)-1;p=folder/f'{i:04d}'
    if p.exists() and p.stat().st_size==end-start+1:return
    for attempt in range(4):
        try:
            request=urllib.request.Request(url+f'?range_part={i}',headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(request,timeout=60) as r:
                assert r.status==206,(r.status,r.headers)
                assert r.headers['Content-Range'].startswith(f'bytes {start}-{end}/'),r.headers
                with open(p.with_suffix('.part'),'wb') as f:
                    while True:
                        b=r.read(1024*1024)
                        if not b:break
                        f.write(b)
            assert p.with_suffix('.part').stat().st_size==end-start+1
            p.with_suffix('.part').replace(p);return
        except Exception:
            if attempt==3:raise
count=(total+chunk-1)//chunk
with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
    for n,_ in enumerate(executor.map(part,range(count))):
        if n%8==0:print('TORCH RANGES',n+1,'/',count,flush=True)
dest=folder.parent/'torch-2.7.1+cu128-cp311-cp311-win_amd64.whl'
with open(dest,'wb') as f:
    for i in range(count):
        with open(folder/f'{i:04d}','rb') as inp:shutil.copyfileobj(inp,f)
assert sha(dest)==expected
print('VERIFIED',dest,flush=True)
