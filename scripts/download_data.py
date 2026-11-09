import sys,argparse,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
HASHES={'train':'abdf5d89b3481798f602c1943ae674b007aabdac5f9db70c36d1463624844844cd3','val':'16f8b4c3b492cd592720f69ba3a3afdddc1765a3c5d8331386fed9ef82eb2b4a','test':'41f3b3f23e783ed89bd09d25af5388cc0e26848a02f0f8f2eb8684d2eed98cab'}
HASHES['train']='abdf5d89b3481798f602c1943ae674b007aabdac5f9db70c36d1463624844cd3'
def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['weibo21','en3'],required=True); a=p.parse_args()
    dest=ROOT/'data/raw'/a.dataset
    if a.dataset=='weibo21':
        for split,h in HASHES.items(): print(download(f'https://raw.githubusercontent.com/kennqiang/MDFEND-Weibo21/a4da063132ef47c8d66de679e425e6f8833fdf65/data/{split}.pkl',dest/f'{split}.pkl',h),flush=True)
    else:
        print(download('https://raw.githubusercontent.com/ICTMCG/M3FEND/f16b29d43fda59092aa1ff677a81442dda4512f8/data/en/en.zip',dest/'en.zip'),flush=True)
        with zipfile.ZipFile(dest/'en.zip') as z:
            for split in ['train','val','test']:
                names=[n for n in z.namelist() if Path(n).name==split+'.pkl']; assert len(names)==1,names
                (dest/(split+'.pkl')).write_bytes(z.read(names[0]))
if __name__=='__main__': main()
