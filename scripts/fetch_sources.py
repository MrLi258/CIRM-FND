import sys,argparse,urllib.request,zipfile,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
SOURCES={'MDFEND':('kennqiang/MDFEND-Weibo21','a4da063132ef47c8d66de679e425e6f8833fdf65'),'M3FEND':('ICTMCG/M3FEND','f16b29d43fda59092aa1ff677a81442dda4512f8'),'DEAR':('PuXiao06/DEAR','dce8ec832c86076aec67b3f4dc60ea0dfa21cb77'),'MERMAID':('fsp22/mermaid','575a7d4f0bb079904cbdd21acf722a15d0d0126f')}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest'); a=p.parse_args(); audit=[]
    for name,(repo,commit) in SOURCES.items():
        try:
            lock=ROOT/'third_party'/name/'SOURCE.json'
            if lock.exists(): audit.append(read_json(lock)); continue
            if not commit:
                req=urllib.request.Request(f'https://api.github.com/repos/{repo}/commits/HEAD',headers={'User-Agent':'research'})
                commit=json.load(urllib.request.urlopen(req,timeout=60))['sha']
            archive=ROOT/'third_party'/(name+'.zip')
            info=download(f'https://codeload.github.com/{repo}/zip/{commit}',archive)
            with zipfile.ZipFile(archive) as z:
                for n in z.namelist():
                    parts=Path(n).parts[1:]
                    if not parts or n.endswith('/') or parts[0]=='data': continue
                    if '..' in parts: raise ValueError(n)
                    out=ROOT/'third_party'/name/Path(*parts); out.parent.mkdir(parents=True,exist_ok=True); out.write_bytes(z.read(n))
            info.update(repository='https://github.com/'+repo,commit=commit,license_files=[str(x.relative_to(ROOT)) for x in (ROOT/'third_party'/name).rglob('*LICENSE*')]); write_json(lock,info); audit.append(info)
        except Exception as e: audit.append({'name':name,'error':repr(e)}); print(name,repr(e),flush=True)
    write_json(ROOT/'reports/source_audit.json',audit)
    (ROOT/'reports/SOURCE_AUDIT.md').write_text('# Author source audit\n\n'+json.dumps(audit,indent=2),encoding='utf-8')
if __name__=='__main__': main()
