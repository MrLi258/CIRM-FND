import sys,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.training import code_hash
from common.registry import DIRECTORIES
from common.io import ROOT
key=code_hash();out=ROOT/'reports/code'/f'{key}.zip';out.parent.mkdir(exist_ok=True)
if not out.exists():
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        files=list((ROOT/'common').glob('*.py'))+list((ROOT/'scripts').glob('*.py'))+list((ROOT/'tests').glob('*.py'))+list((ROOT/'configs').rglob('*.yaml'))
        for d in DIRECTORIES.values():files+=list((ROOT/d).glob('*.py'))+list((ROOT/d/'configs').rglob('*.yaml'))
        for p in files:z.write(p,p.relative_to(ROOT))
print(out)
