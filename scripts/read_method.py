import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
import pymupdf
pdf=ROOT/'CIRM-FND/CIRM-FND_Method_学术论文初稿.pdf'
doc=pymupdf.open(pdf); out=ROOT/'reports/method'; out.mkdir(exist_ok=True)
text='\n'.join(f'\n--- PAGE {i+1} ---\n'+p.get_text() for i,p in enumerate(doc))
(out/'method.txt').write_text(text,encoding='utf-8')
for i,p in enumerate(doc): p.get_pixmap(matrix=pymupdf.Matrix(1.4,1.4)).save(out/f'page_{i+1}.png')
print(text)
