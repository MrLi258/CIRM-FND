"""Inspect the actual exported SVG/PDF/HTML files and build visual-review sheets."""
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf as fitz
from common.io import ROOT,read_json,write_json,sha
from common.training import code_hash

FOLDER=ROOT/'docs/architecture'
NS={'s':'http://www.w3.org/2000/svg'}


def main():
    manifest=read_json(FOLDER/'SOURCE_MANIFEST.json')
    assert code_hash()==manifest['training_code_hash']
    assert all(sha(ROOT/name)==digest for name,digest in manifest['files'].items())
    index=read_json(FOLDER/'diagrams.json')
    qa=read_json(FOLDER/'RENDER_QA.json')
    pdf=fitz.open(ROOT/manifest['pdf'])
    assert len(pdf)==len(index)==19
    issues=[];text_nodes=0;module_count=0;links=0
    for item,page in zip(index,qa['pages']):
        path=(FOLDER/item['svg']).resolve();root=ET.parse(path).getroot()
        assert len(root.findall('s:polygon',NS))==len(item['edges'])
        groups={g.attrib['id']:g for g in root.findall('s:g',NS)}
        for n in item['nodes']:
            module_count+=1;g=groups[n['id']];rect=g.find('s:rect',NS)
            x,y,w,h=[float(rect.attrib[k]) for k in ('x','y','width','height')]
            for t in g.findall('s:text',NS):
                text_nodes+=1;s=t.text or '';fs=float(t.attrib['font-size']);tx=float(t.attrib['x']);ty=float(t.attrib['y'])
                font=fitz.Font('cour' if t.attrib.get('font-family')=='Courier' else ('hebo' if t.attrib.get('font-weight')=='bold' else 'helv'))
                end=tx+font.text_length(s,fontsize=fs)
                if end>x+w-8 or tx<x or ty>y+h or ty-fs<y:
                    issues.append(dict(diagram=item['key'],module=n['id'],text=s,box=[x,y,w,h],end=end))
            p=pdf[page['pdf_page']-1]
            assert n['title'] in p.get_text(),(item['key'],n['title'])
        # Every routed edge avoids unrelated module interiors.
        boxes={k:fitz.Rect(x+1,y+1,x+w-1,y+h-1) for k,(x,y,w,h) in page['geometry']['nodes'].items()}
        for edge in page['geometry']['edges']:
            for start,end in zip(edge['points'],edge['points'][1:]):
                segment=fitz.Rect(min(start[0],end[0])-.1,min(start[1],end[1])-.1,max(start[0],end[0])+.1,max(start[1],end[1])+.1)
                for key,box in boxes.items():
                    if key not in (edge['source'],edge['target']) and box.intersects(segment):issues.append(dict(diagram=item['key'],edge=[edge['source'],edge['target']],intersects=key))
    for folder in ROOT.iterdir():
        p=folder/'docs/ARCHITECTURE.md'
        if not p.exists():continue
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            if target.startswith('http'):continue
            links+=1
            if not (p.parent/target).resolve().exists():issues.append(dict(document=str(p),broken_link=target))
    # Contact sheets are generated from the delivered PDF, not the SVG source.
    visual=FOLDER/'review';visual.mkdir(exist_ok=True)
    for offset in range(0,len(pdf),6):
        sheet=fitz.open();canvas=sheet.new_page(width=1320,height=1700)
        for j in range(min(6,len(pdf)-offset)):
            col=j%3;row=j//3;rect=fitz.Rect(col*440+10,row*850+30,(col+1)*440-10,(row+1)*850-12)
            canvas.show_pdf_page(rect,pdf,offset+j,keep_proportion=True)
            canvas.insert_text((col*440+12,row*850+19),f"Sheet {offset+j+1:02d}: {index[offset+j]['key']}",fontsize=11)
        canvas.get_pixmap(matrix=fitz.Matrix(1,1)).save(visual/f'contact_{offset//6+1}.png')
    html=(FOLDER/'index.html').read_text(encoding='utf-8')
    script=re.search(r'<script>(.*?)</script>',html,re.S).group(1)
    (visual/'gallery.js').write_text(script,encoding='utf-8')
    record=dict(passed=not issues,pdf_pages=len(pdf),model_count=12,module_boxes=module_count,
                module_text_lines=text_nodes,local_document_links=links,issues=issues,
                cpu_shape_audit=read_json(FOLDER/'SHAPE_AUDIT.json')['passed'],training_code_unchanged=True,
                svg_arrow_count_matches_edges=True,visual_contact_sheets=4)
    write_json(FOLDER/'DELIVERY_CHECK.json',record)
    print(json.dumps(record,ensure_ascii=False,indent=2))
    assert not issues


if __name__=='__main__':main()
