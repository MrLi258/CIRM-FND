"""Native vector/Draw.io prototype; no changes to model or experiment code."""
from pathlib import Path
import math, html, json, xml.etree.ElementTree as ET, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'cache/visualization_deps'))
from PIL import Image, ImageDraw, ImageFont
OUT=ROOT/'docs/architecture/prototype_v2';OUT.mkdir(parents=True,exist_ok=True)
W,H=1800,1390;S=2
im=Image.new('RGB',(W*S,H*S),'#f3f6fb');d=ImageDraw.Draw(im)
C={'ink':'#172a45','muted':'#607086','blue':'#245edb','bluebg':'#edf3ff','teal':'#00857c','tealbg':'#e9f6f3','violet':'#7751b8','violetbg':'#f2edfa','amber':'#b56c13','amberbg':'#fff5e6','line':'#d8e1ed','gray':'#f0f3f7'}
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><defs>']
for col in ['ink','muted','blue','teal','violet','amber']:
    svg.append(f'<marker id="{col}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 Z" fill="{C[col]}"/></marker>')
svg.append('</defs><rect width="1800" height="1390" fill="#f3f6fb"/>')
mx=ET.Element('mxfile',host='app.diagrams.net');diagram=ET.SubElement(mx,'diagram',name='CIRM-FND 原型 v2',id='cirm-prototype')
graph=ET.SubElement(diagram,'mxGraphModel',dx='1800',dy='1390',grid='1',gridSize='10',page='1',pageWidth=str(W),pageHeight=str(H))
root=ET.SubElement(graph,'root');ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
counter=0;bounds=[]
def cell(x,y,w,h,value='',style=''):
    global counter
    counter+=1
    c=ET.SubElement(root,'mxCell',id=str(counter+1),parent='1',vertex='1',value=value,style=style)
    ET.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
def rect(x,y,w,h,fill='white',stroke=None,r=14):
    d.rounded_rectangle((x*S,y*S,(x+w)*S,(y+h)*S),radius=r*S,fill=fill,outline=stroke,width=S if stroke else 1)
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke or "none"}"/>')
    cell(x,y,w,h,style=f'rounded=1;arcSize=12;whiteSpace=wrap;fillColor={fill};strokeColor={stroke or "none"};')
def text(x,y,s,size=20,color=None,bold=False,mathfont=False):
    s=s.replace('H̃','H′').replace('g̃','g′').replace('P̃','P′').replace('uⱼ','u_j').replace('∼','~')
    color=color or C['ink']; fontpath='C:/Windows/Fonts/cambria.ttc' if mathfont else ('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc')
    font=ImageFont.truetype(fontpath,int(size*S));bb=d.textbbox((0,0),s,font=font)
    d.text((x*S,y*S-bb[1]),s,font=font,fill=color)
    width=(bb[2]-bb[0])/S;height=(bb[3]-bb[1])/S
    # SVG uses top-aligned glyphs; preserve text as editable text in both exports.
    family='Cambria,serif' if mathfont else 'Microsoft YaHei,Arial,sans-serif'
    svg.append(f'<text x="{x}" y="{y+size*.86}" font-family="{family}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{html.escape(s)}</text>')
    cell(x,y-3,width+8,height+8,html.escape(s),f'text;html=0;strokeColor=none;fillColor=none;align=left;verticalAlign=top;spacing=0;fontFamily={"Cambria" if mathfont else "Microsoft YaHei"};fontSize={size};fontStyle={1 if bold else 0};fontColor={color};')
    bounds.append(dict(text=s,x=x,y=y,w=width,h=height))
def line(points,col='muted',dash=False,arrow=True,width=2):
    xy=[(x*S,y*S) for x,y in points]
    if dash:
        for (x1,y1),(x2,y2) in zip(xy,xy[1:]):
            dist=math.hypot(x2-x1,y2-y1)
            for off in range(0,int(dist),12*S):
                t=off/dist;u=min(1,(off+6*S)/dist)
                d.line((x1+(x2-x1)*t,y1+(y2-y1)*t,x1+(x2-x1)*u,y1+(y2-y1)*u),fill=C[col],width=width*S)
    else:d.line(xy,fill=C[col],width=width*S)
    if arrow:
        x,y=xy[-1];a=math.atan2(y-xy[-2][1],x-xy[-2][0]);p=[(x,y)]
        for z in [-.5,.5]:p.append((x-10*S*math.cos(a+z),y-10*S*math.sin(a+z)))
        d.polygon(p,fill=C[col])
    svg.append(f'<polyline points="{" ".join(f"{x},{y}" for x,y in points)}" fill="none" stroke="{C[col]}" stroke-width="{width}"'+(' stroke-dasharray="6 6"' if dash else '')+(f' marker-end="url(#{col})"' if arrow else '')+'/>')
    global counter
    counter+=1;c=ET.SubElement(root,'mxCell',id=str(counter+1),parent='1',edge='1',style=f'edgeStyle=none;rounded=0;strokeColor={C[col]};strokeWidth={width};endArrow={"block" if arrow else "none"};dashed={int(dash)};')
    g=ET.SubElement(c,'mxGeometry',relative='1',attrib={'as':'geometry'})
    ET.SubElement(g,'mxPoint',x=str(points[0][0]),y=str(points[0][1]),attrib={'as':'sourcePoint'})
    ET.SubElement(g,'mxPoint',x=str(points[-1][0]),y=str(points[-1][1]),attrib={'as':'targetPoint'})
    arr=ET.SubElement(g,'Array',attrib={'as':'points'})
    for x,y in points[1:-1]:ET.SubElement(arr,'mxPoint',x=str(x),y=str(y))
def label(x,y,title,sub,w=190,kind='blue',h=86):
    rect(x,y,w,h,C[kind+'bg'],C[kind],10);text(x+16,y+16,title,23,C[kind],True);text(x+16,y+52,sub,18,C['ink'])
def panel(x,y,w,h,letter,title,subtitle):
    rect(x,y,w,h,'white',C['line'],18)
    rect(x+24,y+24,38,38,C['ink'],r=9);text(x+34,y+30,letter,24,'white',True)
    text(x+76,y+24,title,28,bold=True);text(x+76,y+65,subtitle,18,C['muted'])

text(48,28,'CIRM-FND',44,bold=True)
text(340,38,'从一次预测，到每一项训练目标',30)
text(48,93,'冻结编码器 · 正文输入 · 五专家混合   /   与当前实现对应的结构原型',20,C['muted'])
rect(1510,32,240,44,C['bluebg'],r=22);text(1534,43,'可编辑原型  /  v2',20,C['blue'],True)

# A: shortest possible clean inference, with router and experts visibly parallel.
panel(40,140,1720,420,'A','一条新闻，怎样得到真假预测？','只展示推理所需路径；标签、领域头和反事实分支在训练视图中展开。')
label(76,315,'正文 → 编码器','冻结 / eval',200,'blue')
text(83,416,'输入 ids、a [B,L]',18,C['muted'])
line([(276,358),(326,358)],'blue')
rect(326,314,145,89,C['bluebg'],C['line'],5)
for i in range(4):line([(338,330+i*17),(458,330+i*17)],'blue',arrow=False,width=1)
text(345,277,'Token 表示 H',20,C['blue'],True);text(325,416,'[B,L,768]',20,C['blue'])
line([(471,358),(520,358)],'blue')
label(520,315,'学习掩码 M','768 → 128 → 1',210,'teal')
text(522,416,'M [B,L,1]',20,C['teal']);text(522,449,'Hc = M ⊙ H',23,C['teal'],mathfont=True)
text(741,331,'Hc',18,C['teal']);text(522,483,'Hc [B,L,768]',18,C['muted'])
line([(730,358),(775,358),(775,286),(822,286)],'teal')
line([(775,358),(775,409),(822,409)],'teal')
label(822,247,'池化 → 路由','c [B,768] → g [B,5]',275,'teal',80)
rect(822,365,275,92,C['bluebg'],C['blue'],10);text(839,377,'5 个独立 TextCNN 专家',20,C['blue'],True)
for i in range(5):
    rect(839+i*49,411,40,30,'white',C['blue'],5);text(848+i*49,416,f'E{i+1}',15,C['blue'],True)
text(829,474,'E [B,5,320]',20,C['blue'])
line([(1097,286),(1190,286),(1190,328)],'teal');text(1132,252,'权重 g',18,C['teal'])
line([(1097,409),(1190,409),(1190,385)],'blue')
rect(1145,328,90,57,C['ink'],r=10);text(1165,339,'Σ',32,'white',mathfont=True)
text(1115,439,'z = Σₖ gₖeₖ',23,mathfont=True);text(1130,475,'[B,320]',20,C['muted'])
line([(1235,357),(1325,357)],'blue')
label(1325,315,'分类头','Linear 320 → 1',185,'blue')
line([(1510,357),(1565,357)],'blue')
text(1580,316,'真假概率',23,bold=True);text(1580,356,'p = σ(logit)',22,mathfont=True);text(1580,397,'[B]',20,C['muted'])
text(76,513,'B = batch size    L = 128    a = 有效 Token 掩码；池化与卷积均处理 padding。',18,C['muted'])

# B: explicit reuse, detach and short consistency paths.
panel(40,584,800,714,'B','干预后，路由和预测应保持稳定','两次前向使用同一套参数；扰动分支不再次执行编码器。')
text(72,701,'原样本',19,C['blue'],True)
label(72,739,'H','[B,L,768]',125,'blue',80)
line([(197,779),(241,779)],'blue')
label(241,739,'共享网络 Fθ','mask / router / experts / head',350,'blue',80)
line([(591,779),(650,779)],'blue')
text(664,746,'g [B,5]',22,C['blue']);text(664,784,'P [B,2]',22,C['blue'])
rect(72,857,704,108,C['amberbg'],C['amber'],10)
text(92,872,'从当前源训练 batch 选择 donor',22,C['amber'],True)
text(92,906,'同标签 y，且来自不同源域 d；α ∼ U(0, 0.2)',20)
text(92,937,'H̃ = sg[ Hc + (1−α)Hs + α(1−M)uⱼ ] ⊙ a',21,mathfont=True)
line([(416,819),(416,857)],'muted',dash=True)
line([(133,965),(133,1000)],'violet')
label(72,1000,'H̃','[B,L,768]',125,'violet',80)
line([(197,1040),(241,1040)],'violet')
label(241,1000,'同一个 Fθ','重新计算 mask、路由与预测',350,'violet',80)
line([(591,1040),(650,1040)],'violet')
text(664,1007,'g̃ [B,5]',22,C['violet']);text(664,1045,'P̃ [B,2]',22,C['violet'])
line([(750,763),(798,763),(798,1118),(621,1118),(621,1143)],'muted',dash=True)
line([(700,1083),(700,1100),(430,1100),(430,1143)],'violet')
rect(241,1143,535,69,C['violetbg'],C['violet'],10)
text(260,1157,'sg(g) ↔ g′                 sg(P) ↔ P′',22,C['violet'],mathfont=True)
text(260,1187,'路由一致性 Lr                  预测一致性 Lp',18,C['violet'])
text(72,1236,'sg：停止该输入路径的梯度；Fθ 的共享参数仍参与更新。',18,C['muted'])
text(72,1267,'Hs = (1−M) ⊙ H；uⱼ 为 donor 的池化领域相关特征。',18,C['muted'])

# C: information cards replace the giant loss wiring diagram.
panel(864,584,896,714,'C','六个损失，各自推动什么？','“作用模块”表示直接梯度路径；编码器始终冻结。')
text(888,674,'GRL：前向恒等，反向变号。P = [1−p, p]；带 ′ 表示扰动分支。',17,C['muted'])
cards=[
 ('Lcls','真假分类','BCEWithLogits(logit, y)','权重 1 · 输出标量','mask · 路由 · 专家 · 分类头','blue'),
 ('Ls','保留领域信息','CE(Ds(u), d)','权重 0.1 · u [B,768]','mask · 领域相关分类头','amber'),
 ('La','抑制领域信息','CE(Dc(GRL(c)), d)','权重 0.1 · c [B,768]','mask 反向梯度 · Dc 正常梯度','amber'),
 ('Lr','路由一致性','meanᵥ JS(sg(g), g̃)','权重 1 · g / g̃ [B,5]','扰动侧共享 mask · 路由','violet'),
 ('Lp','预测一致性','meanᵥ JS(sg(P), P̃)','权重 1 · P / P̃ [B,2]','扰动侧 mask · 路由 · 专家 · 分类头','violet'),
 ('Lsp','专家专门化','meanᵢ H(gᵢ) − H(meanᵢ gᵢ)','权重 0.01 · 允许为负','mask · 路由','teal')]
for i,(sym,title,eq,weight,updates,kind) in enumerate(cards):
    x=888+(i%2)*430;y=703+(i//2)*161
    rect(x,y,412,145,C[kind+'bg'],r=10)
    text(x+16,y+13,sym,23,C[kind],True);text(x+88,y+14,title,22,bold=True)
    text(x+16,y+51,eq,22,C['ink'],mathfont=True)
    text(x+16,y+87,weight,17,C['muted'])
    text(x+16,y+115,updates,17,C[kind])
rect(888,1198,842,75,C['ink'],r=10)
text(907,1210,'L = Lcls + s(t) [0.1Ls + 0.1La + Lr + Lp + 0.01Lsp]',24,'white',mathfont=True)
text(907,1247,'第 1 轮仅分类；第 2–3 轮逐步开启辅助项。V = 合法配对样本。',17,'#c9d9f0')

text(48,1327,'阅读顺序  A 预测结构 → B 干预机制 → C 优化目标',20,C['ink'],True)
text(48,1362,'当前实现：matched_frozen_v1  ·  中文 / 英文共享下游结构  ·  领域数 Ds = 8 / 2',17,C['muted'])
text(1310,1330,'蓝：预测    紫：一致性',18,C['muted']);text(1310,1362,'橙：领域监督    sg：停止梯度',18,C['muted'])
svg.append('</svg>');(OUT/'cirm_prototype.svg').write_text(''.join(svg),encoding='utf-8')
im.save(OUT/'cirm_prototype.png')
ET.indent(mx);ET.ElementTree(mx).write(OUT/'cirm_prototype.drawio',encoding='utf-8',xml_declaration=True)
overflow=[b for b in bounds if b['x']+b['w']>W or b['y']+b['h']>H]
assert not overflow,overflow
(OUT/'layout_check.json').write_text(json.dumps(dict(canvas=[W,H],text_items=len(bounds),canvas_text_overflow=overflow,model_code_modified=False),indent=2),encoding='utf-8')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>CIRM-FND · 框架图原型</title><style>body{margin:0;background:#f3f6fb;color:#172a45;font:16px 'Microsoft YaHei',sans-serif}nav{position:sticky;top:0;background:#fff;padding:16px 24px;display:flex;align-items:center;gap:16px;border-bottom:1px solid #d8e1ed}nav b{margin-right:auto}a,button{color:#245edb;background:#edf3ff;border:0;border-radius:6px;padding:9px 14px;text-decoration:none;cursor:pointer;font:inherit}button:focus-visible,a:focus-visible{outline:3px solid #7751b8}main{overflow:auto;padding:16px}img{display:block;width:100%;max-width:1800px;margin:auto}p{padding:0 24px;color:#607086}</style><nav><b>CIRM-FND / 三联图原型</b><button onclick="document.querySelector('img').style.width='1800px';document.querySelector('img').style.maxWidth='none'">原始尺寸</button><button onclick="document.querySelector('img').style.width='100%';document.querySelector('img').style.maxWidth='1800px'">适合宽度</button><a href="cirm_prototype.drawio" download>Draw.io 编辑源</a><a href="cirm_prototype.svg" download>SVG</a><a href="cirm_prototype.png" download>PNG</a></nav><main><img src="cirm_prototype.svg" alt="CIRM-FND预测主流程、干预机制与六项损失三联图"></main><p>本页为版式原型。先评审图形与信息层次；模块展开、损失路径高亮尚未接入。原有图册保留。</p></html>'''
(OUT/'index.html').write_text(page,encoding='utf-8')
print(OUT)
