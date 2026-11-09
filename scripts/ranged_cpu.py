import sys,urllib.request,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
page=urllib.request.urlopen('https://download.pytorch.org/whl/cpu/torch/',timeout=30).read().decode();url=next(u for u in re.findall('href="([^"]+)"',page) if '2.7.1' in u and 'cp311' in u and 'win_amd64' in u);url,hashpart=url.split('#sha256=');request=urllib.request.Request(url,method='HEAD');size=int(urllib.request.urlopen(request,timeout=30).headers['Content-Length']);ranged_download(url,ROOT/'cache/wheels/torch-2.7.1+cpu-cp311-cp311-win_amd64.whl',size,hashpart,workers=8);print('CPU WHEEL VERIFIED',flush=True)
