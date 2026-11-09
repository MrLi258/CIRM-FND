import urllib.request,re,time
u='https://download.pytorch.org/whl/cu128/torch/'
r=urllib.request.urlopen(u,timeout=30).read().decode()
urls=re.findall('href="([^"]*2.7.1[^"]*cp311[^"]*win_amd64[^"]*)',r)
print(urls,flush=True)
for u in urls:
    t=time.time();r=urllib.request.urlopen(u,timeout=30);print(r.status,r.headers.get('Content-Length'),flush=True);print(len(r.read(1024*1024)),time.time()-t,flush=True)
