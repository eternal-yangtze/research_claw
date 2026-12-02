"""Download official CPU wheel in verified ranges when full streaming stalls.

Checks the whole file against the SHA256 from the official PyTorch index.
"""
import concurrent.futures,hashlib,re,urllib.parse,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/desktop-assets/wheels'
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    index=urllib.request.urlopen('https://download.pytorch.org/whl/cpu/torch/',timeout=30).read().decode()
    links=re.findall(r'href="([^"]+)"',index)
    link=next(link for link in links if 'torch-2.15.0%2Bcpu-cp312-cp312-win_amd64.whl' in link)
    url,_,fragment=link.partition('#');expected=urllib.parse.parse_qs(fragment)['sha256'][0]
    name=urllib.parse.unquote(url.rsplit('/',1)[1]);target=OUT/name
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==expected:print('Verified cached CPU wheel');return
    request=urllib.request.Request(url,headers={'Range':'bytes=0-0'})
    with urllib.request.urlopen(request,timeout=30) as response:
        size=int(response.headers['Content-Range'].rsplit('/',1)[1]);response.read()
    chunk=4*1024*1024
    def fetch(start):
        end=min(size-1,start+chunk-1)
        with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'}),timeout=90) as response:
            assert response.status==206 and response.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
            data=response.read();assert len(data)==end-start+1;return start,data
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:parts=sorted(pool.map(fetch,range(0,size,chunk)))
    data=b''.join(data for _,data in parts)
    assert len(data)==size and hashlib.sha256(data).hexdigest()==expected,'Official wheel checksum mismatch'
    target.write_bytes(data);print(f'Official CPU wheel SHA256 verified: {expected}; {size} bytes',flush=True)
if __name__=='__main__':main()
