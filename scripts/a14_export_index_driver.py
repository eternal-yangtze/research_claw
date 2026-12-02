"""Export actual lossless containers for the frozen lossy query states."""
import hashlib,json,math,re,sys,zlib
from fractions import Fraction as F
from pathlib import Path
sys.path.insert(0,'/candidate')
import compression
def main():
    packet=json.load(open('/datasets.json'));rows=[];out=Path('/output')
    for row in packet['datasets']:
        name=row['name'];assert re.fullmatch('[a-z0-9_]+',name)
        xs=row['values'];eps=.01*(max(xs)-min(xs));state=compression.build(xs,eps)
        exact=[F(0)];prefix=[0.0];error=F(0)
        for x in xs:
            exact.append(exact[-1]+F(x));prefix.append(prefix[-1]+x);error=max(error,abs(F(prefix[-1])-exact[-1]))
        bound=math.nextafter(float(2*error)+8*math.ulp(max(1.,2*max(map(abs,prefix)))),math.inf)
        raw=dict(prefix=prefix,bound=bound)
        sizes={};digests={}
        for kind,value in [('candidate',state),('exact-prefix',raw)]:
            blob=zlib.compress(json.dumps(value,separators=(',',':'),allow_nan=False).encode(),9)
            restored=json.loads(zlib.decompress(blob));answer=compression.query(restored,0,len(xs),'sum')
            assert abs(F(answer['answer'])-exact[-1])<=F(answer['bound'])
            (out/f'{name}.{kind}.json.zlib').write_bytes(blob)
            sizes[kind]=len(blob);digests[kind]=hashlib.sha256(blob).hexdigest()
        rows.append(dict(dataset=name,n=len(xs),split=row['split'],epsilon=eps,bytes=sizes,sha256=digests,actual_zlib_roundtrip_query_verified=True))
    report=dict(rows=rows,candidate_sha256=hashlib.sha256(open('/candidate/compression.py','rb').read()).hexdigest(),codec='UTF-8 compact JSON -> zlib level9',private_data_included=False)
    (out/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(dict(datasets=len(rows),zlib_roundtrip_passed=True)),flush=True)
if __name__=='__main__':main()
