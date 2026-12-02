"""Post-selection compression comparators; never feed confirmation into revision."""
import hashlib,importlib.util,json,math,random,sys,traceback
from fractions import Fraction as F
sys.path.insert(0,'/candidate')
import compression
from shared_driver import timed,packed
from legacy_audit import paa,paa_query

def main():
    spec=importlib.util.spec_from_file_location('prior_pla','/pla/compression.py');pla=importlib.util.module_from_spec(spec);spec.loader.exec_module(pla)
    packet=json.load(open('/datasets.json'));rows=[];errors=[]
    for row in packet['datasets']:
        try:
            xs=row['values'];n=len(xs);eps=.01*(max(xs)-min(xs));rng=random.Random(8129)
            exact=[F(0)];raw=[0.0];err=[0.0]
            for x in xs:
                exact.append(exact[-1]+F(x));raw.append(raw[-1]+x);err.append(math.nextafter(float(abs(F(raw[-1])-exact[-1])),math.inf))
            bound=math.nextafter(2*max(err)+4*math.ulp(max(1.0,max(map(abs,raw)))),math.inf)
            def strong(l,r,k):
                v=raw[r]-raw[l]
                if k=='mean':return {'answer':v/(r-l),'bound':bound/(r-l)+math.ulp(v/(r-l))}
                return {'answer':v,'bound':bound}
            def scan(l,r,k):
                v=math.fsum(xs[l:r]);b=math.ulp(v)
                if k=='mean':v/=r-l;b=b/(r-l)+math.ulp(v)
                return {'answer':v,'bound':math.nextafter(b,math.inf)}
            methods={'optimized_certified_prefix':strong,'fsum_scan_with_roundoff':scan};sizes={'optimized_certified_prefix':packed(dict(prefix=raw,roundoff=bound,n=n))}
            states={}
            for name,build,query in [('bounded_piecewise_constant',paa,paa_query),('prior_optimized_PLA',pla.build,pla.query),('selected_lossy_float_index',compression.build,compression.query)]:
                state=json.loads(json.dumps(build(list(xs),eps),allow_nan=False));states[name]=state
                methods[name]=lambda l,r,k,s=state,f=query:f(s,l,r,k);sizes[name]=packed(state)
                if 'segments' in state:
                    position=0
                    for segment in state['segments']:
                        l,r=segment['start'],segment['end'];assert l==position and l<r<=n
                        for i in range(l,r):assert abs(F(xs[i])-(F(segment['a'])*(i-l)+F(segment['b'])))<=F(eps)
                        position=r
                    assert position==n
            queries=[(0,n,'sum'),(0,n,'mean')]
            for _ in range(1022):
                l=rng.randrange(n);queries.append((l,rng.randrange(l+1,n+1),rng.choice(('sum','mean'))))
            for name,fn in methods.items():
                for l,r,k in queries:
                    result=fn(l,r,k);truth=(exact[r]-exact[l])/(r-l if k=='mean' else 1)
                    assert abs(F(result['answer'])-truth)<=F(result['bound']),f'{name} certificate failure'
            perf={name:timed(methods[name],queries) for name in sorted(methods,key=lambda k:hashlib.sha256(k.encode()).hexdigest())}
            rows.append(dict(dataset=row['name'],n=n,split=row['split'],epsilon=eps,valid=True,checked_queries=len(queries)*len(methods),performance=perf,persisted_zlib_json_bytes=sizes,segments={name:len(state['segments']) for name,state in states.items() if 'segments' in state}))
        except Exception:errors.append(dict(dataset=row['name'],error=traceback.format_exc()))
    print(json.dumps(dict(valid=not errors,rows=rows,errors=errors,scope='post-selection supplemental audit, no code or selection tuning; frozen primary results remain unchanged',candidate_sha256=hashlib.sha256(open('/candidate/compression.py','rb').read()).hexdigest(),pla_sha256=hashlib.sha256(open('/pla/compression.py','rb').read()).hexdigest(),baseline_definition='greedy max-error bounded piecewise-constant representation (not fixed-block PAA); previous independently tested optimized PLA; strongest global-bound certified prefix; fsum scan with numerical roundoff. NeaTS not reproduced.')))
if __name__=='__main__':main()
