"""Independent exact-oracle evaluation of a revised lossy aggregate index.

Candidate code never receives confirmation values. No network in this runner.
"""
import hashlib,json,math,random,statistics,sys,time,traceback,zlib
from fractions import Fraction as F
sys.path.insert(0,'/candidate')
import compression

def timed(fn,queries):
    for q in queries:fn(*q)
    batches=[]
    for repeat in range(15):
        ns=[]
        for q in queries[repeat:]+queries[:repeat]:
            t=time.perf_counter_ns();fn(*q);ns.append(time.perf_counter_ns()-t)
        batches.append(sorted(ns)[math.ceil(.95*len(ns))-1])
    return dict(p95_ns=statistics.median(batches),repeat_p95_ns=batches)

def packed(value):return len(zlib.compress(json.dumps(value,separators=(',',':'),allow_nan=False).encode(),9))

def evaluate(row,seed):
    xs=row['values'];n=len(xs);epsilon=(max(xs)-min(xs))*.01;rng=random.Random(seed)
    t=time.perf_counter_ns();state=compression.build(list(xs),epsilon);build_ns=time.perf_counter_ns()-t
    state=json.loads(json.dumps(state,allow_nan=False))
    assert set(state)<=set(['quantized_prefix','scale','epsilon','n','roundoff','metadata'])
    assert len(json.dumps(state.get('metadata',{})))<2048
    q=state['quantized_prefix'];scale=state['scale']
    assert len(q)==n+1 and q[0]==0 and all(type(v)is int for v in q)
    assert type(scale) in (float,int) and math.isfinite(scale) and scale>0
    assert state['n']==n and state['epsilon']==epsilon
    assert math.isfinite(state['roundoff']) and state['roundoff']>=0
    point_error=max(abs(F(x)-F(q[i+1]-q[i])*F(scale)) for i,x in enumerate(xs))
    assert point_error<=F(epsilon),'Pointwise reconstruction violates epsilon'
    exact=[F(0)];prefix=[0.0];errors=[0.0]
    for x in xs:
        exact.append(exact[-1]+F(x));prefix.append(prefix[-1]+x)
        errors.append(math.nextafter(float(abs(F(prefix[-1])-exact[-1])),math.inf))
    # Stronger than the legacy per-query error calculation: fixed conservative
    # global sum bound, same dict API, preprocessing excluded for BOTH methods.
    bound=math.nextafter(2*max(errors)+4*math.ulp(max(1.0,max(map(abs,prefix)))),math.inf)
    def strong(l,r,k):
        value=prefix[r]-prefix[l]
        if k=='mean':return {'answer':value/(r-l),'bound':bound/(r-l)+math.ulp(value/(r-l))}
        return {'answer':value,'bound':bound}
    def certified(l,r,k):
        value=prefix[r]-prefix[l];b=math.nextafter(errors[r]+errors[l]+math.ulp(value),math.inf)
        if k=='mean':value/=r-l;b=math.nextafter(b/(r-l)+math.ulp(value),math.inf)
        return {'answer':value,'bound':b}
    def scan(l,r,k):
        v=math.fsum(xs[l:r]);return {'answer':v if k=='sum' else v/(r-l),'bound':None}
    def candidate(l,r,k):return compression.query(state,l,r,k)
    pairs={(0,n),(0,1),(n-1,n)}
    if n<=320:pairs.update((l,r) for l in range(n) for r in range(l+1,n+1))
    for _ in range(3000):
        l=rng.randrange(n);pairs.add((l,rng.randrange(l+1,n+1)))
    worst=0.0
    for l,r in pairs:
        for kind in ('sum','mean'):
            truth=(exact[r]-exact[l])/(r-l if kind=='mean' else 1)
            for fn in (candidate,strong,certified):
                out=fn(l,r,kind);assert set(out)=={'answer','bound'}
                answer,b=out['answer'],out['bound'];assert math.isfinite(answer) and math.isfinite(b) and b>=0
                assert abs(F(answer)-truth)<=F(b),f'Certificate violation {l,r,kind,out,float(truth)}'
                if fn is candidate:
                    assert b<=epsilon*(r-l if kind=='sum' else 1)+1e-7*max(1,abs(float(truth)))
                    worst=max(worst,float(abs(F(answer)-truth)))
    queries=[]
    for _ in range(1024):
        l=rng.randrange(n);queries.append((l,rng.randrange(l+1,n+1),rng.choice(('sum','mean'))))
    funcs={'compressed_candidate':candidate,'optimized_certified_prefix':strong,'legacy_certified_prefix':certified,'raw_scan':scan}
    perf={name:timed(funcs[name],queries) for name in sorted(funcs,key=lambda k:hashlib.sha256((k+str(seed)).encode()).hexdigest())}
    best=min(perf['optimized_certified_prefix']['p95_ns'],perf['legacy_certified_prefix']['p95_ns'])
    candidate_ns=perf['compressed_candidate']['p95_ns'];ratio=candidate_ns/best
    baseline_bytes=packed(dict(prefix=prefix,roundoff=bound,n=n));candidate_bytes=packed(state)
    return dict(dataset=row['name'],split=row['split'],n=n,epsilon=epsilon,pointwise_max_error=float(point_error),max_query_error=worst,checked_queries=len(pairs)*2,valid=True,build_ns=build_ns,performance=perf,latency_ratio_to_strongest=ratio,speedup_vs_certified_prefix=1/ratio,speedup_vs_scan=perf['raw_scan']['p95_ns']/candidate_ns,sizes=dict(candidate_zlib_json=candidate_bytes,prefix_zlib_json=baseline_bytes,ratio=candidate_bytes/baseline_bytes,raw_float64=8*n,python_resident_bytes_not_compressed=True),target_met=ratio<=1/1.05,approach_target_met=ratio<=1.25 and candidate_bytes<=.8*baseline_bytes)

def main():
    packet=json.load(open('/datasets.json'));rows=[];failures=[]
    for row in packet['datasets']:
        if row['split']!=sys.argv[1]:continue
        try:rows.append(evaluate(row,packet['seed']))
        except Exception:failures.append(dict(dataset=row['name'],error=traceback.format_exc()))
    valid=not failures and bool(rows);empirical=[r for r in rows if not r['dataset'].startswith('synthetic')]
    print(json.dumps(dict(valid=valid,rows=rows,failures=failures,target_met=valid and bool(empirical) and all(r['target_met'] for r in empirical),approach_target_met=valid and bool(empirical) and all(r['approach_target_met'] for r in empirical),candidate_sha256=hashlib.sha256(open('/candidate/compression.py','rb').read()).hexdigest(),full_research_complete=False),allow_nan=False))
if __name__=='__main__':main()
