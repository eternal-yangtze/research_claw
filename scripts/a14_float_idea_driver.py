"""Independent v3 float-quantized cumulative-index evaluator.

New representation, predeclared total-byte objective; v2 records unchanged.
"""
import hashlib,json,math,random,sys,time,traceback
from fractions import Fraction as F
sys.path.insert(0,'/candidate')
import compression
from shared_driver import timed,packed

def evaluate(row,seed):
    xs=row['values'];n=len(xs);epsilon=(max(xs)-min(xs))*.01;rng=random.Random(seed)
    t=time.perf_counter_ns();state=compression.build(list(xs),epsilon);build_ns=time.perf_counter_ns()-t
    state=json.loads(json.dumps(state,allow_nan=False))
    assert set(state)<=set(['prefix','bound','n','metadata'])
    assert len(json.dumps(state.get('metadata',{})))<1024
    ps=state['prefix'];bound=state['bound']
    assert len(ps)==n+1 and ps[0]==0 and all(type(p)is float and math.isfinite(p) for p in ps)
    assert type(bound) in (int,float) and math.isfinite(bound) and bound>=0
    if 'n' in state:assert state['n']==n
    point_error=max(abs(F(x)-(F(ps[i+1])-F(ps[i]))) for i,x in enumerate(xs))
    decoded_error=max(abs(F(x)-F(ps[i+1]-ps[i])) for i,x in enumerate(xs))
    assert max(point_error,decoded_error)<=F(epsilon),'Pointwise reconstruction violation'
    exact=[F(0)];prefix=[0.0];errors=[0.0]
    for x in xs:
        exact.append(exact[-1]+F(x));prefix.append(prefix[-1]+x)
        errors.append(math.nextafter(float(abs(F(prefix[-1])-exact[-1])),math.inf))
    residuals=[F(p)-truth for p,truth in zip(ps,exact)]
    assert max(residuals)-min(residuals)<=F(bound),'Global residual certificate too small'
    assert max(map(abs,residuals))>F(epsilon)*F(.0001),'Raw prefix baseline cannot masquerade as lossy idea'
    rawbound=math.nextafter(2*max(errors)+4*math.ulp(max(1.0,max(map(abs,prefix)))),math.inf)
    def strong(l,r,k):
        v=prefix[r]-prefix[l]
        if k=='mean':return {'answer':v/(r-l),'bound':rawbound/(r-l)+math.ulp(v/(r-l))}
        return {'answer':v,'bound':rawbound}
    def certified(l,r,k):
        v=prefix[r]-prefix[l];b=math.nextafter(errors[r]+errors[l]+math.ulp(v),math.inf)
        if k=='mean':v/=r-l;b=math.nextafter(b/(r-l)+math.ulp(v),math.inf)
        return {'answer':v,'bound':b}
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
    ratio=perf['compressed_candidate']['p95_ns']/best
    baseline_bytes=packed(dict(prefix=prefix,roundoff=rawbound,n=n));candidate_bytes=packed(state)
    return dict(dataset=row['name'],split=row['split'],n=n,epsilon=epsilon,valid=True,checked_queries=len(pairs)*2,pointwise_max_error=float(point_error),decoded_pointwise_max_error=float(decoded_error),max_query_error=worst,materially_lossy=True,build_ns=build_ns,performance=perf,latency_ratio_to_strongest=ratio,speedup_vs_certified_prefix=1/ratio,speedup_vs_scan=perf['raw_scan']['p95_ns']/perf['compressed_candidate']['p95_ns'],sizes=dict(candidate_zlib_json=candidate_bytes,prefix_zlib_json=baseline_bytes,ratio=candidate_bytes/baseline_bytes,raw_float64=n*8,python_resident_bytes_not_compressed=True),target_met=ratio<=1/1.05,approach_target_met=ratio<=1.25 and candidate_bytes<=baseline_bytes,query_hash=hashlib.sha256(json.dumps(queries).encode()).hexdigest())

def main():
    packet=json.load(open('/datasets.json'));rows=[];failures=[]
    for row in packet['datasets']:
        if row['split']!=sys.argv[1]:continue
        try:rows.append(evaluate(row,packet['seed']))
        except Exception:failures.append(dict(dataset=row['name'],error=traceback.format_exc()))
    valid=not failures and bool(rows);empirical=[r for r in rows if not r['dataset'].startswith('synthetic')]
    total=sum(r['sizes']['candidate_zlib_json'] for r in empirical)/max(1,sum(r['sizes']['prefix_zlib_json'] for r in empirical))
    report=dict(valid=valid,rows=rows,failures=failures,target_met=valid and bool(empirical) and all(r['target_met'] for r in empirical),approach_target_met=valid and bool(empirical) and total<=.8 and all(r['approach_target_met'] for r in empirical),empirical_total_persisted_size_ratio=total,candidate_sha256=hashlib.sha256(open('/candidate/compression.py','rb').read()).hexdigest(),candidate_method_id='lossy_float_cumulative_index_v3',full_research_complete=False)
    print(json.dumps(report,allow_nan=False))
if __name__=='__main__':main()
