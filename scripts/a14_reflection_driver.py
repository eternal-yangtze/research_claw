"""Independent no-network correctness/storage/latency evaluation of static PLA.

Development and confirmation partitions are declared before model execution.
No candidate gets confirmation data or confirmation failures as tuning input.
"""
import json,math,random,statistics,sys,time,hashlib,struct,traceback
from fractions import Fraction
sys.path.insert(0,'/candidate')
import compression

def timed(fn,queries):
    for q in queries:fn(*q)
    batches=[]
    for repeat in range(9):
        # Fixed rotated ordering mitigates first-path and drifting clock effects.
        order=queries[repeat:]+queries[:repeat]
        ns=[]
        for q in order:
            t=time.perf_counter_ns();fn(*q);ns.append(time.perf_counter_ns()-t)
        batches.append(sorted(ns)[math.ceil(.95*len(ns))-1])
    return dict(p95_ns=statistics.median(batches),repeat_p95_ns=batches,repeats=9)

def evaluate(row,epsilon,seed):
    values=row['values'];n=len(values);rng=random.Random(seed)
    t=time.perf_counter_ns();state=compression.build(list(values),epsilon);build_ns=time.perf_counter_ns()-t
    state=json.loads(json.dumps(state,allow_nan=False))
    # Candidate must remain a segment-only representation (no raw prefix hidden in state).
    assert set(state)<=set(['segments','ends','prefix','epsilon','n','roundoff','metadata']), 'Undeclared state fields'
    assert len(state.get('ends',[]))<=len(state['segments'])
    assert len(state.get('prefix',[]))<=len(state['segments'])+1
    assert len(json.dumps(state.get('metadata',{})))<2048
    for field in ('n','epsilon','roundoff'):
        if field in state:assert type(state[field]) in (int,float), 'Scalar state field required'
    assert all(type(v) in (int,float) and math.isfinite(v) for v in state.get('prefix',[]))
    assert all(type(v)is int for v in state.get('ends',[]))
    position=0;exact=[Fraction(0)];rawprefix=[0.0];prefix_error=[0.0]
    for x in values:
        exact.append(exact[-1]+Fraction(x));rawprefix.append(rawprefix[-1]+x)
        err=abs(Fraction(rawprefix[-1])-exact[-1]);f=float(err)
        prefix_error.append(math.nextafter(f,math.inf) if Fraction(f)<err else f)
    for s in state['segments']:
        assert set(s)=={'start','end','a','b'}
        l,r=s['start'],s['end'];assert type(l)is int and type(r)is int and l==position and l<r<=n
        for i in range(l,r):
            assert abs(Fraction(values[i])-(Fraction(s['a'])*(i-l)+Fraction(s['b'])))<=Fraction(epsilon)
            assert abs(Fraction(values[i])-Fraction(s['a']*(i-l)+s['b']))<=Fraction(epsilon)
        position=r
    assert position==n
    # Exact oracle covers ALL ranges for short public data, adversarial boundaries + random otherwise.
    pairs={(0,n),(0,1),(n-1,n)}
    if n<=320:pairs.update((l,r) for l in range(n) for r in range(l+1,n+1))
    for s in state['segments']:
        for l in (max(0,s['start']-1),s['start'],max(0,s['end']-1)):
            pairs.add((l,min(n,max(l+1,s['end']))))
    for _ in range(2000):
        l=rng.randrange(n);pairs.add((l,rng.randrange(l+1,n+1)))
    worst=0;bound_ratio=0
    for l,r in sorted(pairs):
        for kind in ('sum','mean'):
            out=compression.query(state,l,r,kind)
            assert set(out)=={'answer','bound'}
            answer,bound=out['answer'],out['bound']
            assert math.isfinite(answer) and math.isfinite(bound) and bound>=0
            truth=exact[r]-exact[l]
            if kind=='mean':truth/=r-l
            error=abs(Fraction(answer)-truth)
            assert error<=Fraction(bound),f'Certificate violation {l,r,kind,float(error),bound}'
            # Fixed numerical allowance is separate from original-unit approximation budget.
            budget=epsilon*(r-l) if kind=='sum' else epsilon
            assert bound<=budget+1e-7*max(1,abs(float(truth))), 'Certificate too loose for declared target'
            worst=max(worst,float(error));bound_ratio=max(bound_ratio,bound/(budget+1e-12))
    queries=[]
    for _ in range(512):
        l=rng.randrange(n);queries.append((l,rng.randrange(l+1,n+1),rng.choice(('sum','mean'))))
    def scan(l,r,k):
        value=math.fsum(values[l:r]);return value if k=='sum' else value/(r-l)
    def prefix(l,r,k):
        value=rawprefix[r]-rawprefix[l];return value if k=='sum' else value/(r-l)
    def certified_prefix(l,r,k):
        value=rawprefix[r]-rawprefix[l];bound=math.nextafter(prefix_error[r]+prefix_error[l]+math.ulp(value),math.inf)
        if k=='mean':value/=r-l;bound=math.nextafter(bound/(r-l)+math.ulp(value),math.inf)
        return {'answer':value,'bound':bound}
    def candidate(l,r,k):return compression.query(state,l,r,k)
    funcs={'raw_scan_fsum':scan,'raw_prefix_float':prefix,'certified_raw_prefix':certified_prefix,'compressed':candidate}
    perf={name:timed(funcs[name],queries) for name in sorted(funcs,key=lambda name:hashlib.sha256((name+str(seed)).encode()).hexdigest())}
    # Operational on-disk sizes use SAME lossless container (zlib-compressed JSON) plus logical sizes.
    import zlib
    state_bytes=len(zlib.compress(json.dumps(state,separators=(',',':'),allow_nan=False).encode(),9))
    raw_binary=struct.pack('<'+'d'*n,*values)
    logical_bytes=len(state['segments'])*32+len(state.get('prefix',[]))*8+len(state.get('ends',[]))*8+32
    return dict(dataset=row['name'],split=row['split'],n=n,epsilon=epsilon,segments=len(state['segments']),
        valid=True,checked_queries=2*len(pairs),max_query_error=worst,build_ns=build_ns,
        sizes=dict(state_zlib_json=state_bytes,raw_float64=8*n,raw_zlib_float64=len(zlib.compress(raw_binary,9)),
            segment_logical_bytes=logical_bytes,logical_size_is_estimate=True,raw_prefix_plus_series_float64=8*(2*n+1)),
        performance=perf,speedup_vs_scan=perf['raw_scan_fsum']['p95_ns']/perf['compressed']['p95_ns'],
        speedup_vs_certified_prefix=perf['certified_raw_prefix']['p95_ns']/perf['compressed']['p95_ns'],
        fallback_rate=0,query_hash=hashlib.sha256(json.dumps(queries).encode()).hexdigest())

def main():
    packet=json.load(open('/datasets.json'));rows=[];failures=[]
    for row in packet['datasets']:
        if row['split']!=sys.argv[1]:continue
        eps=(max(row['values'])-min(row['values']))*.01
        try:rows.append(evaluate(row,eps,packet['seed']))
        except Exception:failures.append(dict(dataset=row['name'],error=traceback.format_exc()))
    report=dict(valid=not failures and bool(rows),rows=rows,failures=failures,split=sys.argv[1],
        candidate_sha256=hashlib.sha256(open('/candidate/compression.py','rb').read()).hexdigest(),
        target_met=False,full_research_complete=False,scope='static_single_series_range_sum_mean',
        baseline_definition='raw fsum scan; strong O(1) raw prefix; conservative certified raw prefix. All preprocess offline, no updates during queries.',
        numeric_allowance='1e-7*max(1,abs(exact_query)) separate from approximation epsilon*n/epsilon',
        primary_target='valid and compressed p95 at least 5% faster than certified prefix on every public dataset in split; no hidden raw state',
        secondary_target='compressed p95 at least 20% faster than scan; storage tradeoff reported without fabricated threshold')
    report['target_met']=report['valid'] and all(r['speedup_vs_certified_prefix']>=1.05 for r in rows if not r['dataset'].startswith('synthetic'))
    report['scan_target_met']=report['valid'] and all(r['speedup_vs_scan']>=1.2 for r in rows if not r['dataset'].startswith('synthetic'))
    print(json.dumps(report,allow_nan=False))
if __name__=='__main__':main()
