"""Independent task-adapted range-query evaluation; standard library only.

Run inside a networkless resource-limited container. Candidate is untrusted.
No candidate-supplied performance/correctness verdict is accepted.
"""
import array,base64,hashlib,importlib.util,json,math,random,statistics,struct,sys,time,traceback
from fractions import Fraction as F

def resident(value,seen=None):
    seen=set() if seen is None else seen
    if id(value) in seen:return 0
    seen.add(id(value));size=sys.getsizeof(value)
    if isinstance(value,dict):size+=sum(resident(k,seen)+resident(v,seen) for k,v in value.items())
    elif isinstance(value,(tuple,list)):size+=sum(resident(v,seen) for v in value)
    return size

def encode(value):
    if isinstance(value,(bytes,bytearray)):return {'binary':base64.b64encode(value).decode()}
    if isinstance(value,array.array):return {'typecode':value.typecode,'binary':base64.b64encode(value.tobytes()).decode()}
    raise TypeError(type(value).__name__)

def baseline(xs,epsilon,mode):
    if mode=='fixed_quantized' and epsilon==0:
        return baseline(xs,epsilon,'raw_prefix')
    exact=[F(0)]
    for x in xs:exact.append(exact[-1]+F(x))
    if mode=='raw_prefix':
        state=array.array('d',(float(p) for p in exact));get=lambda i,values=state:values[i]
    elif mode=='float32_prefix':
        state=array.array('f',(float(p) for p in exact));get=lambda i,values=state:values[i]
        if max(abs(F(xs[i])-(F(get(i+1))-F(get(i)))) for i in range(len(xs)))>F(epsilon):
            raise ValueError('Float32 comparator is infeasible at this point-error constraint')
    elif mode=='fixed_quantized':
        # A strong simple lossy control: minimal standard signed integer width.
        scale=2.**math.floor(math.log2(epsilon/8)) if epsilon else 1.
        ints=[round(p/F(scale)) for p in exact]
        code=next((c for c,bits in [('b',8),('h',16),('i',32),('q',64)] if max(map(abs,ints)) < 2**(bits-1)),None)
        if code is None:return baseline(xs,epsilon,'raw_prefix')
        values=array.array(code,ints);state={'values':values,'scale':scale};get=lambda i:values[i]*scale
    else:raise ValueError(mode)
    errors=[F(get(i))-p for i,p in enumerate(exact)]
    magnitude=max(1.,2*max(abs(get(i)) for i in range(len(exact))))
    bound=math.nextafter(float(max(errors)-min(errors))+16*math.ulp(magnitude),math.inf)
    # Include certificates and shape metadata for every method, not just idea.
    state={'index':state,'bound':bound,'n':len(xs)}
    def query(l,r,k):
        answer=get(r)-get(l)
        return {'answer':answer/(r-l) if k=='mean' else answer,'bound':bound/(r-l) if k=='mean' else bound}
    return state,query

def timing(functions,queries,seed):
    rng=random.Random(seed);samples={k:[] for k in functions}
    for fn in functions.values():
        for q in queries[:100]:fn(*q)
    for _ in range(12):
        order=list(functions);rng.shuffle(order)
        for name in order:
            batches=[];fn=functions[name]
            for offset in range(0,len(queries),64):
                batch=queries[offset:offset+64];start=time.perf_counter_ns()
                for q in batch:fn(*q)
                batches.append((time.perf_counter_ns()-start)/len(batch))
            samples[name].append(sorted(batches)[math.ceil(.95*len(batches))-1])
    return {k:{'p95_batch_ns':statistics.median(v),'repeats':v} for k,v in samples.items()}

def evaluate(module,row,seed):
    xs=row['values'];n=len(xs);epsilon=row.get('epsilon_fraction',.01)*(max(xs)-min(xs));rng=random.Random(seed)
    start=time.perf_counter_ns();state=module.build(list(xs),epsilon);build_ns=time.perf_counter_ns()-start
    # Walk actual resident state; functions, custom objects and hidden global data are forbidden.
    def legal(v):
        if type(v) in (int,float,str,bool,bytes,bytearray,type(None)):return
        if isinstance(v,array.array):return
        if type(v) in (list,tuple):
            for x in v:legal(x)
        elif type(v) is dict:
            for k,x in v.items():legal(k);legal(x)
        else:raise AssertionError('Opaque candidate state')
    legal(state)
    for key,value in vars(module).items():
        if not key.startswith('__') and type(value) in (dict,list,tuple,bytes,bytearray,array.array):
            raise AssertionError('Hidden container module global: '+key)
    assert isinstance(state,dict) and any(isinstance(v,(bytes,bytearray,array.array)) for v in state.values()),'Packed state required'
    assert callable(getattr(module,'endpoint',None)),'Expose endpoint(state,i) for independent mechanism validation'
    exact=[F(0)]
    for x in xs:exact.append(exact[-1]+F(x))
    endpoints=[module.endpoint(state,i) for i in range(n+1)]
    assert all(type(v) in (int,float) and math.isfinite(v) for v in endpoints)
    point=max(abs(F(xs[i])-(F(endpoints[i+1])-F(endpoints[i]))) for i in range(n))
    assert point<=F(epsilon),'Pointwise epsilon violated'
    # Zero-epsilon/constants need not be materially lossy.
    residual=max(abs(F(p)-q) for p,q in zip(endpoints,exact))
    if epsilon:assert residual>F(epsilon)*F(.000001),'Exact baseline masquerading as idea'
    methods={'idea':lambda l,r,k:module.query(state,l,r,k)};states={'idea':state}
    baseline_names=row.get('baseline_names',('raw_prefix','fixed_quantized'))
    for name in baseline_names:
        states[name],methods[name]=baseline(xs,epsilon,name)
    methods['scan']=lambda l,r,k:{'answer':math.fsum(xs[l:r])/(r-l if k=='mean' else 1),'bound':None}
    pairs={(0,n),(0,1),(n-1,n)}
    if n<=160:pairs.update((l,r) for l in range(n) for r in range(l+1,n+1))
    for _ in range(1200):
        l=rng.randrange(n);pairs.add((l,rng.randrange(l+1,n+1)))
    violations=[]
    for l,r in pairs:
        for k in ('sum','mean'):
            truth=(exact[r]-exact[l])/(r-l if k=='mean' else 1)
            for name in ('idea',*baseline_names):
                out=methods[name](l,r,k);answer,bound=out['answer'],out['bound']
                assert math.isfinite(answer) and math.isfinite(bound) and bound>=0
                assert abs(F(answer)-truth)<=F(bound),f'{name}: certificate {l,r,k}'
                assert bound <= epsilon*(r-l if k=='sum' else 1)+1e-7*max(1,abs(float(truth))),f'{name}: accuracy budget'
    before=json.dumps(state,default=encode,sort_keys=True)
    queries=[]
    for _ in range(1024):
        l=rng.randrange(n)
        r=rng.randrange(l+1,min(n,l+32)+1) if row.get('query_mix')=='short' else rng.randrange(l+1,n+1)
        queries.append((l,r,rng.choice(('sum','mean'))))
    perf=timing(methods,queries,seed)
    assert json.dumps(state,default=encode,sort_keys=True)==before,'Query mutated/cached index state'
    sizes={name:resident(value) for name,value in states.items()}
    persisted={name:len(json.dumps(value,default=encode,separators=(',',':')).encode()) for name,value in states.items()}
    fastest=min(perf[k]['p95_batch_ns'] for k in baseline_names)
    ratio=perf['idea']['p95_batch_ns']/fastest;memory=sizes['idea']/sizes['raw_prefix']
    return dict(dataset=row['name'],n=n,epsilon=epsilon,valid=True,checks=len(pairs)*2*3,pointwise_error=float(point),performance=perf,resident=sizes,persisted_base64_json_bytes=persisted,build_ns=build_ns,latency_ratio=ratio,memory_ratio=memory,target_met=ratio<=1.25 and memory<=.8,query_sha256=hashlib.sha256(json.dumps(queries).encode()).hexdigest())

def main():
    spec=importlib.util.spec_from_file_location('compression','/candidate/compression.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    packet=json.load(open('/datasets.json'));rows=[];failures=[]
    for row in packet['datasets']:
        try:rows.append(evaluate(module,row,packet['seed']))
        except Exception:failures.append({'dataset':row['name'],'error':traceback.format_exc()})
    print(json.dumps(dict(valid=bool(rows) and not failures,target_met=bool(rows) and not failures and all(r['target_met'] for r in rows),rows=rows,failures=failures,candidate_sha256=hashlib.sha256(open('/candidate/compression.py','rb').read()).hexdigest()),allow_nan=False))
if __name__=='__main__':main()
