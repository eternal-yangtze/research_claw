"""Additional frozen-candidate audit: standard constant segments and original PLA.

Never changes the selected model or reopens the closed confirmation for tuning.
"""
import bisect,hashlib,importlib.util,json,math,random,statistics,sys,time,traceback
from fractions import Fraction

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def paa(values,epsilon):
    segments=[];l=0
    while l<len(values):
        low=high=values[l];r=l+1
        while r<len(values) and max(high,values[r])-min(low,values[r])<=2*epsilon:
            low=min(low,values[r]);high=max(high,values[r]);r+=1
        b=float((Fraction(low)+Fraction(high))/2)
        # Roundoff at the feasibility boundary must not turn a valid mathematical fit into an invalid stored coefficient.
        if any(abs(Fraction(x)-Fraction(b))>Fraction(epsilon) for x in values[l:r]):r=l+1;b=values[l]
        segments.append(dict(start=l,end=r,a=0.,b=b));l=r
    prefix=[0.];ends=[]
    for s in segments:prefix.append(prefix[-1]+(s['end']-s['start'])*s['b']);ends.append(s['end'])
    numerical=math.ulp(sum(abs((s['end']-s['start'])*s['b']) for s in segments))*(len(segments)+8)*8
    return dict(segments=segments,prefix=prefix,ends=ends,epsilon=epsilon,roundoff=numerical,n=len(values))

def paa_query(state,l,r,k):
    def p(x):
        if x==state['n']:return state['prefix'][-1]
        i=bisect.bisect_right(state['ends'],x);s=state['segments'][i]
        return state['prefix'][i]+(x-s['start'])*s['b']
    answer=p(r)-p(l);bound=state['epsilon']*(r-l)+state['roundoff']+4*math.ulp(answer)
    if k=='mean':answer/=r-l;bound=bound/(r-l)+math.ulp(answer)
    return dict(answer=answer,bound=math.nextafter(bound,math.inf))

def timed(fn,queries):
    for q in queries:fn(*q)
    runs=[]
    for _ in range(9):
        ns=[]
        for q in queries:
            t=time.perf_counter_ns();fn(*q);ns.append(time.perf_counter_ns()-t)
        runs.append(sorted(ns)[math.ceil(.95*len(ns))-1])
    return dict(p95_ns=statistics.median(runs),repeat_p95_ns=runs)

def main():
    selected=load('selected','/selected/compression.py');old=load('original','/original/compression.py')
    packet=json.load(open('/datasets.json'));rows=[];errors=[]
    for row in packet['datasets']:
        try:
            values=row['values'];n=len(values);eps=.01*(max(values)-min(values));rng=random.Random(8129)
            prefix=[0.];exact=[Fraction(0)];err=[0.]
            for x in values:
                prefix.append(prefix[-1]+x);exact.append(exact[-1]+Fraction(x));error=abs(Fraction(prefix[-1])-exact[-1]);err.append(math.nextafter(float(error),math.inf))
            queries=[(0,n,'sum'),(0,n,'mean')]
            for _ in range(1022):
                l=rng.randrange(n);queries.append((l,rng.randrange(l+1,n+1),rng.choice(('sum','mean'))))
            def raw(l,r,k):
                answer=prefix[r]-prefix[l];bound=math.nextafter(err[r]+err[l]+math.ulp(answer),math.inf)
                if k=='mean':answer/=r-l;bound=math.nextafter(bound/(r-l)+math.ulp(answer),math.inf)
                return dict(answer=answer,bound=bound)
            def scan(l,r,k):
                answer=math.fsum(values[l:r]);bound=math.ulp(answer)
                if k=='mean':answer/=r-l;bound=bound/(r-l)+math.ulp(answer)
                return dict(answer=answer,bound=math.nextafter(bound,math.inf))
            methods={'certified_raw_prefix':raw,'fsum_scan_with_roundoff':scan};sizes={}
            for name,build,query in [('bounded_PAA',paa,paa_query),('original_PLA',old.build,old.query),('selected_PLA',selected.build,selected.query)]:
                state=json.loads(json.dumps(build(values,eps),allow_nan=False));methods[name]=lambda l,r,k,s=state,f=query:f(s,l,r,k)
                sizes[name]=dict(segments=len(state['segments']),json_bytes=len(json.dumps(state,separators=(',',':')).encode()))
            for name,fn in methods.items():
                for l,r,k in queries:
                    output=fn(l,r,k);truth=exact[r]-exact[l]
                    if k=='mean':truth/=r-l
                    assert abs(Fraction(output['answer'])-truth)<=Fraction(output['bound']),f'{name} invalid certificate'
            perf={name:timed(fn,queries) for name,fn in methods.items()}
            rows.append(dict(dataset=row['name'],n=n,epsilon=eps,valid=True,checked_queries=len(queries)*len(methods),performance=perf,sizes=sizes,
                selected_vs_original_PLA=perf['original_PLA']['p95_ns']/perf['selected_PLA']['p95_ns'],
                selected_vs_PAA=perf['bounded_PAA']['p95_ns']/perf['selected_PLA']['p95_ns']))
        except Exception:errors.append(dict(dataset=row['name'],error=traceback.format_exc()))
    print(json.dumps(dict(valid=not errors,rows=rows,errors=errors,scope='post-selection additional baselines, not model tuning; original confirmation remains sealed',
        baseline_definition='Greedy max-error bounded piecewise constant/PAA; original anchored PLA exact-query implementation; certified raw prefix; fsum scan with roundoff',
        selected_hash=hashlib.sha256(open('/selected/compression.py','rb').read()).hexdigest())))
if __name__=='__main__':main()
