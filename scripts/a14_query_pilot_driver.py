"""Host-owned independent oracle; run only inside the no-network candidate sandbox."""
import hashlib
import json
import math
import random
import statistics
import struct
import sys
import time
from fractions import Fraction
import platform

sys.path.insert(0,'/candidate')
import compression as candidate


def percentile(values,p):
    return sorted(values)[math.ceil(len(values)*p)-1]


def timed(fn,queries):
    samples=[]
    # Warm up each path; then median repeated whole-workload p95, not one lucky trial.
    for left,right,kind in queries:fn(left,right,kind)
    for _ in range(7):
        times=[]
        for left,right,kind in queries:
            start=time.perf_counter_ns();fn(left,right,kind);times.append(time.perf_counter_ns()-start)
        samples.append(dict(p50_ns=statistics.median(times),p95_ns=percentile(times,.95)))
    return dict(p50_ns=statistics.median(s['p50_ns'] for s in samples),
                p95_ns=statistics.median(s['p95_ns'] for s in samples),repeats=7,queries=len(queries),repeat_statistics=samples)


def check(values,epsilon):
    start=time.perf_counter_ns();state=candidate.build(list(values),epsilon);build=time.perf_counter_ns()-start
    encoded=json.dumps(state,allow_nan=False,separators=(',',':')).encode()
    state=json.loads(encoded)  # Queries must also work after the persisted JSON round trip.
    segments=state['segments'];position=0;max_error=0
    exact_prefix=[Fraction(0)]
    for value in values:exact_prefix.append(exact_prefix[-1]+Fraction(value))
    for segment in segments:
        left,right=segment['start'],segment['end']
        assert type(left) is int and type(right) is int and left==position and left<right<=len(values),'Invalid partition'
        for i in range(left,right):
            restored=segment['a']*(i-left)+segment['b']
            assert math.isfinite(restored),'Nonfinite reconstruction'
            max_error=max(max_error,abs(values[i]-restored))
            assert abs(Fraction(restored)-Fraction(values[i]))<=Fraction(epsilon),'Exact decoded epsilon violation'
            assert abs(Fraction(segment['a'])*(i-left)+Fraction(segment['b'])-Fraction(values[i]))<=Fraction(epsilon),'Exact affine epsilon violation'
        position=right
    assert position==len(values) and max_error<=epsilon,('Max-error violation',max_error,epsilon)
    max_query_error=0;max_bound=0;checked=0
    for left in range(len(values)):
        for right in range(left+1,len(values)+1):
            exact=exact_prefix[right]-exact_prefix[left]
            for kind in ('sum','mean'):
                oracle=exact if kind=='sum' else exact/(right-left)
                output=candidate.query(state,left,right,kind)
                answer,bound=output['answer'],output['bound']
                assert type(answer) in (float,int) and type(bound) in (float,int)
                assert math.isfinite(answer) and math.isfinite(bound) and bound>=0
                error=abs(Fraction(answer)-oracle)
                assert error<=Fraction(bound),('Invalid exact certificate',left,right,kind,str(error),bound)
                max_query_error=max(max_query_error,float(error));max_bound=max(max_bound,bound);checked+=1
    return state,dict(epsilon=epsilon,n=len(values),segments=len(segments),max_absolute_error=max_error,
        checked_queries=checked,max_query_error=max_query_error,max_reported_bound=max_bound,build_ns=build,
        state_json_bytes=len(encoded),raw_float64_bytes=8*len(values),compression_metric='descriptive_only_no_threshold',
        oracle_roundoff='none: exact Fraction prefix reference; returned bound compared as exact rational')


def main():
    values=json.load(open('/series.json'))['values']
    rng=random.Random(731)
    queries=[(l,r,kind) for l,r in [(0,len(values)),(0,1),(len(values)-1,len(values))] for kind in ('sum','mean')]
    for _ in range(294):
        left=rng.randrange(len(values));right=rng.randrange(left+1,len(values)+1)
        queries.append((left,right,rng.choice(('sum','mean'))))
    prefix=[0.0];prefix_error=[0.0];exact_prefix=[Fraction(0)];start=time.perf_counter_ns()
    for x in values:
        prefix.append(prefix[-1]+x);exact_prefix.append(exact_prefix[-1]+Fraction(x))
        exact_error=abs(Fraction(prefix[-1])-exact_prefix[-1]);rounded=float(exact_error)
        prefix_error.append(math.nextafter(rounded,math.inf) if Fraction(rounded)<exact_error else rounded)
    prefix_build=time.perf_counter_ns()-start
    def raw_scan(l,r,kind):
        answer=math.fsum(values[l:r]);return answer if kind=='sum' else answer/(r-l)
    def raw_prefix(l,r,kind):
        answer=prefix[r]-prefix[l];return answer if kind=='sum' else answer/(r-l)
    def certified_raw_prefix(l,r,kind):
        diff=prefix[r]-prefix[l]
        # One ulp safely covers each binary64 arithmetic rounding here.
        bound=math.nextafter(prefix_error[r]+prefix_error[l]+math.ulp(diff),math.inf)
        answer=diff
        if kind=='mean':
            answer=diff/(r-l);bound=math.nextafter(bound/(r-l)+math.ulp(answer),math.inf)
        if bound>1e-8:
            # Explicit rejection, not a silently uncertified "exact" fallback.
            raise ValueError('raw prefix cannot certify the requested numerical budget')
        return answer
    prefix_vs_fsum=max(abs(raw_prefix(l,r,k)-raw_scan(l,r,k)) for l,r,k in queries)
    results=[]
    for epsilon in (0.0,.5,2.0,5.0):
        state,row=check(values,epsilon)
        row['compressed_only_latency']=timed(lambda l,r,k:candidate.query(state,l,r,k),queries)
        row['targets']={}
        for mode in ('loose','strict'):
            fallbacks=0
            def guarded(l,r,kind):
                nonlocal fallbacks
                output=candidate.query(state,l,r,kind)
                # Separate fixed numerical budget from approximation budget.
                approximation=(Fraction(epsilon)*(r-l) if kind=='sum' else Fraction(epsilon)) if mode=='loose' else Fraction(0)
                target=approximation+Fraction(1e-8)
                if Fraction(output['bound'])<=target:return output['answer']
                fallbacks+=1
                return certified_raw_prefix(l,r,kind)
            for l,r,k in queries:
                answer=guarded(l,r,k)
                target=(Fraction(epsilon)*(r-l) if k=='sum' else Fraction(epsilon)) if mode=='loose' else Fraction(0)
                oracle=exact_prefix[r]-exact_prefix[l]
                if k=='mean':oracle/=r-l
                assert abs(Fraction(answer)-oracle)<=target+Fraction(1e-8),'Exact final target violated'
            count=fallbacks
            row['targets'][mode]=dict(latency=timed(guarded,queries),fallback_fraction=count/len(queries),
                target='sum=n*epsilon/mean=epsilon' if mode=='loose' else 'zero approximation error',
                numerical_absolute_budget=1e-8,retained_raw_prefix_and_error_index_bytes=8*(3*len(values)+2),
                total_state_plus_fallback_bytes=row['state_json_bytes']+8*(3*len(values)+2))
        results.append(row)
    adversarial=[]
    for values_test in ([1.,-1.],[1.,1.],[0.,0.,1.],[-3.,-2.,-1.,0.,1.],[1e12,1e12+.1,1e12-.1],[0.], [0.,10.,0.,10.]):
        for epsilon in (0.0,.5):
            _,row=check(values_test,epsilon);adversarial.append(dict(values=values_test,n=len(values_test),epsilon=epsilon,checked_queries=row['checked_queries']))
    rejected=[]
    for label,operation in [
        ('bool_epsilon',lambda:candidate.build([1.],True)),
        ('negative_epsilon',lambda:candidate.build([1.],-1)),
        ('nan_epsilon',lambda:candidate.build([1.],math.nan)),
        ('nan_sample',lambda:candidate.build([math.nan],0)),
        ('bool_sample',lambda:candidate.build([True],0)),
        ('empty_query',lambda:candidate.query(candidate.build([],0),0,0,'sum')),
        ('invalid_kind',lambda:candidate.query(candidate.build([1.],0),0,1,'variance')),
        ('invalid_range',lambda:candidate.query(candidate.build([1.],0),-1,1,'sum')),
    ]:
        try:operation()
        except (TypeError,ValueError,IndexError):rejected.append(label)
        else:raise AssertionError('Invalid input accepted: '+label)
    extreme=[]
    for values_test in ([5e-324,-5e-324,0.0],[sys.float_info.max,sys.float_info.max], [1e20,1.,-1e20]):
        state=candidate.build(values_test,0.0)
        for kind in ('sum','mean'):
            result=candidate.query(state,0,len(values_test),kind)
            exact=sum(map(Fraction,values_test),Fraction(0))
            if kind=='mean':exact/=len(values_test)
            assert math.isfinite(result['answer']) and result['bound']>=0
            assert math.isinf(result['bound']) or abs(Fraction(result['answer'])-exact)<=Fraction(result['bound'])
            extreme.append(dict(values=values_test,kind=kind,finite_bound=math.isfinite(result['bound']),status='verified_or_explicitly_unbounded'))
    report=dict(passed=True,scope='exploratory_static_single_series',full_research_complete=False,
        candidate_sha256=hashlib.sha256(open('/candidate/compression.py','rb').read()).hexdigest(),
        dataset_points=len(values),epsilon_results=results,adversarial=adversarial,extreme_numeric_cases=extreme,invalid_inputs_rejected=rejected,
        target_gate='Exact Fraction comparison of returned binary64 bound with exact approximation budget plus Fraction(1e-8); gate cost timed',
        oracle='exact Fraction comparisons, no ulp grace',seed=731,query_workload=queries,
        environment=dict(python=sys.version,platform=platform.platform(),cpu_limit=1,memory_limit_mb=256,network='none'),
        driver_sha256=hashlib.sha256(open('/driver.py','rb').read()).hexdigest(),
        dataset_file_sha256=hashlib.sha256(open('/series.json','rb').read()).hexdigest(),
        baselines=dict(raw_scan=timed(raw_scan,queries),raw_prefix=timed(raw_prefix,queries),certified_raw_prefix=timed(certified_raw_prefix,queries),
            prefix_build_ns=prefix_build,raw_bytes=8*len(values),prefix_index_bytes=8*(len(values)+1),
            error_certificate_index_bytes=8*(len(values)+1),
            prefix_vs_fsum_max_observed_difference=prefix_vs_fsum,precision='binary64; raw_prefix unguarded diagnostic, certified_raw_prefix checks numerical budget'),
        limitations=['309-point public smoke dataset, no scale generalization','generic epsilon propagation, not Plato tight-bound reproduction',
            'no NeaTS-L, no streaming','JSON bytes versus packed float64 descriptive comparison; Python heap memory not measured',
            'fallback retains raw and prefix, counted in footprint; all timing includes query and gate',
            'candidate numerical bounds empirically checked; formal arithmetic proof needs review'])
    print(json.dumps(report,allow_nan=False))


if __name__=='__main__':main()
