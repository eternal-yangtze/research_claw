"""Stronger post-selection baseline: identical query code, exact endpoints.

Use a constant conservative bound for SUM and MEAN so the baseline does not
pay unnecessary per-query certificate work that the candidate avoids.
"""
import hashlib,json,math,random,sys,traceback
from fractions import Fraction as F
sys.path.insert(0,'/candidate')
import compression
from shared_driver import timed,packed
def main():
    packet=json.load(open('/datasets.json'));rows=[];errors=[]
    for row in packet['datasets']:
        try:
            xs=row['values'];n=len(xs);epsilon=.01*(max(xs)-min(xs));rng=random.Random(20261203)
            lossy=json.loads(json.dumps(compression.build(xs,epsilon),allow_nan=False))
            exact=[F(0)];prefix=[0.0];error=F(0)
            for x in xs:
                exact.append(exact[-1]+F(x));prefix.append(prefix[-1]+x);error=max(error,abs(F(prefix[-1])-exact[-1]))
            # Twice prefix error plus conservative subtraction AND division
            # rounding for ANY nonempty length >=1. Fixed bound, no per-query work.
            magnitude=max(1.,2*max(map(abs,prefix)))
            bound=math.nextafter(float(2*error)+8*math.ulp(magnitude),math.inf)
            raw=dict(prefix=prefix,bound=bound)
            def candidate(l,r,k):return compression.query(lossy,l,r,k)
            def same_kernel(l,r,k):return compression.query(raw,l,r,k)
            pairs={(0,n),(0,1),(n-1,n)}
            if n<=320:pairs.update((l,r) for l in range(n) for r in range(l+1,n+1))
            for _ in range(3000):
                l=rng.randrange(n);pairs.add((l,rng.randrange(l+1,n+1)))
            for l,r in pairs:
                for k in ('sum','mean'):
                    truth=(exact[r]-exact[l])/(r-l if k=='mean' else 1)
                    for fn in (candidate,same_kernel):
                        result=fn(l,r,k);assert abs(F(result['answer'])-truth)<=F(result['bound'])
            queries=[]
            for _ in range(1024):
                l=rng.randrange(n);queries.append((l,rng.randrange(l+1,n+1),rng.choice(('sum','mean'))))
            # Both wrappers and the actual query function are identical. Reverse
            # the order on alternate datasets; report all 15-repeat medians.
            funcs={'lossy_candidate':candidate,'exact_prefix_same_kernel':same_kernel}
            order=list(funcs) if len(rows)%2 else list(reversed(funcs))
            perf={name:timed(funcs[name],queries) for name in order}
            ratio=perf['lossy_candidate']['p95_ns']/perf['exact_prefix_same_kernel']['p95_ns']
            rows.append(dict(dataset=row['name'],split=row['split'],n=n,valid=True,checked_queries=len(pairs)*2,performance=perf,latency_ratio=ratio,within_25_percent=ratio<=1.25,sizes=dict(candidate_zlib_json=packed(lossy),same_kernel_exact_prefix_zlib_json=packed(raw),ratio=packed(lossy)/packed(raw))))
        except Exception:errors.append(dict(dataset=row['name'],error=traceback.format_exc()))
    empirical=[r for r in rows if not r['dataset'].startswith('synthetic')]
    print(json.dumps(dict(valid=not errors,rows=rows,errors=errors,scope='Supplemental stronger baseline audit after candidate/confirmation frozen; no revision or retroactive replacement of original measurements',query_kernel_identical=True,candidate_sha256=hashlib.sha256(open('/candidate/compression.py','rb').read()).hexdigest(),all_empirical_within_25_percent=not errors and bool(empirical) and all(r['within_25_percent'] for r in empirical),novel_query_speed_advantage_established=False)))
if __name__=='__main__':main()
