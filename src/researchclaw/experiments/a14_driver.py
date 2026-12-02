"""Trusted isolated A14 timing driver. Candidate never supplies measurements.

Only warm, in-memory logical accesses are measured. Full decode uses actual
stdlib zlib storage. No physical I/O or third-party compressor is impersonated.
"""
import importlib.util
import json
import math
import random
import struct
import sys
import time
import zlib


def queries(n,seed):
    rng=random.Random(seed)
    same=[1.0]*n
    return [
        ('sum',[1.0]*n,[0.0]*n),
        ('mean',[1.0/n]*n,[0.0]*n),
        ('linear',[(i+1)/n for i in range(n)],[.5]*n),
        ('shared_dense',[10+rng.uniform(-1,1) for _ in range(n)],[10+rng.uniform(-1,1) for _ in range(n)]),
        ('tie',same,same[:]),
    ]


def dot(q,x):
    return math.fsum(a*b for a,b in zip(q,x))


def reference(values,a,b,block_size,independent=False):
    summary=[]
    for start in range(0,len(values),block_size):
        x=values[start:start+block_size];mean=math.fsum(x)/len(x)
        summary.append([mean,math.sqrt(math.fsum((v-mean)**2 for v in x)),len(x)])
    return reference_summary(summary,a,b,block_size,independent)


def reference_summary(summary,a,b,block_size,independent=False):
    center=0.;radius=0.
    for index,(mean,rho,count) in enumerate(summary):
        start=index*block_size;qa=a[start:start+count];qb=b[start:start+count]
        d=[u-v for u,v in zip(qa,qb)]
        center+=mean*math.fsum(d)
        def norm(q):
            avg=math.fsum(q)/len(q)
            return math.sqrt(math.fsum((v-avg)**2 for v in q))
        radius+=rho*(norm(qa)+norm(qb) if independent else norm(d))
    # Explicit conservative floating tolerance for bounded small finite inputs.
    pad=1e-7*(1+abs(center)+radius+math.fsum(abs(mean)*count+rho*count for mean,rho,count in summary))
    return center-radius-pad,center+radius+pad


def execute(candidate,request):
    if request['mode']=='engineering':
        samples=[[0]*16,list(range(17)),[3,-4,0,9,2,-8,1,5]*2]
    else:
        samples=request['samples']
    block=request['spec']['block_size'];repeats=request['spec']['repeats']
    result=[]
    for values in samples:
        started=time.perf_counter_ns();summary=candidate.build(values,block);build_ns=time.perf_counter_ns()-started
        trusted=[]
        for start in range(0,len(values),block):
            chunk=values[start:start+block];mean=math.fsum(chunk)/len(chunk)
            trusted.append([mean,math.sqrt(math.fsum((v-mean)**2 for v in chunk)),len(chunk)])
        started=time.perf_counter_ns();packed=struct.pack('<'+'d'*len(values),*values);compressed=zlib.compress(packed)
        zlib_build_ns=time.perf_counter_ns()-started
        entries=[]
        for family,a,b in queries(len(values),request['spec']['seed']):
            expected=dot(a,values)-dot(b,values)
            row=dict(family=family,a=a,b=b,oracle=expected,methods={})
            for method in ('raw','full_decode','independent','difference','joint'):
                times=[];answers=[];bounds=[];fallbacks=[]
                for _ in range(repeats):
                    started=time.perf_counter_ns()
                    if method=='raw':
                        value=dot(a,values)-dot(b,values);interval=None;fallback=True
                    elif method=='full_decode':
                        decoded=struct.unpack('<'+'d'*len(values),zlib.decompress(compressed))
                        value=dot(a,decoded)-dot(b,decoded);interval=None;fallback=True
                    else:
                        interval=(candidate.compare(summary,a,b,block) if method=='joint'
                                  else reference_summary(trusted,a,b,block,method=='independent'))
                        lo,hi=interval
                        decision=1 if lo>0 else -1 if hi<0 else None
                        fallback=decision is None
                        value=(dot(a,values)-dot(b,values)) if fallback else decision
                    answer=1 if value>1e-8 else -1 if value < -1e-8 else 0
                    times.append(time.perf_counter_ns()-started)
                    answers.append(answer);bounds.append(interval);fallbacks.append(fallback)
                row['methods'][method]=dict(times_ns=times,answers=answers,bounds=bounds,fallbacks=fallbacks,
                    decoded_points=[len(values) if flag else 0 for flag in fallbacks],
                    logical_bytes_read=[((len(compressed) if method=='full_decode' else len(packed)) if flag else 0)
                        +(0 if method in ('raw','full_decode') else len(trusted)*24) for flag in fallbacks])
            entries.append(row)
        # Nonlinear is deliberately outside the certificate family and always exact fallback.
        nonlinear=math.fsum(v*v for v in values)
        result.append(dict(values=values,summary=summary,build_ns=build_ns,zlib_build_ns=zlib_build_ns,raw_bytes=len(packed),
            zlib_bytes=len(compressed),summary_json_bytes=len(json.dumps(summary).encode()),queries=entries,
            nonlinear=dict(operator='sum_of_squares',fallback=True,answer=nonlinear)))
    try:
        import resource
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError:
        peak=None  # Host fixture checks on Windows are not Runner RSS measurements.
    return dict(samples=result,peak_rss_kib=peak,
        measurement_scope='warm_in_memory_logical_access_only')


def main():
    request=json.load(sys.stdin)
    spec=importlib.util.spec_from_file_location('candidate','/work/compression.py')
    candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
    print(json.dumps(execute(candidate,request)))


if __name__=='__main__':main()
