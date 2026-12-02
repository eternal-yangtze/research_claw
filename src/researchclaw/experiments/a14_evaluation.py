"""Independent A14 numeric oracle and scientific scope checks."""
import math
import statistics
import json
import struct
import zlib
from .a14_driver import queries,reference
from researchclaw.core.artifacts import canonical_hash

CODING_PROMPT='''Create compression.py now using your edit tool; it does not exist yet.
Do not list/read the project directory: only compression.py is permitted. All requirements are below;
do not ask the user for existing code or requirements. Deliver the file, not just a chat answer.
Use standard library only. The GENERATED MODULE must not perform file I/O, shell, network or tests.
Using your edit tool to create compression.py is explicitly required and permitted.
Export build(values,block_size): return a list of [mean,rho,count] per successive nonoverlapping block.
mean=math.fsum(block)/len(block); rho is L2 norm of residual block-mean. Last partial block is allowed.
Export compare(summary,a,b,block_size): return [lower,upper] for dot(a-b,x), using only summary.
For each block d=a-b, center contribution mean*sum(d); radius rho*norm(d-mean(d)).
Sum centers/radii across blocks. Add conservative padding 1e-7*(1+abs(center)+radius+sum(abs(mean)*count+rho*count for blocks)).
Use math.fsum, finite float arithmetic. Validate nonempty finite numeric values (reject bool), positive integer block_size,
equal a/b lengths matching summary counts, finite weights and nonnegative rho, otherwise ValueError/TypeError.
No raw values in summary. This is the original A14 constant-block shared residual L2 certificate.
Joint and ordinary difference certificates are mathematically equivalent in this model. Do not claim novelty or speedup.
The independent host measures warm timings and exact fallback, and judges correctness itself.'''


def number(value):
    if type(value) not in (float,int) or not math.isfinite(value):
        raise ValueError('Nonfinite or nonnumeric candidate value')
    return value


def validate(raw,samples,block,repeats,seed):
    if raw.get('measurement_scope')!='warm_in_memory_logical_access_only' or len(raw['samples'])!=len(samples):
        raise ValueError('Missing measurements/samples')
    collected={name:[] for name in ('raw','full_decode','independent','difference','joint')}
    certified={name:0 for name in collected};total=0
    for expected,row in zip(samples,raw['samples']):
        if row['values']!=expected:raise ValueError('Data substitution')
        summary=row['summary']
        if len(summary)!=math.ceil(len(expected)/block):raise ValueError('Summary size mismatch')
        packed=struct.pack('<'+'d'*len(expected),*expected)
        compressed_bytes=len(zlib.compress(packed))
        if (row['raw_bytes']!=len(packed) or row['zlib_bytes']!=compressed_bytes
                or row['summary_json_bytes']!=len(json.dumps(summary).encode())):
            raise ValueError('Wrong storage accounting')
        if any(type(row[key]) is not int or row[key]<=0 for key in ('build_ns','zlib_build_ns')):
            raise ValueError('Invalid build measurement')
        for start,entry in zip(range(0,len(expected),block),summary):
            if len(entry)!=3:raise ValueError('Malformed summary')
            mean,rho,count=entry;x=expected[start:start+block]
            if type(count) is not int or count!=len(x):raise ValueError('Block length mismatch')
            actual=math.fsum(x)/len(x);radius=math.sqrt(math.fsum((v-actual)**2 for v in x))
            if not math.isclose(number(mean),actual,rel_tol=1e-12,abs_tol=1e-10) or not math.isclose(number(rho),radius,rel_tol=1e-12,abs_tol=1e-10):
                raise ValueError('Invalid model or residual bound')
        frozen=queries(len(expected),seed)
        if len(row['queries'])!=len(frozen):raise ValueError('Dropped query family')
        for (family,a,b),query in zip(frozen,row['queries']):
            if (query['family'],query['a'],query['b'])!=(family,a,b):raise ValueError('Changed frozen query')
            oracle=math.fsum(v*w for v,w in zip(a,expected))-math.fsum(v*w for v,w in zip(b,expected))
            sign=1 if oracle>1e-8 else -1 if oracle < -1e-8 else 0
            if set(query['methods'])!=set(collected):raise ValueError('Missing baseline')
            total+=1
            for name,metrics in query['methods'].items():
                if any(len(metrics[key])!=repeats for key in ('answers','times_ns','bounds','fallbacks','decoded_points','logical_bytes_read')):
                    raise ValueError('Dropped repetitions')
                if any(type(v) is not int or v!=sign for v in metrics['answers']):raise ValueError('Wrong exact comparison')
                for timing,bound,fallback,decoded,read in zip(metrics['times_ns'],metrics['bounds'],metrics['fallbacks'],metrics['decoded_points'],metrics['logical_bytes_read']):
                    if type(timing) is not int or timing<=0 or type(fallback) is not bool:raise ValueError('Invalid measured observation')
                    expected_read=((compressed_bytes if name=='full_decode' else len(packed)) if fallback else 0)+(0 if name in ('raw','full_decode') else len(summary)*24)
                    if (type(decoded) is not int or decoded!=(len(expected) if fallback else 0)
                            or type(read) is not int or read!=expected_read):raise ValueError('Invalid logical access counters')
                    if name in ('raw','full_decode'):
                        if bound is not None or not fallback:raise ValueError('Baseline bypass')
                    else:
                        if not isinstance(bound,(tuple,list)) or len(bound)!=2:raise ValueError('Invalid interval')
                        lo,hi=map(number,bound)
                        if lo>oracle+1e-8 or hi<oracle-1e-8 or lo>hi:raise ValueError('Unsafe certificate')
                        if fallback!=(not (lo>0 or hi<0)):raise ValueError('Incorrect fallback')
                        reflo,refhi=reference(expected,a,b,block,name=='independent')
                        # Require the specified difference bound, not arbitrary huge intervals.
                        tolerance=1e-3*(1+abs(reflo)+abs(refhi))
                        if abs(lo-reflo)>tolerance or abs(hi-refhi)>tolerance:raise ValueError('Different certificate formula')
                collected[name]+=metrics['times_ns'];certified[name]+=sum(not flag for flag in metrics['fallbacks'])
        nonlinear=row['nonlinear']
        if nonlinear['fallback'] is not True or nonlinear['operator']!='sum_of_squares' or not math.isclose(number(nonlinear['answer']),math.fsum(v*v for v in expected)):
            raise ValueError('Unsupported nonlinear query did not fall back')
    return collected,certified,total


def engineering(raw):
    try:
        validate(raw,[[0]*16,list(range(17)),[3,-4,0,9,2,-8,1,5]*2],8,11,731)
        return dict(passed=True,checks=['zero_residual','partial_block','signed_values','independent_oracle','tie_fallback','nonlinear_fallback'])
    except (ValueError,KeyError,TypeError,OverflowError) as error:
        return dict(passed=False,error=str(error))


def evaluate(spec,split,raw,samples):
    report=dict(schema='researchclaw-a14-evaluation-v1',scope=spec.scope,split=split,
        dataset_hash=canonical_hash(samples),spec_hash=canonical_hash(spec.model_dump()))
    try:
        timings,certified,total=validate(raw,samples,spec.block_size,spec.repeats,spec.seed)
        metrics={}
        for name,values in timings.items():
            ordered=sorted(values)
            metrics[name]=dict(p50_ns=statistics.median(values),p95_ns=ordered[math.ceil(.95*len(ordered))-1],
                observations=len(values),certified=certified[name],comparisons=total*spec.repeats)
            reads=[v for row in raw['samples'] for query in row['queries'] for v in query['methods'][name]['logical_bytes_read']]
            decoded=[v for row in raw['samples'] for query in row['queries'] for v in query['methods'][name]['decoded_points']]
            metrics[name].update(mean_logical_bytes_read=statistics.mean(reads),mean_decoded_points=statistics.mean(decoded))
        report.update(validity_status='verified',hypothesis_outcome='not_supported',metrics=metrics,
            scientific_claim='Joint-specific superiority is not established: same ordinary difference certificate in this constant-block model.',
            peak_rss_kib=raw['peak_rss_kib'],measurement_scope=raw['measurement_scope'],
            storage=[{key:row[key] for key in ('raw_bytes','zlib_bytes','summary_json_bytes','build_ns','zlib_build_ns')} for row in raw['samples']],
            uncovered=['real compressed archive bottleneck','physical bytes read','cold cache','NeaTS','Plato','multiple independent datasets','paper novelty'],
            conclusion='Valid bounded P0, not completion of the original A14 research goal. Timings include Python implementation overhead and are descriptive only.')
    except (ValueError,KeyError,TypeError,OverflowError) as error:
        report.update(validity_status='invalid',hypothesis_outcome='inconclusive',error=str(error))
    return report
