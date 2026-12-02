"""Independent 2x2 cache/order ablation requested by the observed RC review."""
import importlib.util
import json
import random
import statistics
import time


def main():
    spec=importlib.util.spec_from_file_location('candidate','/candidate/candidate.py')
    candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
    rng=random.Random(99117)
    words=['graph','retrieval','evidence','neural','data','local','query','agent']
    datasets=[[],['Graph graph DATA','data neural',''],
              [' '.join(rng.choices(words,k=rng.randrange(1,20))) for _ in range(3000)]]
    queries=[[],['graph'],['GRAPH','data'],['absent']]+[rng.sample(words,rng.randrange(1,4)) for _ in range(45)]
    rows=[]
    for number,data in enumerate(datasets):
        expected=[[i for i,d in enumerate(data) if set(t.casefold() for t in ts)<=set(d.casefold().split())] for ts in queries]
        postings={}
        for i,d in enumerate(data):
            for term in set(d.casefold().split()):postings.setdefault(term,set()).add(i)
        def strong():
            result=[]
            for terms in queries:
                hit=set(range(len(data)))
                for term in terms:hit.intersection_update(postings.get(term.casefold(),set()))
                result.append(sorted(hit))
            return result
        assert strong()==expected
        jobs=[(cache,order) for cache in (False,True) for order in (False,True)]
        rng.shuffle(jobs)
        for cache,order in jobs:
            cold=[];warm=[];baseline=[]
            for repeat in range(7):
                snapshot=json.dumps(data)
                index=candidate.build(data,use_cache=cache,use_rarest=order)
                assert json.dumps(data)==snapshot
                start=time.perf_counter_ns();result=candidate.query(index,queries);cold.append(time.perf_counter_ns()-start)
                assert result==expected
                start=time.perf_counter_ns();result=candidate.query(index,queries);warm.append(time.perf_counter_ns()-start)
                assert result==expected
                start=time.perf_counter_ns();result=strong();baseline.append(time.perf_counter_ns()-start)
                assert result==expected
            rows.append(dict(dataset=f'documents-factorial-{number}',n=len(data),queries=len(queries),
                use_cache=cache,use_rarest=order,cold_median_ns=statistics.median(cold),
                warm_median_ns=statistics.median(warm),strong_median_ns=statistics.median(baseline),
                cold_samples=cold,warm_samples=warm,strong_samples=baseline))
    print(json.dumps(dict(correctness_passed=True,candidate_executed=True,rows=rows,
        independent_scan_oracle=True,strong_baseline_executed=True,seed=99117,
        controls='2x2 cache flag and rarest-first ordering; strong query-order inverted index',
        cache_contract='Cold batch starts from a new index; queries repeated within a batch may hit. Warm batch immediately repeats the same queries.',
        limitation='New synthetic seed of known generator; descriptive one-process timings; no memory measurement, significance, or global novelty')))


if __name__=='__main__':main()
