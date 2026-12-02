"""Independent isolated evaluator for two NON-A14 research workflow tasks.

Synthetic algorithmic data. Timings are descriptive, never significance evidence.
"""
import bisect
import importlib.util
import json
import random
import statistics
import sys
import time


def main():
    task=sys.argv[1]
    spec=importlib.util.spec_from_file_location('candidate','/candidate/candidate.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rng=random.Random(68013)
    if task=='threshold':
        datasets=[[],[1,1,2,3], [rng.randrange(-100,100) for _ in range(6000)],
                  [rng.uniform(-100,100) for _ in range(6000)]]
        queries=[-float('inf'),-100,-1,0,1,100,float('inf')]+[rng.uniform(-120,120) for _ in range(50)]
        def scan(data,qs):return [sum(v<=q for v in data) for q in qs]
        def baseline_build(data):return sorted(data)
        def baseline_query(index,qs):return [bisect.bisect_right(index,q) for q in qs]
    else:
        words=['graph','retrieval','evidence','neural','data','local','query','agent']
        datasets=[[],['Graph graph DATA','data neural',''],
                  [' '.join(rng.choices(words,k=rng.randrange(1,20))) for _ in range(3000)]]
        queries=[[],['graph'],['GRAPH','data'],['absent']]+[rng.sample(words,rng.randrange(1,4)) for _ in range(45)]
        def scan(data,qs):
            return [[i for i,d in enumerate(data) if set(t.casefold() for t in ts)<=set(d.casefold().split())] for ts in qs]
        def baseline_build(data):
            index={}
            for i,d in enumerate(data):
                for word in set(d.casefold().split()):index.setdefault(word,set()).add(i)
            return index,len(data)
        def baseline_query(index,qs):
            postings,n=index
            result=[]
            for ts in qs:
                hit=set(range(n))
                for t in ts:hit.intersection_update(postings.get(t.casefold(),set()))
                result.append(sorted(hit))
            return result
    rows=[];checks=0
    for number,data in enumerate(datasets):
        original=json.dumps(data)
        started=time.perf_counter_ns();index=module.build(data);build_ns=time.perf_counter_ns()-started
        assert json.dumps(data)==original,'Candidate mutated source data'
        expected=scan(data,queries)
        actual=module.query(index,queries)
        assert actual==expected, f'Candidate failed dataset {number}'
        assert module.query(index,queries)==expected,'Repeated queries changed the answer'
        strong=baseline_build(data)
        assert baseline_query(strong,queries)==expected,'Independent baseline invalid'
        checks+=len(queries)*3
        times={'candidate':[],'strong_baseline':[],'scan':[]}
        for rep in range(7):
            jobs=[('candidate',lambda:module.query(index,queries)),
                  ('strong_baseline',lambda:baseline_query(strong,queries)),('scan',lambda:scan(data,queries))]
            rng.shuffle(jobs)
            for name,fn in jobs:
                begin=time.perf_counter_ns();output=fn();elapsed=time.perf_counter_ns()-begin
                assert output==expected
                times[name].append(elapsed)
        rows.append(dict(dataset=f'{task}-synthetic-{number}',n=len(data),queries=len(queries),build_ns=build_ns,
            median_ns={k:statistics.median(v) for k,v in times.items()},timing_samples=times))
    print(json.dumps(dict(task=task,correctness_passed=True,checks=checks,rows=rows,
        data_source='Host-generated synthetic algorithmic cases, seed68013; not empirical research datasets',
        controls=['scan','strong sorted/inverted index'], candidate_executed=True,
        limitation='One-process descriptive timings; no statistical breakthrough or global novelty claim')))


if __name__=='__main__':main()
