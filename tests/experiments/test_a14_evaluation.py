"""A14 oracle falsification; fixture implementations are never called model output."""
from copy import deepcopy
import math
from types import SimpleNamespace
import pytest
from researchclaw.experiments.a14_driver import execute,reference_summary
from researchclaw.experiments.a14_evaluation import engineering,evaluate
from researchclaw.experiments.cpu_contract import A14Contract


def build(values,block):
    result=[]
    for start in range(0,len(values),block):
        x=values[start:start+block];mean=math.fsum(x)/len(x)
        result.append([mean,math.sqrt(math.fsum((v-mean)**2 for v in x)),len(x)])
    return result


fixture_candidate=SimpleNamespace(build=build,compare=reference_summary)


def contract():
    return A14Contract(dataset_id='a'*32,dataset_hash='b'*64)


def observed():
    spec=contract();samples=[list(range(50)),[i%7-3 for i in range(55)]]
    raw=execute(fixture_candidate,dict(mode='experiment',samples=samples,spec=spec.model_dump()))
    return spec,samples,raw


def test_bounded_real_math_retains_negative_control_and_nonlinear_fallback():
    spec,samples,raw=observed()
    report=evaluate(spec,'test',raw,samples)
    assert report['validity_status']=='verified'
    assert report['hypothesis_outcome']=='not_supported'
    assert report['metrics']['joint']['certified']==report['metrics']['difference']['certified']
    assert report['scope']=='a14_bounded_static_p0_only'
    assert 'physical bytes read' in report['uncovered']
    assert report['metrics']['joint']['observations']==110
    assert all(row['nonlinear']['fallback'] for row in raw['samples'])


def test_independent_engineering_partial_blocks_ties_and_signed_values():
    raw=execute(fixture_candidate,dict(mode='engineering',spec=contract().model_dump()))
    assert engineering(raw)['passed']


@pytest.mark.parametrize('attack',['bound','oracle','answer','sample','summary','drop_baseline','drop_repeat','nan','nonlinear','query','self_report','bytes','decoded','storage','build_time'])
def test_candidate_cannot_forge_a14_science(attack):
    spec,samples,raw=observed();raw=deepcopy(raw)
    row=raw['samples'][0];query=row['queries'][0];joint=query['methods']['joint']
    if attack=='bound':joint['bounds'][0]=[1e20,1e21]
    if attack=='oracle':
        query['oracle']=1e99;joint['answers'][0]=-1
    if attack=='answer':joint['answers'][0]=True
    if attack=='sample':row['values'][0]=99
    if attack=='summary':row['summary'][0][1]=0
    if attack=='drop_baseline':del query['methods']['full_decode']
    if attack=='drop_repeat':joint['times_ns'].pop()
    if attack=='nan':joint['bounds'][0]=[float('nan'),float('inf')]
    if attack=='nonlinear':row['nonlinear']['fallback']=False
    if attack=='query':query['a'][0]=999
    if attack=='self_report':
        raw.update(validity_status='verified',hypothesis_outcome='supported');joint['answers'][0]=-1
    if attack=='bytes':joint['logical_bytes_read'][0]=0
    if attack=='decoded':joint['decoded_points'][0]=True
    if attack=='storage':row['zlib_bytes']=0
    if attack=='build_time':row['build_ns']=0
    report=evaluate(spec,'test',raw,samples)
    assert report['validity_status']=='invalid',attack
    assert report['hypothesis_outcome']=='inconclusive'
