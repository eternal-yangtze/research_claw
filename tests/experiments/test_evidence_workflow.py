import copy
import pytest
from researchclaw.experiments.evidence_workflow import validate_checks,audit_experiment,validate_grounding,EvidenceTools


def checks():
    return dict(analysis='Test bottleneck',tool_calls=[
        dict(name='search_local_papers',arguments=dict(query='prefix sums')),
        dict(name='search_recent_papers',arguments=dict(query='bounded error compression')),
        dict(name='audit_experiment',arguments={})])


def test_tool_boundary_rejects_replacement_and_arbitrary_arguments():
    assert len(validate_checks(checks()))==3
    for change in ('name','arguments'):
        c=checks();c['tool_calls'][0][change]='shell' if change=='name' else {'query':'x','path':'.env'}
        with pytest.raises(ValueError):validate_checks(c)


def test_audit_recomputes_against_strongest_reference_and_space():
    row=dict(dataset='test',performance={k:dict(p95_batch_ns=v) for k,v in [('idea',120),('raw_prefix',150),('fixed_quantized',110),('float32_prefix',100)]},resident=dict(idea=70,raw_prefix=100),latency_ratio=1.2,pointwise_error=.1,epsilon=.2,build_ns=1)
    result=audit_experiment(dict(valid=True,rows=[row]));assert result['verdict']=='supported'
    assert result['observations'][0]['ratio_matches']
    row['resident']['idea']=90
    assert audit_experiment(dict(valid=True,rows=[row]))['verdict']=='contradicted'
    row['performance']['idea']['p95_batch_ns']=float('nan')
    with pytest.raises(ValueError):audit_experiment(dict(valid=True,rows=[row]))


def test_failure_is_unknown_not_negative_novelty(tmp_path):
    tool=EvidenceTools(tmp_path)
    def fail(*a,**k):raise TimeoutError('network unavailable')
    tool.online.search_metadata=fail
    result=tool.execute('search_recent_papers',{'query':'prefix sums'},{} )
    assert result['status']=='failed' and result['result']['verdict']=='unknown'
    with pytest.raises(ValueError):tool.execute('shell',{}, {})


def test_fabricated_tool_citation_and_global_novelty_rejected():
    plan=dict(tool_evidence_used=[dict(observation_sha256='a',effect_on_plan='Reject candidate target claim')],novelty_status='unresolved')
    assert validate_grounding(plan,[dict(observation_sha256='a')])==plan
    with pytest.raises(ValueError):validate_grounding(plan,[dict(observation_sha256='b')])
    plan['novelty_status']='globally_novel'
    with pytest.raises(ValueError):validate_grounding(plan,[dict(observation_sha256='a')])


def test_recent_metadata_preserves_partial_channel_failure():
    from researchclaw.papers.connectors import LiteratureSearch
    search=LiteratureSearch(None)
    def fail(*a,**k):raise TimeoutError('unavailable')
    search._arxiv=fail;search.connectors['crossref']=lambda q,n: []
    result=search.search_metadata('bounded error',recent=True)
    assert result['verdict']=='unknown'
    assert [x['status'] for x in result['sources']]==['failed','success']
