import pytest
from researchclaw.experiments.corpus_assessment import assess_claims,retrieve_experiences

def test_nonexistent_paper_page_and_fabricated_quote_rejected():
    sources=[dict(title='original',sha256='abc',pages=[dict(page=1,text='bounded error linear segments')])]
    claim=dict(text='bounded error',status='directly_covered',evidence=[dict(sha256='abc',page=1,quote='bounded error')])
    assert assess_claims([claim],sources)['human_gold'] is False
    for ref in [dict(sha256='missing',page=1,quote='bounded error'),dict(sha256='abc',page=2,quote='bounded error'),dict(sha256='abc',page=1,quote='invented theorem')]:
        with pytest.raises(ValueError):assess_claims([dict(claim,evidence=[ref])],sources)

def test_scoped_experience_never_leaks_or_overrides_revocation():
    plans=[dict(id='x',experiences=[dict(scope='static sum',evidence=['verified'],revoked=False),dict(scope='streaming',evidence=['other']),dict(scope='static sum',evidence=['withdrawn'],revoked=True)])]
    rows=retrieve_experiences(plans,scope='static sum')
    assert len(rows)==1 and rows[0]['status']=='advisory_candidate_not_scientific_fact'
