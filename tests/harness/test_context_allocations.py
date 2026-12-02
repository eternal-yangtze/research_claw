import json

from researchclaw.harness.context import ContextBuilder
from researchclaw.harness.history_retrieval import retrieve_history


def test_memory_and_profile_share_one_input_budget():
    memory=dict(id='m',status='active',content='memory '*900)
    profile=dict(id='p',category='constraint',content='profile '*900)
    messages,stats=ContextBuilder(window=2048,output=256,reserve=256).build(
        [],'Continue the research.',memories=[memory],profiles=[profile])
    assert stats['input_tokens']<=stats['input_budget']
    assert not (stats['memory_ids'] and stats['profile_ids'])


def test_one_long_answer_cannot_displace_other_relevant_sources():
    records=[dict(id='long',role='assistant',content=('epsilon compression query ' * 3000)),
             dict(id='constraint',role='user',content='The epsilon is 0.001 for compression queries.')]
    hits=retrieve_history(records,'epsilon compression query',limit=10)
    assert sum(h['source_message']=='long' for h in hits)<=3
    assert any(h['source_message']=='constraint' for h in hits)
