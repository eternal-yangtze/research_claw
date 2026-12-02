import json
from researchclaw.knowledge.learning_feedback import FeedbackLedger, LabelObservation

def test_feedback_is_append_only_deduplicated_and_review_gated(tmp_path):
    ledger=FeedbackLedger(tmp_path/'feedback.jsonl')
    pending=LabelObservation.create(request_id='r1',question='q',candidate_id='c1',label='relevant',source='user',source_identity='u1')
    accepted=LabelObservation.create(request_id='r2',question='q',candidate_id='c2',label='irrelevant',source='human_review',source_identity='reviewer1',review_state='accepted')
    ledger.append(pending); ledger.append(pending); ledger.append(accepted)
    assert len(ledger.read())==2
    snapshot=ledger.accepted_snapshot(tmp_path/'snapshot.json')
    assert [r['event_id'] for r in snapshot['records']]==[accepted.event_id]
    assert json.loads((tmp_path/'snapshot.json').read_text())['schema_version']==1
