from researchclaw.experiments.abc_review import scientific_packet,review_request,BASELINES
from researchclaw.core.artifacts import canonical_hash,file_hash
from researchclaw.experiments.scientific_review import host_assessment


def test_real_source_identity_and_host_ceiling_in_abc_packet(tmp_path):
    source=tmp_path/'compression.py';source.write_text('def query(): pass\n',encoding='utf8')
    report={'valid':True,'rows':[{'dataset':'fixture','n':10,'memory_ratio':.5,'performance':{key:{'p95_batch_ns':1.1 if key=='idea' else 1.0} for key in ['idea',*BASELINES]}}]}
    packet=scientific_packet(report,{'valid':True},source,[],canonical_hash('protocol'),canonical_hash('baseline'))
    request=review_request(packet,[],[])
    assert packet['trials'][0]['source_sha256']==file_hash(source)
    assert request['packet_hash']==canonical_hash(packet)
    assert request['host_claim_ceiling']['level']=='approaching'
    assert request['host_claim_ceiling']['can_stop'] is False
    # A missing registered comparison is not silently promoted to success.
    packet['comparisons'].pop()
    assert host_assessment(packet)['level']=='invalid'
