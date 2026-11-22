"""Record the user's batch acceptance and freeze an immutable training snapshot."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; BASE=ROOT/'self-revisev0.6/annotations/p5-retrieval-gold-r1'; REVIEW=BASE/'review.json'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    packet=json.loads(REVIEW.read_text(encoding='utf8'))
    if packet['status'] not in {'awaiting_human_review','human_review_complete'}: raise RuntimeError('unexpected review state')
    accepted_at=datetime.now(timezone.utc).isoformat()
    for record in packet['records']:
        review=record['gold_review']
        if review['review_status']=='pending':
            review['review_status']='accepted'; review['reviewer_notes']='Batch-confirmed by project owner: GPT silver reviewed and correct without edits.'
        if review['review_status']!='accepted': raise RuntimeError(f"unaccepted record: {record['annotation_id']}")
        review['reviewer_identity']='project_owner'; review['reviewed_at']=accepted_at
    packet['status']='human_review_complete'; packet['human_review']={'method':'batch confirmation after modification-style review','reviewer_identity':'project_owner','accepted':len(packet['records']),'changed':0,'reviewed_at':accepted_at}
    REVIEW.write_text(json.dumps(packet,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    review_sha=sha(REVIEW)
    snapshot={'schema_version':1,'status':'frozen','review_sha256':review_sha,'created_at':accepted_at,
        'selection_policy':packet['selection_policy'],'paper_count':packet['paper_count'],'question_count':packet['question_count'],
        'records':[{'annotation_id':r['annotation_id'],'paper_id':r['paper_id'],'question_id':r['question_id'],'split':r['split'],'question':r['question'],'candidates':r['candidates'],'gold':r['gold_review']} for r in packet['records']]}
    target=BASE/'accepted-snapshot.json'; target.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    manifest={'review_sha256':review_sha,'snapshot_sha256':sha(target),'accepted':len(snapshot['records']),'papers':packet['papers'],'training_eligible':False,'reason':'Only four papers; two contain no expand_retrieval examples, so paper-disjoint train/validation/holdout cannot all evaluate both classes.'}
    (BASE/'accepted-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(manifest,ensure_ascii=False))
if __name__=='__main__':main()
