"""Select a small paper-concentrated P5 annotation packet; never select the full corpus."""
from __future__ import annotations
import hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'self-revisev0.5/artifacts/fetched/workspace/p3/fullcorpus-r1/data.json'
OUT=ROOT/'self-revisev0.6/annotations/p5-retrieval-gold-r1'
PAPERS=('qasper:1809.04960','qasper:1612.05310','qasper:1901.02262','qasper:1704.00939')

def main():
    rows=json.loads(SOURCE.read_text(encoding='utf8')); grouped=defaultdict(list)
    for row in rows:
        if row['benchmark']=='qasper' and row['split']!='train' and row['paper_id'] in PAPERS: grouped[row['paper_id']].append(row)
    selected=[]
    for paper in PAPERS:
        # Keep questions consecutive by paper; include every available question for these four papers.
        selected.extend(sorted(grouped[paper],key=lambda r:r['question_id']))
    if not 16<=len(selected)<=20 or len(grouped)!=4: raise RuntimeError('representative packet bounds changed')
    records=[]
    for ordinal,row in enumerate(selected,1):
        candidates=[]
        for i,(ident,text,label,bm,dense,rrf) in enumerate(zip(row['document_ids'][:10],row['documents'][:10],row['labels'][:10],row['bm25_scores'][:10],row['dense_scores'][:10],row['rrf_scores'][:10])):
            candidates.append({'id':i,'document_id':ident,'text':text[:1200],'frozen_label_for_audit_only':label,
                               'bm25':bm,'dense':dense,'rrf':rrf})
        records.append({'annotation_id':f'p5g-{ordinal:03d}','paper_id':row['paper_id'],'question_id':row['question_id'],
            'split':row['split'],'question':row['question'],'bad_case_tags':(['zero_known_positive_top40'] if not any(row['labels']) else [])+(['no_known_positive_top5'] if not any(row['labels'][:5]) else []),
            'candidates':candidates,'silver':None,'gold_review':None})
    OUT.mkdir(parents=True,exist_ok=True)
    packet={'schema_version':1,'status':'awaiting_silver','selection_policy':'four representative papers, all their available heldout questions, consecutive by paper; never full corpus',
            'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'paper_count':len(PAPERS),'question_count':len(records),'papers':list(PAPERS),'records':records}
    (OUT/'packet.json').write_text(json.dumps(packet,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    guide='''# P5 检索缺口修改式金标说明\n\n本批只含 4 篇论文，题目按论文连续排列。请直接修改 `review.json` 每题的 `gold_review`，不要改 `silver`、候选 ID 或论文/题目身份。\n\n每题需要检查：\n\n1. `answerable_from_candidates`：top10 是否足以回答。\n2. `answer`：只依据候选文本给出答案；不足时保留明确缺口，不凭记忆补写。\n3. `evidence`：保留真正支持答案的候选 ID、等级和逐字引文。等级为 0 无关、1 主题相关但不足、2 部分支持、3 直接支持。\n4. `route`：`keep_cpu` 表示当前候选充分；`expand_retrieval` 表示需要扩大检索；`escalate_generation` 表示证据已有但综合困难。\n5. `review_status`：修改完成后改成 `accepted`；无法判断改成 `needs_second_review`。\n6. `reviewer_notes`：说明修正原因，尤其标出 teacher 误判、候选缺失、问题含糊或论文上下文不足。\n\n`silver` 是 GPT-6.1 的原始银标，`gold_review` 初始复制银标，供修改式金标。原始数据集标签只用于抽样审计，不要求盲从；发现未标注但确实相关的候选时可以保留并说明。\n'''
    (OUT/'README.md').write_text(guide,encoding='utf8')
    print(json.dumps({'output':str(OUT/'packet.json'),'papers':len(PAPERS),'questions':len(records),'tags':dict(Counter(t for r in records for t in r['bad_case_tags']))}))
if __name__=='__main__': main()
