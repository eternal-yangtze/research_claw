"""Run one evidence-required A14 single-paper deep-reading acceptance."""
from __future__ import annotations

import json,time
from pathlib import Path
from dotenv import dotenv_values

from evaluate_a14_joint_live import BASE, call, client, complete_run

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'self-revisev0.6/artifacts/a14-public-readiness-r1/single-paper.json'

def main():
    invite=dotenv_values(ROOT/'config/runtime/.env.web').get('RESEARCHCLAW_WEB_PASSWORD')
    opener=client();user=f'a14_single_{int(time.time())}';password='A14Single!2026'
    assert call(opener,'/auth/register','POST',{'user_id':user,'password':password,'invite_code':invite})[0]==201
    assert call(opener,'/auth/login','POST',{'user_id':user,'password':password})[0]==200
    status,session=call(opener,'/sessions','POST',{'project_id':'a14_joint'});assert status==201
    question=('只深读 Plato: Approximate Analytics over Compressed Time Series with Tight Deterministic Error Guarantees。'
        '根据实际读到的正文，分别说明论文解决的问题、压缩表示上的误差元数据、已明确支持的查询或表达式、'
        '不能从论文推出的内容，以及它对 A14 单序列 PLA/NeaTS 静态 P0 的可迁移部分。'
        '每个科学结论给出 chunk ID；不要把我们的逐点 epsilon 推导写成 Plato 原结论。')
    started=time.monotonic();status,admission=call(opener,'/chat','POST',{
        'project_id':'a14_joint','session_id':session['id'],'message':question,
        'mode':'single_paper_review','request_id':f'a14-single-{int(time.time())}'})
    assert status==202,(status,admission)
    run,recovered=complete_run(opener,admission,'single_paper_review')
    source_status,sources=call(opener,f"/runs/{admission['run_id']}/sources?project_id=a14_joint")
    passed=run['status']=='completed' and bool(run.get('answer')) and source_status==200 and bool(sources)
    report={'schema_version':1,'passed':passed,'seconds':round(time.monotonic()-started,3),
        'run':run,'recovered':recovered,'sources':sources,'question':question}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    if not passed:raise SystemExit(json.dumps(report,ensure_ascii=False))
    print(json.dumps({'passed':True,'seconds':report['seconds'],'sources':len(sources),'run_id':admission['run_id']},ensure_ascii=False))

if __name__=='__main__':main()
