"""Actual completed-study resume and scoped experience retrieval; zero paid calls."""
import json,os,subprocess,sys
from pathlib import Path
from researchclaw.core.artifacts import file_hash,write_json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/a14-s6-s9-v1'
def main():
    markers=lambda:{str(p.relative_to(OUT)):file_hash(p) for p in OUT.rglob('*dispatch.json')}
    before=markers()
    result=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/run_a14_reflection.py')],capture_output=True,text=True,check=True)
    assert markers()==before,'Resume changed paid-call records'
    os.environ.update(RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL='',RESEARCHCLAW_SHARED_CORPUS='off')
    from fastapi.testclient import TestClient
    from researchclaw_api.main import create_app
    from researchclaw.experiments.research_plan import ResearchPlan
    completion=json.loads((OUT/'completion.json').read_text(encoding='utf8'))
    with TestClient(create_app(workspace=ROOT/'.cpu-runtime/s5-live-v1/web',password='s5-isolated',secret='s'*40)) as client:
        client.post('/api/v1/auth/login',json=dict(user_id='s5_acceptance',password='S5Personal!2026')).raise_for_status()
        plan=client.get('/api/v1/research-plans/'+completion['plan_id']).json()
        assert len(plan['iterations'])==4 and all(i['status']=='evaluated' for i in plan['iterations'])
        assert all(r['kind']=='llm_delegate' for r in plan['reviews'])
        scope=plan['experiences'][-1]['scope']
        body=dict(goal='Apply scoped experience to a new static sum/mean planning task',steps=[dict(id='check',depends_on=[],acceptance='advisory evidence scope')],success_criteria={'scope':'planning verification only, no performance claim'},experience_scope=scope)
        response=client.post('/api/v1/research-plans',json=body);response.raise_for_status();next_plan=response.json()
        assert any(row['plan_id']==plan['id'] for row in next_plan['experience_candidates'])
        body['experience_scope']='unrelated streaming multiproduct problem'
        other=client.post('/api/v1/research-plans',json=body).json();assert other['experience_candidates']==[]
        root=ROOT/'.cpu-runtime/s5-live-v1/web/users/s5_acceptance/projects/default/research-plans'/plan['id']
        assert ResearchPlan(root).verify_chain()
        report=dict(passed=True,paid_dispatch_markers_preserved=len(before),paid_calls_added=0,
            persisted_iterations=4,recovered_plan_id=plan['id'],hash_chain_valid=True,
            scoped_experience_hits=len(next_plan['experience_candidates']),unrelated_scope_hits=0,
            learning_provenance='LLM delegated, not human gold',learning_gain='retrieval/isolation operationally verified; no unmeasured cross-task accuracy improvement',
            actual_followup_request=body,actual_followup_response=other)
    write_json(OUT/'recovery-and-learning.json',report);print(json.dumps(report))
if __name__=='__main__':main()
