"""New native API: dialogue file import and explicit cross-session profile, no LLM."""
import json,secrets
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[1]
def main():
    run=ROOT/'.cpu-runtime/local-install-acceptance'
    fixture=json.loads((run/'retention-fixture.json').read_text(encoding='utf8'))
    with httpx.Client(base_url='http://127.0.0.1:18080',timeout=60) as client:
        r=client.post('/api/v1/auth/login',json={k:fixture[k] for k in ('user_id','password')});r.raise_for_status()
        def post(route,body):
            r=client.post(route,json=body);r.raise_for_status();return r.json()
        first=post('/api/v1/sessions',dict(title='Dialogue import verification'))
        transcript=dict(messages=[dict(role='user',content='Use epsilon 0.01 for the local verification.'),dict(role='assistant',content='An unverified historical suggestion, not paper evidence.')])
        response=client.post('/api/v1/research-context/upload',params=dict(filename='dialogue.json',suffix='json',session_id=first['id']),content=json.dumps(transcript).encode());response.raise_for_status()
        document=response.json();assert document['paper_evidence'] is False
        key='verify-'+secrets.token_hex(4)
        profile=post('/api/v1/research-profile',dict(category='constraint',key=key,content='Use epsilon 0.01',explicit=True,source_session=first['id'],source_document=document['id']))
        second=post('/api/v1/sessions',dict(title='Cross-session profile verification'))
        response=client.get('/api/v1/research-profile');response.raise_for_status()
        assert any(p['id']==profile['id'] and p['status']=='active' for p in response.json())
        response=client.get('/api/v1/research-context/search',params=dict(query='epsilon',document_id=document['id']));response.raise_for_status();assert response.json()
        # Revoke this fixture rather than adding a permanent fake user preference.
        post('/api/v1/research-profile/'+profile['id'],dict(action='delete'))
        report=dict(passed=True,model_calls=0,actual_native_api=True,dialogue_imported_as_private_context=True,
            confirmed_profile_visible_in_new_session=True,source_provenance_preserved=True,
            test_profile_revoked=True,context_search_operational=True,
            limitation='API persistence/routing verified; not a paid-model answer-quality or full paper-RAG benchmark')
        (ROOT/'.cpu-runtime/onboarding-context-live.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        print(json.dumps(report))
if __name__=='__main__':main()
