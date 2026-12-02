"""Only public counters and deidentified versions may augment the LLM audit."""
import importlib
import json
from pathlib import Path


def test_numerical_audit_allowlist_excludes_private_text_and_identifiers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'scripts'))
    module=importlib.import_module('judge_production_research_tasks')
    def result(tool,output):return dict(tool=tool,result=dict(status='success',output=output))
    facts=module.public_audit_counts([
        result('read_research_profile',[dict(version=3,content='PRIVATE_PROFILE',owner='PRIVATE_OWNER',key='PRIVATE_KEY')]),
        result('inspect_paper_library',dict(corpora=[dict(papers=204,children=10955,root='PRIVATE_PATH')],uploaded_files=[dict(name='PRIVATE_FILE')])),
        result('read_conversation_message',dict(content='PRIVATE_CHAT'))])
    assert facts==[
        dict(kind='deidentified_confirmed_profile_versions',versions=[3]),
        dict(kind='public_library_counts',corpora=[dict(papers=204,children=10955)],staged_file_count=1)]
    assert 'PRIVATE' not in json.dumps(facts)
