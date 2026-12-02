import json

import pytest
from fastapi import HTTPException
from researchclaw_api.research_context import extract_document,chunk_document


def test_chatgpt_export_keeps_selected_branch_and_speaker_roles():
    value=[dict(title='Epsilon idea',current_node='answer',mapping={
        'root':dict(parent=None,message=None),
        'user':dict(parent='root',message=dict(author=dict(role='user'),content=dict(parts=['epsilon=0.01']))),
        'alternative':dict(parent='user',message=dict(author=dict(role='assistant'),content=dict(parts=['discarded alternate']))),
        'answer':dict(parent='user',message=dict(author=dict(role='assistant'),content=dict(parts=['unverified proposal'])))})]
    text,media=extract_document(json.dumps(value).encode(),'json')
    assert media=='application/json'
    assert 'Historical user' in text and 'Historical assistant' in text
    assert 'epsilon=0.01' in text and 'unverified proposal' in text
    assert 'discarded alternate' not in text
    assert 'not paper evidence' in text and chunk_document(text)


def test_conversation_json_rejects_cycles_and_unrecognized_shapes():
    for value in [dict(arbitrary='not a transcript'),dict(current_node='x',mapping={'x':dict(parent='x')})]:
        with pytest.raises(HTTPException) as error:
            extract_document(json.dumps(value).encode(),'json')
        assert error.value.status_code==422


def test_simple_transcript_preserves_user_and_assistant_without_promoting_memory():
    text,_=extract_document(json.dumps(dict(messages=[dict(role='user',content='Remember epsilon'),dict(role='assistant',content='A suggestion')])).encode(),'json')
    assert 'Historical user' in text and 'Historical assistant' in text
    assert 'private historical statements' in text
