"""A confirmed PostgreSQL profile must survive the durable agent boundary."""
import json
from datetime import datetime, timezone

from researchclaw.core.artifacts import write_json
from researchclaw.harness.runtime import (
    AgentSpec, Session, ToolCall, ToolExecutor, ToolPolicy, ToolRegistry,
    ToolSpec, TraceStore,
)


def test_nested_database_timestamp_is_json_safe_before_state_persistence(tmp_path):
    timestamp=datetime(2026,12,1,4,0,tzinfo=timezone.utc)
    registry=ToolRegistry()
    registry.register(ToolSpec('profile','Confirmed profile',
        {'type':'object','properties':{},'additionalProperties':False},
        lambda:[{'content':'static data; exact answers','confirmed_at':timestamp}]))
    executor=ToolExecutor(registry,ToolPolicy(registry),TraceStore(tmp_path/'trace'))
    result=executor.execute('resume-profile',Session('fresh-session','public'),
        AgentSpec('researcher','Read confirmed profile',('profile',)),ToolCall('read','profile',{}))
    assert result.status=='success'
    # Strict state writer intentionally has no default=str escape hatch.
    path=tmp_path/'durable-observation.json'
    write_json(path,result.to_dict())
    recovered=json.loads(path.read_text(encoding='utf8'))
    assert recovered['output'][0]['content']=='static data; exact answers'
    assert datetime.fromisoformat(recovered['output'][0]['confirmed_at'])==timestamp
