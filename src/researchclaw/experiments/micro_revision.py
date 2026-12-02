"""A finite, auditable local search contract for result-driven idea changes."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from researchclaw.core.artifacts import canonical_hash

class MicroRevision(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    evidence_packet_hash: str
    diagnosis: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    changed_axes: list[Literal['block_size', 'packing', 'certificate', 'endpoint_decode', 'build_selection']] = Field(min_length=1,max_length=2)
    change: str = Field(min_length=1)
    expected_effect: str = Field(min_length=1)
    falsifier: str = Field(min_length=1)
    keep_protocol: Literal[True]
    decision: Literal['iterate', 'stop_no_progress', 'stop_scoped', 'stop_budget']

def validate_micro_revision(value, packet):
    result=MicroRevision.model_validate(value)
    if result.evidence_packet_hash != canonical_hash(packet):
        raise ValueError('Stale result-driven revision')
    if not set(result.evidence_ids)<={e['id'] for e in packet['evidence']}:
        raise ValueError('Unobserved micro-revision evidence')
    if len(set(result.changed_axes))!=len(result.changed_axes):
        raise ValueError('Duplicate revision axis')
    if result.decision=='stop_scoped':
        from researchclaw.experiments.scientific_review import host_assessment
        if not host_assessment(packet)['can_stop']:
            raise ValueError('Reviewer cannot create a scientific stop signal')
    return result.model_dump()
