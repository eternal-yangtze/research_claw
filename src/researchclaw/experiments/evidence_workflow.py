"""Single-actor analyze -> real tools -> revise research workflow.

No reviewer persona or model-generated tool verdicts. All observations have
provenance, finite budgets, and explicit unknown outcomes.
"""
from __future__ import annotations
from pathlib import Path
import math
import json
import re
import threading
from researchclaw.core.artifacts import canonical_hash

TOOL_NAMES = {'search_local_papers', 'search_recent_papers', 'audit_experiment'}


def validate_checks(value):
    if not isinstance(value, dict) or not isinstance(value.get('analysis'), str):
        raise ValueError('Analysis required')
    checks = value.get('tool_calls')
    if not isinstance(checks, list) or len(checks) != 3:
        raise ValueError('Exactly three bounded checks required')
    if {c.get('name') for c in checks if isinstance(c, dict)} != TOOL_NAMES:
        raise ValueError('Local literature, recent literature and objective audit required')
    for c in checks:
        if set(c) != {'name', 'arguments'} or not isinstance(c['arguments'], dict):
            raise ValueError('Invalid tool request')
        if c['name'] != 'audit_experiment':
            q = c['arguments'].get('query')
            if set(c['arguments']) != {'query'} or not isinstance(q, str) or not q.strip() or len(q) > 500:
                raise ValueError('Search query must be 1..500 characters')
        elif c['arguments']:
            raise ValueError('Experiment audit takes host evidence only')
    return checks


def audit_experiment(report):
    rows = report.get('rows', [])
    if not report.get('valid') or not rows:
        return dict(verdict='contradicted', claim='candidate_is_feasible', failures=report.get('failures', []))
    observations=[]
    for row in rows:
        perf=row['performance'];idea=perf['idea']['p95_batch_ns']
        references={b:perf[b]['p95_batch_ns'] for b in ('raw_prefix','fixed_quantized','float32_prefix')}
        if not all(isinstance(x,(int,float)) and math.isfinite(x) and x>0 for x in [idea,*references.values()]):
            raise ValueError('Nonfinite or nonpositive timing')
        ratio=max(idea/x for x in references.values());memory=row['resident']['idea']/row['resident']['raw_prefix']
        observations.append(dict(dataset=row['dataset'],recomputed_latency_ratio=ratio,
            reported_latency_ratio=row['latency_ratio'],ratio_matches=math.isclose(ratio,row['latency_ratio'],rel_tol=1e-10),
            recomputed_memory_ratio=memory,pointwise_passed=row['pointwise_error']<=row['epsilon'],
            space_passed=memory<=.8,approach_passed=ratio<=1.25 and memory<=.8,
            compared_baselines=references,build_ns=row['build_ns']))
    return dict(verdict='supported' if all(x['approach_passed'] and x['pointwise_passed'] and x['ratio_matches'] for x in observations) else 'contradicted',
        claim='candidate_meets_frozen_approach_target',observations=observations,
        evidence_sha256=canonical_hash(report),limitations='Measured development evidence only. Does not prove all-input correctness or causality of a proposed bottleneck.')


class EvidenceTools:
    def __init__(self, root):
        self.root=Path(root);self.lock=threading.Lock();self.library=None
        inventory=self.root/'self-revisev0.5/baseline/p012-final/paper-inventory.local.json'
        self.public_ids={r['paper_id']:r['content_hash'] for r in json.loads(inventory.read_text(encoding='utf8'))} if inventory.exists() else {}
        from researchclaw.papers.connectors import LiteratureSearch
        self.online=LiteratureSearch(None,timeout=20)

    def local(self,query):
        # Use the real published domain library, not just initial excerpts.
        with self.lock:
            if self.library is None:
                from types import SimpleNamespace
                from researchclaw.core.qdrant_store import build_research_store
                from researchclaw.application.paper_library import PaperLibrary
                corpus=self.root/'knowledge_base/rag_corpora/time_series_domain_release_v3_1'
                store=build_research_store(corpus)
                self.library=PaperLibrary(SimpleNamespace(store=store,workspace=corpus))
            hits=self.library.search(query,limit=4)
            output=[]
            for h in hits:
                metadata=None
                for store in self.library.stores:
                    metadata=store.get_paper(h['paper_id'])
                    if metadata:break
                # Only registered public scholarly identities can leave the host.
                # Uploaded chats/private A14 notes have no such identity.
                registered=(metadata and self.public_ids.get(h['paper_id'])==metadata.get('content_hash') and h['paper_id'] in self.public_ids)
                if not metadata or not (registered or metadata.get('doi') or re.search(r'(arxiv\.org|doi\.org|acm\.org|ieee\.org|vldb\.org|springer\.com)',str(metadata.get('source_url') or ''))):
                    continue
                keys=('chunk_id','paper_id','paper_title','section','page','text','source_hash','corpus_version','retrieval')
                row={k:h.get(k) for k in keys};row['text']=str(row.get('text') or '')[:7000]
                row['evidence_sha256']=canonical_hash(row);output.append(row)
            status=self.library.status()
        return dict(verdict='unknown',hits=output,library=status,
            claim='existing_work_matches_current_mechanism',
            note='Retrieved passages support only their stated claims. Similarity is not method equivalence; inspect evidence before novelty claims.')

    def execute(self,name,arguments,report):
        if name not in TOOL_NAMES:
            raise ValueError('Unregistered tool')
        try:
            if name=='search_local_papers':result=self.local(arguments['query'])
            elif name=='search_recent_papers':
                result=self.online.search_metadata(arguments['query'],sources=('arxiv','crossref'),limit=3,recent=True)
                # Preserve full original result on disk; bounded actor context.
                for p in result['papers']:
                    p['abstract']=(p.get('abstract') or '')[:5000]
            else:result=audit_experiment(report)
            return dict(tool=name,arguments=arguments,status='completed',result=result,
                        observation_sha256=canonical_hash(result),untrusted_external_content=True)
        except Exception as error:
            return dict(tool=name,arguments=arguments,status='failed',result=dict(verdict='unknown',error=type(error).__name__+': '+str(error)[:600]),
                        note='Tool failure is not evidence of absence or correctness. No automatic retry.')


def validate_grounding(plan,observations):
    """Require traceable observations; do not pretend this proves entailment."""
    used=plan.get('tool_evidence_used')
    if not isinstance(used,list) or len(used)<1:
        raise ValueError('Final C decision must cite tool observations')
    allowed={o.get('observation_sha256') for o in observations if o.get('observation_sha256')}
    if any(not isinstance(x,dict) or x.get('observation_sha256') not in allowed or not isinstance(x.get('effect_on_plan'),str) for x in used):
        raise ValueError('Invented tool evidence or missing decision effect')
    if plan.get('novelty_status') not in ('known_related','possible_overlap','unresolved'):
        raise ValueError('No global novelty conclusion from finite discovery')
    return plan
