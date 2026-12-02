"""Resolve corpus-relative claim evidence; lexical checks are not entailment gold."""
from researchclaw.core.artifacts import canonical_hash

def assess_claims(claims,sources):
    index={s['sha256']:s for s in sources if s.get('sha256')}
    allowed={'directly_covered','partially_covered','potential_distinction','insufficient_evidence'}
    resolved=[]
    for claim in claims:
        if claim['status'] not in allowed:raise ValueError('Unknown claim status')
        evidence=[]
        for ref in claim.get('evidence',[]):
            source=index.get(ref['sha256'])
            if not source:raise ValueError('Unknown source hash')
            page=next((p for p in source.get('pages',[]) if p['page']==ref['page']),None)
            if not page or not ref.get('quote') or ref['quote'] not in page['text']:raise ValueError('Quote not observed on declared source page')
            evidence.append(dict(ref,title=source['title']))
        if claim['status']!='insufficient_evidence' and not evidence:raise ValueError('Observed evidence required')
        resolved.append(dict(claim,evidence=evidence,semantic_entailment='LLM silver or expert review required'))
    return dict(claims=resolved,evidence_hash=canonical_hash(resolved),coverage='supplied original corpus subset only',
        global_novelty_probability=None,human_gold=False)

def retrieve_experiences(plans,*,scope):
    """Exact scope only; revoked or unreviewed memories never become facts."""
    rows=[]
    for plan in plans:
        for experience in plan.get('experiences',[]):
            if experience.get('scope')==scope and not experience.get('revoked') and experience.get('evidence'):
                rows.append(dict(experience,plan_id=plan['id'],status='advisory_candidate_not_scientific_fact'))
    return rows
