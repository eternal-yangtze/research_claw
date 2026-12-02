"""One recorded LLM critique of harness invariants, not self-certified release."""
import json
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash,canonical_hash
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness
import run_a14_reflection as provider
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/harness-v4-a14'
def main():
    files=['src/researchclaw/experiments/'+name+'.py' for name in ('research_plan','scientific_review','review_harness','review_training')]
    files+=['backend/src/researchclaw_api/research_plans.py','tests/experiments/test_scientific_review.py']
    source=[dict(path=name,sha256=file_hash(ROOT/name),content=(ROOT/name).read_text(encoding='utf8')) for name in files]
    request=dict(task='Return JSON with hard_blockers, material_bugs, unsupported_claims, tests_to_add, safe_local_development_verdict. Audit actual code for replay and resume, baseline-only acceptance, false breakthroughs, user-approved revision fencing, literature evidence feedback, SFT/DPO leakage and mathematical loss, budget bypass. Be concrete with affected function and exploit/event sequence. This is silver source critique, no execution or gold certification. No productization work is in scope.',sources=source,
        actual_review=json.loads((OUT/'operations/review-for-user.json').read_text(encoding='utf8')))
    provider.OUT=OUT;harness=ReviewHarness(ResearchPlan(OUT/'plan'),OUT/'operations')
    response=harness.operation('source-audit-'+canonical_hash([r['sha256'] for r in source])[:12],'review',request,lambda q:provider.review('harness-source-audit',q))
    text=response.strip()
    if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
    write_json(OUT/'harness-source-audit.json',dict(silver=True,source_hashes={r['path']:r['sha256'] for r in source},review=json.loads(text)))
    print(json.dumps(dict(status='reviewed',paid_calls=1)),flush=True)
if __name__=='__main__':main()
