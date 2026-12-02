"""One evidence-bound result-driven micro-review; never dispatches code."""
import json
from pathlib import Path
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness
from researchclaw.core.artifacts import write_json,workspace_lock
import run_packed_research as run
ROOT=run.ROOT;OUT=ROOT/'.cpu-runtime/packed-research-v7'
if __name__=='__main__':
    with workspace_lock(OUT/'final-micro-lock'):
        run.OUT=OUT
        plan=ResearchPlan(OUT/'plan')
        if not (OUT/'completion.json').exists():raise ValueError('Wait for bounded experiment/confirmation to finish')
        result=ReviewHarness(plan,OUT/'operations',evidence_root=ROOT).micro_review(run.model)
        write_json(OUT/'final-micro-review.json',dict(proposal=result,executed=False,reason='Campaign budget exhausted; no automatic continuation'))
        print(json.dumps(result,ensure_ascii=False),flush=True)
