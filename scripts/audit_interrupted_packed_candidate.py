"""Evaluate the already-paid interrupted candidate; no model or confirmation.

Supplementary retrospective development audit only. Never reselect the final
candidate using the already disclosed confirmation or rewrite historical data.
"""
import json,copy
from pathlib import Path
from researchclaw.core.artifacts import file_hash,write_json,workspace_lock
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness
import run_packed_research as run
ROOT=run.ROOT;OUT=ROOT/'.cpu-runtime/packed-v6-supplementary-audit'
if __name__=='__main__':
    with workspace_lock(OUT/'audit-lock'):
        run.DRIVER=ROOT/'scripts/packed_idea_evaluator_v3.py'
        old=ResearchPlan(ROOT/'.cpu-runtime/packed-research-v6/plan').read();source=ROOT/'.cpu-runtime/packed-research-v6/iteration-1/candidate/compression.py'
        data=json.loads((ROOT/'.cpu-runtime/packed-research-v7/datasets.json').read_text())
        contract=copy.deepcopy(old['iterations'][-1]['contract']);contract['protocol']='supplementary-retrospective-development-only'
        contract['evaluation_protocol']['evaluator_sha256']=file_hash(run.DRIVER)
        plan=ResearchPlan(OUT/'plan');harness=ReviewHarness(plan,OUT/'operations',evidence_root=ROOT)
        if not plan.path.exists():
            s=plan.create('Audit already-paid interrupted candidate on development only; no reselection or fresh success claim',[dict(id='audit',acceptance='Real existing source independently evaluated')],owner='local-researcher',project='retrospective-packed-audit',success_criteria=contract['review_gate'],structured_reviews=True,limits=dict(max_iterations=1,max_operations=1,max_consecutive_failures=1))
            s=harness.action('begin',dict(contract=contract));code=dict(source=str(source),source_sha256=file_hash(source))
            result=harness.operation('independent-evaluation','evaluation',dict(code=code,contract=contract),lambda req:run.evaluate(code,contract,'development',data,OUT))
            harness.action('result',dict(contract_hash=s['iterations'][-1]['contract_hash'],result=result['result'],review_packet=result['review_packet'],artifacts=result['artifacts']))
            write_json(OUT/'completion.json',dict(valid=result['result']['valid'],retrospective=True,confirmation_reopened=False,candidate_reselected=False,no_model_calls=True,scientific_claim=False))
        print((OUT/'completion.json').read_text(),flush=True)
