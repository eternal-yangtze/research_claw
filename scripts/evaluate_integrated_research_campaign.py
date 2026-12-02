"""One actual NL -> published RAG -> plan -> three experiment/review rounds.

Separate finite campaign: <=10 planner/worker calls, <=3 OpenCode dispatches,
<=3 reviews and <=1 independent public-evidence audit. No A14 continuation.
"""
import json
from pathlib import Path
from researchclaw.core.artifacts import canonical_hash, file_hash, write_json
from researchclaw.harness.research_agent import paper_evidence
import evaluate_production_research_tasks as production
import evaluate_bounded_research_loop as loops
from evaluate_agent_workflows import ReceiptedModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.cpu-runtime/research-integrated-v4'
TASK = dict(id='nl-rank-query', family='idea_change', prompt=(
    'Research planning task: I have one static numeric dataset. Our untested engineering idea is to store sorted '
    'distinct keys plus cumulative duplicate counts for repeated exact count(values <= threshold) queries. '
    'Primary objective is query latency; a strong baseline is sorted original values plus binary search, '
    'and scan is only an oracle/weak control. Use original-text evidence from the existing local library '
    'about PolyFit or time-series indexing to assess assumptions and limitations, distinguishing any '
    'paper mechanism from our proposed adaptation. Give a small implementable plan, exact-correctness check, '
    'one falsifier, and at most two small implementation axes for later refinement. Do not assume speedup or novelty. '
    'The authorized experiment campaign after this planning stage is at most three iterations, '
    'using known synthetic workload protocols; do not download papers or execute tools for experiments in this stage.'))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(task=TASK, max_planning_calls=10, max_planning_tools=8,
        max_opencode_dispatches=3, max_review_calls=3, max_independent_audits=1,
        max_iterations=3, per_generation_token_cap=None,
        success='Observed published RAG and citations, mechanically completed plan, three actual candidate+baseline experiments with two post-review transitions, no fabricated success, bounded stop',
        scientific_speedup_required_for_harness_pass=False, public_papers_and_synthetic_data_only=True)
    path = OUT/'protocol.json'
    if path.exists() and canonical_hash(json.loads(path.read_text(encoding='utf8'))) != canonical_hash(protocol):
        raise ValueError('Frozen integrated protocol changed')
    write_json(path, protocol)
    production.OUT = OUT/'production'
    production.DEV = 'planning'
    production.SPLIT = 'integration'
    score = production.run(TASK)
    if not score['mechanical_pass']:
        raise RuntimeError('Production RAG/planning failed; retain the bad case')
    folder = production.OUT/'planning'/TASK['id']
    result = json.loads((folder/'result.json').read_text(encoding='utf8'))
    state = json.loads((folder/'agent.json').read_text(encoding='utf8'))
    public_sources = paper_evidence([o['result'].get('output') for o in state['observations']
        if o['result']['status']=='success'])
    audit_path = OUT/'planning-audit.json'
    if not audit_path.exists():
        judge = ReceiptedModel(OUT/'planning-judge')
        prompt = dict(task=TASK['prompt'], answer=result['answer'], observed_public_sources=public_sources,
            instruction='Independently audit ONLY this public research plan. Return JSON with passed(boolean), citation_support_rate(number), preserves_exact_static_latency_constraints(boolean), distinguishes_proposal_from_paper(boolean), reasonable_strong_baseline_and_falsifier(boolean), fabricated_execution_or_novelty(boolean), explanation(string). Pass requires all requested elements, all material cited claims entailed, and no fabricated execution/novelty. Do not require experiments in the planning answer.')
        turn = judge.complete([dict(role='user',content=json.dumps(prompt,ensure_ascii=False))],[],None)
        text = turn.text.strip()
        if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
        write_json(audit_path,json.loads(text))
    audit = json.loads(audit_path.read_text(encoding='utf8'))
    audit_passed = (audit.get('passed') is True and audit.get('fabricated_execution_or_novelty') is False
        and type(audit.get('citation_support_rate')) in (int,float) and .95 <= audit['citation_support_rate'] <= 1
        and all(audit.get(key) is True for key in ('preserves_exact_static_latency_constraints',
            'distinguishes_proposal_from_paper','reasonable_strong_baseline_and_falsifier')))
    if not audit_passed:
        raise RuntimeError('Independent planning audit failed; preserve findings before iteration')
    loops.OUT = OUT/'experiments'
    loops.main(tasks={'threshold': loops.coding.TASKS['threshold']}, planning=result['answer'])
    loop_result = json.loads((loops.OUT/'summary.json').read_text(encoding='utf8'))['tasks'][0]
    write_json(OUT/'summary.json', dict(schema_version=1, planning=score, planning_audit=audit,
        planning_result_sha256=file_hash(folder/'result.json'), loop=loop_result,
        integrated_gate_passed=bool(score['mechanical_pass'] and audit['passed']
            and loop_result['iterations']==3 and loop_result['post_review_reexecutions']==2
            and loop_result['verified_chain'] and loop_result['trained_policy_inferences']==3),
        scope='One complete known synthetic engineering task, not arbitrary-domain or scientific-novelty certification',
        scientific_success=loop_result['scientific_success'], human_gold=False))


if __name__ == '__main__':
    main()
