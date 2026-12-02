"""One independent confirmation of the closest valid candidate after batch pause.

This does not weaken the frozen joint gate or convert a negative batch into
success. Selection is development-only, explicitly exploratory, before CO2.
"""
import json
import run_a14_idea_revision as campaign
from researchclaw.core.artifacts import write_json,file_hash,workspace_lock
OUT=campaign.OUT
def main():
    with workspace_lock(OUT):
        if not (OUT/'batch-pause.json').exists():raise RuntimeError('Wait for bounded campaign to finish; no concurrent or unknown paid dispatch replay')
        selection=OUT/'closest-selection.json'
        if selection.exists():selected=json.loads(selection.read_text(encoding='utf8'))
        else:
            candidates=[]
            for path in OUT.glob('iteration-*/development-evaluation.json'):
                report=json.loads(path.read_text(encoding='utf8'))
                rows=[r for r in report['rows'] if not r['dataset'].startswith('synthetic')]
                if report['valid'] and rows:candidates.append((max(r['latency_ratio_to_strongest'] for r in rows),int(path.parent.name.split('-')[-1])))
            score,index=min(candidates)
            selected=dict(iteration=index,worst_empirical_latency_ratio=score,source_hash=file_hash(OUT/f'iteration-{index}/candidate/compression.py'),selected_before_confirmation=True,selection_policy='exploratory selection AFTER development: minimize worst empirical latency ratio, tie smaller index; frozen joint target unchanged',heldout='CO2 not supplied to model and never used for revision')
            write_json(selection,selected);campaign.rc.record('RC.selection',selected,'Freeze closest valid development candidate; one independent CO2 confirmation, no tuning thereafter.')
        index=selected['iteration'];folder=OUT/f'iteration-{index}'
        assert selected['source_hash']==file_hash(folder/'candidate/compression.py')
        development=json.loads((folder/'development-evaluation.json').read_text(encoding='utf8'))
        confirmation=campaign.evaluate(index,'confirmation')
        contract=json.loads((OUT/'frozen-contract.json').read_text(encoding='utf8'))
        final=campaign.rc.review('closest-final-review',dict(role='RC independent skeptical LLM reviewer, silver not human',question='Assess the ACTUAL new idea candidate and independent CO2 confirmation. The original joint storage+latency gate failed at batch boundary. Distinguish observed query-latency proximity from frozen joint success; NEVER weaken or retroactively pass the gate. Analyze short-series storage overhead, query/build cost, certificate validity, benchmark wrappers/clock noise and whether another idea is needed. Novelty is not established from a few corpus excerpts. No more CO2 tuning. Return clear feasible result and limitations.',selection=selected,contract=contract,development=development,confirmation=confirmation,idea=campaign.SPEC,novelty_status='not established; no global novelty claim',private_originals_included=False))
        devrows=[r for r in development['rows'] if not r['dataset'].startswith('synthetic')]
        near=development['valid'] and confirmation['valid'] and all(r['latency_ratio_to_strongest']<=1.25 for r in devrows+confirmation['rows'])
        joint=bool((development.get('target_met') or development.get('approach_target_met')) and (confirmation.get('target_met') or confirmation.get('approach_target_met')))
        write_json(OUT/'closest-confirmation-summary.json',dict(selected=selected,confirmation_valid=confirmation['valid'],observed_latency_proximity=near,observational_threshold='<=1.25x strongest certified prefix, descriptive only; storage NOT omitted from frozen gate',frozen_joint_target_met=joint,full_research_complete=False,formal_can_stop=False,final_review=final))
        print(json.dumps(dict(selected_iteration=index,confirmation_valid=confirmation['valid'],observed_latency_proximity=near,frozen_joint_target_met=joint)),flush=True)
if __name__=='__main__':main()
