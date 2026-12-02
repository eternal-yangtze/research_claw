"""Finite anonymous silver assessment after trajectories and confirmation.

Same provider/model means correlated judges, never expert/human gold.
"""
import concurrent.futures
import random
from researchclaw.core.artifacts import canonical_hash,file_hash,write_json,workspace_lock
import run_abc_research as run


def main():
    with workspace_lock(run.OUT/'blind-judge-lock'):
        freeze=run.read(run.OUT/'confirmation-freeze.json')
        if len(freeze)!=27:raise ValueError('Freeze all main candidates before judging')
        unique={}
        for path in sorted((run.OUT/'main').glob('**/round.json')):
            row=run.read(path)
            if row['plan']:unique.setdefault(canonical_hash(row['plan']),row)
        rows=list(unique.values());random.Random(8801).shuffle(rows)
        manifest=dict(script_sha256=file_hash(__file__),model='gpt-6.1-sol',independent_conversations=2,same_model_correlated=True,human_gold=False,concurrent_requests=6,max_dispatches=2*len(rows),feedback_to_agents=False,plan_count=len(rows),rubric_dimensions=['problem','evidence','mechanism','difference','falsifiability','baseline_fairness','coverage','reproducibility'])
        path=run.OUT/'blind-judgments/manifest.json'
        if path.exists() and run.read(path)!=manifest:raise ValueError('Judging protocol changed')
        write_json(path,manifest)
        evidence=run.read(run.OUT/'evidence.json')
        def judge(index,row,judge_id):
            context=dict(evidence=evidence,rubric='Score each 0..3: problem,evidence,mechanism,difference,falsifiability,baseline_fairness,coverage,reproducibility. Flag unsupported citations/false scientific success. Assess plan as stated, do not assume access to experimental feedback. Difference is scoped distinction, not global novelty. Return JSON {scores:{eight named dimensions:int},fatal_flags:[strings],rationale:string}. You are an independent blind silver judge, not the experimental Reviewer.',task='Single-series bounded-error compression and SUM/MEAN queries',plan=row['plan'])
            run.model_call(run.OUT/'blind-judgments'/f'{index:03d}-{judge_id}',context,300)
            print(f'JUDGED {index:03d}-{judge_id}',flush=True)
        errors=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futures={pool.submit(judge,i,row,j):[i,j] for i,row in enumerate(rows) for j in range(2)}
            for future in concurrent.futures.as_completed(futures):
                try:future.result()
                except Exception as error:
                    errors.append(dict(id=futures[future],error=repr(error)));write_json(run.OUT/'blind-judgments/errors.json',errors)
        write_json(run.OUT/'blind-judgments/index.json',[dict(id=i,plan_hash=canonical_hash(r['plan'])) for i,r in enumerate(rows)])
        if errors:raise RuntimeError('Blind judging has failures/unknown effects; no automatic replay')


if __name__=='__main__':main()
