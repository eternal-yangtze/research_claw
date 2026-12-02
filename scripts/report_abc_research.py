"""Recompute ABC evidence, independent timing, blind judgments and plots."""
import collections
import json
import math
import statistics
import os
from pathlib import Path
from researchclaw.core.artifacts import write_json,canonical_hash,file_hash
import run_abc_research as run

ROOT=run.ROOT;OUT=run.OUT;DELIVERY=ROOT/'self-revisev0.8/results'


def mean(xs):return statistics.mean(xs) if xs else None


def main():
    DELIVERY.mkdir(parents=True,exist_ok=True)
    run.report();summary=run.read(OUT/'summary.json');timings=[];judgments=[]
    freeze=run.read(OUT/'confirmation-freeze.json') if (OUT/'confirmation-freeze.json').exists() else []
    for item in freeze:
        directory=OUT/Path(item['trajectory']).parent
        reports=[run.read(p) for p in sorted((directory/'confirmation').glob('process-*/evaluation.json'))]
        valid=len(reports)==10 and all(p['valid'] and all(r['memory_ratio']<=.8 for r in p['rows']) for p in reports)
        ratios=[max(r['latency_ratio'] for r in p['rows']) for p in reports if p['valid']]
        timings.append(dict(trajectory=item['trajectory'],valid=valid,processes=len(reports),paired_process_ratios=ratios,median_ratio=statistics.median(ratios) if ratios else None,mean_ratio=mean(ratios),source_hash=item['source_hash']))
    for path in sorted((OUT/'blind-judgments').glob('*/receipt.json')):
        result=run.read(path)['result']
        try:
            parsed=run.parse_object(result['text']);scores=parsed['scores']
            dimensions=('problem','evidence','mechanism','difference','falsifiability','baseline_fairness','coverage','reproducibility')
            if set(scores)!=set(dimensions) or any(type(v) is not int or not 0<=v<=3 for v in scores.values()):raise ValueError('Invalid rubric scores')
            judgments.append(dict(id=path.parent.name,valid=True,**parsed))
        except (ValueError,KeyError) as error:judgments.append(dict(id=path.parent.name,valid=False,error=str(error)))
    # Same task/repeat, not query-level pseudo-replication.
    effects=[]
    for pair in summary['paired_effects']:
        matched={}
        for group in 'ABC':
            path=f'main/{pair["config"]}-r{pair["repeat"]}/{group}/trajectory.json'
            matched[group]=next((t for t in timings if t['trajectory'].replace('\\','/')==path),None)
        effects.append(dict(config=pair['config'],repeat=pair['repeat'],C_minus_B=(matched['C']['median_ratio']-matched['B']['median_ratio']) if matched['C'] and matched['B'] and matched['C']['valid'] and matched['B']['valid'] else None,B_minus_A=(matched['B']['median_ratio']-matched['A']['median_ratio']) if matched['B'] and matched['A'] and matched['B']['valid'] and matched['A']['valid'] else None))
    costs=[]
    for path in OUT.glob('**/provider-response.json'):
        raw=run.read(path);costs.append(dict(path=str(path.relative_to(OUT)),usage=raw.get('usage'),model=raw.get('model'),fingerprint=raw.get('system_fingerprint')))
    nested=[dict(path=str(p.relative_to(OUT)),**run.read(p)) for p in OUT.glob('**/coding-usage.json')]
    judge_index=run.read(OUT/'blind-judgments/index.json') if (OUT/'blind-judgments/index.json').exists() else []
    complete=summary['main_trajectories']==27 and len(timings)==27 and all(t['processes']==10 or t['source_hash'] is None for t in timings) and not summary['unknown_operations'] and bool(judge_index) and len(judgments)==2*len(judge_index) and all(j['valid'] for j in judgments)
    confirmation_effects=[e['C_minus_B'] for e in effects if e['C_minus_B'] is not None]
    conclusion='incomplete'
    if complete:
        conclusion='descriptive_C_faster_mean_not_a_significance_claim' if confirmation_effects and mean(confirmation_effects)<0 else 'reviewer_benefit_not_established'
    from researchclaw.experiments.abc_review import checked_review
    review_validation=[]
    for receipt in (OUT/'main').glob('*/C/round-*/reviewer/receipt.json'):
        request=run.read(receipt.parent/'request.json');response=run.read(receipt)['result']
        try:
            checked_review(run.parse_object(response['text']),request['packet'])
            review_validation.append(dict(path=str(receipt.relative_to(OUT)),valid=True))
        except (ValueError,KeyError) as error:review_validation.append(dict(path=str(receipt.relative_to(OUT)),valid=False,error=str(error)))
    evidence=dict(engineering_complete=complete,conclusion=conclusion,confirmation=timings,paired_confirmation_effects=effects,blind_judgments=judgments,review_validation=review_validation,direct_cost_records=costs,nested_cost_records=nested,scope='One public empirical series, three constraint configs; exploratory only',statistics='Individual paired blocks shown; no domain-wide significance claim',summary=summary)
    write_json(DELIVERY/'acceptance.json',evidence)
    write_json(DELIVERY/'artifact-manifest.json',[dict(path=str(p.relative_to(ROOT)),sha256=file_hash(p)) for p in OUT.glob('**/*') if p.is_file() and p.suffix in ('.json','.py') and 'opencode-runtime' not in str(p)])
    # Real numeric data only; failed trajectories remain separately visible.
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
    for ax,config in zip(axes,run.CONFIGS):
        for group,color in zip('ABC',('tab:blue','tab:orange','tab:green')):
            for row in summary['groups'][group]:
                if row['config']!=config['id']:continue
                ys=[float('nan') if s is None else s for s in row['round_scores']]
                ax.plot(range(1,len(ys)+1),ys,color=color,alpha=.45,marker='o',label=group if row['repeat']==0 else None)
        ax.axhline(1,color='black',linestyle='--');ax.axhline(1.25,color='gray',linestyle=':');ax.set_title(config['id']);ax.set_xlabel('Iteration');ax.legend()
    axes[0].set_ylabel('Current feasible query latency / fastest prefix')
    fig.tight_layout();fig.savefig(DELIVERY/'actual-trajectories.png',dpi=160);plt.close(fig)
    # Map anonymous plan IDs back only after all experiment/confirmation ends.
    by_hash={entry['plan_hash']:entry['id'] for entry in judge_index}
    judge_by_id={entry['id']:entry for entry in judgments if entry['valid']}
    dimensions=('problem','evidence','mechanism','difference','falsifiability','baseline_fairness','coverage','reproducibility')
    fig,axes=plt.subplots(2,4,figsize=(15,7),sharey=True)
    for ax,dimension in zip(axes.flat,dimensions):
        for group,color in zip('ABC',('tab:blue','tab:orange','tab:green')):
            values=collections.defaultdict(list)
            for path in (OUT/'main').glob(f'*/{group}/trajectory.json'):
                trajectory=run.read(path)
                for row in trajectory['rows']:
                    identity=by_hash.get(canonical_hash(row['plan'])) if row['plan'] else None
                    for judge_id in range(2):
                        entry=judge_by_id.get(f'{identity:03d}-{judge_id}') if identity is not None else None
                        if entry:values[row['round']].append(entry['scores'][dimension])
            xs=sorted(values)
            ax.plot(xs,[mean(values[x]) for x in xs],color=color,marker='o',label=group)
        ax.set_title(dimension);ax.set_ylim(-.1,3.1);ax.set_xlabel('Iteration');ax.legend()
    fig.suptitle('Independent same-model silver judgments (correlated; descriptive)')
    fig.tight_layout();fig.savefig(DELIVERY/'blind-plan-quality.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    cost_points=[];pareto=[]
    for path in sorted((OUT/'main').glob('*/*/trajectory.json')):
        trajectory=run.read(path);group=trajectory['group'];elapsed=0;incumbent=None
        for row in trajectory['rows']:
            if row['round']>1 and group=='C':
                review_receipt=path.parent/f'round-{row["round"]}'/'reviewer/receipt.json'
                if review_receipt.exists():elapsed+=run.read(review_receipt)['elapsed_seconds']
            elapsed+=row['elapsed_seconds'];value=run.score(row['evaluation'])
            if value is not None:incumbent=value if incumbent is None else min(incumbent,value)
            cost_points.append(dict(group=group,config=trajectory['config']['id'],repeat=trajectory['repeat'],seconds=elapsed,incumbent=incumbent))
            for data in row['evaluation'].get('rows',[]):pareto.append(dict(group=group,config=trajectory['config']['id'],bytes_per_point=data['resident']['idea']/data['n'],latency_ns=data['performance']['idea']['p95_batch_ns'],valid=bool(row['evaluation']['valid']),memory_ratio=data['memory_ratio']))
        points=[p for p in cost_points if p['group']==group and p['config']==trajectory['config']['id'] and p['repeat']==trajectory['repeat']]
        axes[0].plot([p['seconds'] for p in points],[p['incumbent'] if p['incumbent'] is not None else float('nan') for p in points],color={'A':'tab:blue','B':'tab:orange','C':'tab:green'}[group],alpha=.4)
    axes[0].set_xlabel('Cumulative stage seconds incl. reviewer and queue');axes[0].set_ylabel('Feasible incumbent latency ratio')
    for group,color in zip('ABC',('tab:blue','tab:orange','tab:green')):
        ys=[p for p in cost_points if p['group']==group];denominator=len(summary['groups'][group])
        successes=sum(r['score'] is not None and r['score']<=1.25 for r in summary['groups'][group])
        axes[1].bar(group,successes/denominator if denominator else 0,color=color)
    axes[1].set_ylim(0,1);axes[1].set_ylabel('Development target attainment / all assigned trajectories')
    fig.tight_layout();fig.savefig(DELIVERY/'cost-and-attainment.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,config in zip(axes,run.CONFIGS):
        for group,color in zip('ABC',('tab:blue','tab:orange','tab:green')):
            points=[p for p in pareto if p['group']==group and p['config']==config['id'] and p['valid']]
            ax.scatter([p['bytes_per_point'] for p in points],[p['latency_ns'] for p in points],color=color,label=group,alpha=.5)
        points=[p for p in pareto if p['config']==config['id'] and p['valid'] and p['memory_ratio']<=.8]
        frontier=sorted([p for p in points if not any(q['bytes_per_point']<=p['bytes_per_point'] and q['latency_ns']<=p['latency_ns'] and (q['bytes_per_point']<p['bytes_per_point'] or q['latency_ns']<p['latency_ns']) for q in points)],key=lambda p:p['bytes_per_point'])
        ax.plot([p['bytes_per_point'] for p in frontier],[p['latency_ns'] for p in frontier],color='black',linestyle=':',label='descriptive frontier')
        ax.set_title(config['id']);ax.set_xlabel('Owned bytes / point');ax.set_ylabel('p95 batch-average ns/query');ax.legend()
    fig.tight_layout();fig.savefig(DELIVERY/'space-latency-pareto.png',dpi=160);plt.close(fig)
    budget_prefix=[]
    for budget in (600,1200,1800,2400,3600):
        for group in 'ABC':
            incumbents=[]
            for config in run.CONFIGS:
                for repeat in range(3):
                    candidates=[p for p in cost_points if p['group']==group and p['config']==config['id'] and p['repeat']==repeat and p['seconds']<=budget and p['incumbent'] is not None]
                    incumbents.append(candidates[-1]['incumbent'] if candidates else None)
            valid=[x for x in incumbents if x is not None]
            budget_prefix.append(dict(budget_seconds=budget,group=group,assigned=9,feasible=len(valid),target_attained=sum(x<=1.25 for x in valid),feasible_median=statistics.median(valid) if valid else None,incumbents=incumbents))
    write_json(DELIVERY/'plot-data.json',dict(cost_points=cost_points,pareto=pareto,budget_prefix=budget_prefix))
    print(json.dumps(dict(engineering_complete=complete,conclusion=conclusion,confirmation_blocks=len(effects),blind_judgments=len(judgments))),flush=True)


if __name__=='__main__':main()
