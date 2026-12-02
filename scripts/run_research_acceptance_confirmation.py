"""Fresh full confirmation after the original holdout's defects are retained.

Same acceptance gates, new paper topics and independent synthetic sample seeds.
No model retraining and no reuse of failed task outputs as successful results.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path
import run_research_acceptance_heldout as frozen
from researchclaw.core.artifacts import write_json, file_hash, workspace_lock


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=int,choices=(2,3),default=2);args=parser.parse_args()
    campaign=frozen.OUT
    if not (campaign/'heldout-experiment-scores.json').exists():
        raise RuntimeError('Finish and preserve original holdout before confirmation')
    target=campaign/('confirmation' if args.round==2 else 'confirmation-r3')
    target.mkdir(parents=True,exist_ok=True)
    frozen.PAPERS=('FPC','Elf','Patas','FLiTS') if args.round==2 else ('Camel','Kangaroo','Dolphin','PolyFit')
    if args.round==3:
        inventory=json.loads((campaign/'public-paper-inventory.json').read_text(encoding='utf8'))
        if not all(any(paper.casefold() in row['title'].casefold() for row in inventory['papers']) for paper in frozen.PAPERS):
            raise RuntimeError('Original-title input precondition not satisfied')
    tasks=frozen.dialogue_tasks()
    for task in tasks:
        task['id']=task['id'].replace('held-','confirm-' if args.round==2 else 'confirm3-')
    original=json.loads((campaign/'heldout-protocol.json').read_text(encoding='utf8'))
    experiments=original['experiment_tasks']
    for task in experiments:
        task['id']=task['id'].replace('held-','confirm-' if args.round==2 else 'confirm3-')
        task['seed']+=10000*(args.round-1)
    protocol=dict(original,dialogue_tasks=tasks,experiment_tasks=experiments,
        confirmation_of=file_hash(campaign/'heldout-protocol.json'),
        repairs=['Normalize tool output before durable graph state storage',
                 'Serialize experiment admissions to avoid nonblocking budget lock contention'],
        no_model_retraining=True,round=args.round,
        source_precondition='Round 3 uses original titles confirmed by public metadata inventory; no answers inspected. Missing-paper behavior remains in earlier rounds, never reclassified as complete.',
        runtime_sha256=file_hash(frozen.ROOT/'src/researchclaw/harness/runtime.py'))
    path=target/'heldout-protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8'))!=protocol:
        raise RuntimeError('Confirmation protocol changed')
    write_json(path,protocol)
    write_json(target/'production/heldout-protocol.json',dict(tasks=tasks,split='confirmation',max_calls=160,concurrency=2))
    with workspace_lock(target/'heldout-campaign'):
        write_json(target/'heldout-opened.json',dict(protocol_sha256=file_hash(path)))
        frozen.OUT=target
        frozen.production.OUT=target/'production'
        frozen.production.DEV='heldout'
        frozen.production.SPLIT='confirmation'
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            scores=list(pool.map(frozen.production.run,tasks))
        write_json(target/'production/heldout-scores.json',scores)
        # Reviews share a durable paid-budget lock with other campaign jobs.
        # Serial admission is deliberate; no automatic replay of unknown calls.
        execution=[frozen.experiment_task(task) for task in experiments]
        write_json(target/'heldout-experiment-scores.json',execution)


if __name__=='__main__':main()
