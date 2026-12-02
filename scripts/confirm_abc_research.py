"""One final batch: freeze all arms, randomize independent timing processes."""
import random
from pathlib import Path
from researchclaw.core.artifacts import file_hash,write_json,workspace_lock
import run_abc_research as run


def main():
    with workspace_lock(run.OUT/'confirmation-lock'):
        summary=run.read(run.OUT/'summary.json')
        if summary['main_trajectories']!=27 or summary['unknown_operations']:raise ValueError('Main campaign is incomplete/unsettled')
        manifest=run.read(run.OUT/'manifest.json')
        if file_hash(run.OUT/'data.json')!=manifest['data_hash']:raise ValueError('Frozen data changed')
        paths=sorted((run.OUT/'main').glob('*/*/trajectory.json'))
        frozen=[dict(trajectory=str(p.relative_to(run.OUT)),source=t['incumbent']['source'] if t['incumbent'] else None,source_hash=t['incumbent']['source_hash'] if t['incumbent'] else None,config=t['config']) for p in paths for t in [run.read(p)]]
        path=run.OUT/'confirmation-freeze.json'
        if path.exists() and run.read(path)!=frozen:raise ValueError('Candidate selection changed after confirmation')
        write_json(path,frozen)
        jobs=[(i,process_id) for i,item in enumerate(frozen) if item['source'] for process_id in range(10)]
        random.Random(816).shuffle(jobs)
        schedule=dict(script_sha256=file_hash(__file__),seed=816,independent_processes_per_candidate=10,order=[list(job) for job in jobs],shared_query_seed_by_process_id=True,all_candidates_frozen_first=True,confirmation_feedback_to_agents=False)
        schedule_path=run.OUT/'confirmation-schedule.json'
        if schedule_path.exists() and run.read(schedule_path)!=schedule:raise ValueError('Confirmation schedule changed')
        write_json(schedule_path,schedule)
        for index,process_id in jobs:
            item=frozen[index];source=Path(item['source'])
            if file_hash(source)!=item['source_hash']:raise ValueError('Frozen candidate source changed')
            folder=run.OUT/Path(item['trajectory']).parent/'confirmation'/f'process-{process_id}'
            report=run.evaluate(source,folder,item['config'],'confirmation',process_id)
            print(f'CONFIRM {index:02d}-{process_id} valid={report["valid"]}',flush=True)
        write_json(run.OUT/'confirmation-complete.json',dict(candidates=len(frozen),processes=len(jobs),batch_complete=True,never_fed_back=True))


if __name__=='__main__':main()
