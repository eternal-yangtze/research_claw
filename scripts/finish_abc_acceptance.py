"""Bounded post-controller: wait for main, confirm, blind-judge, recompute.

No model/experiment retries. Durable stage errors are surfaced for inspection.
"""
import concurrent.futures
import time
from researchclaw.core.artifacts import file_hash,write_json,workspace_lock
import run_abc_research as run
import confirm_abc_research as confirmation
import judge_abc_parallel as judging
import report_abc_research as reporting


def main():
    with workspace_lock(run.OUT/'finish-controller-lock'):
        manifest=dict(max_main_wait_seconds=7200,poll_seconds=15,source_hashes={name:file_hash(run.ROOT/'scripts'/name) for name in ('finish_abc_acceptance.py','confirm_abc_research.py','judge_abc_parallel.py','report_abc_research.py')},confirmation_before_feedback=True,no_automatic_paid_retries=True)
        path=run.OUT/'finish-manifest.json'
        if path.exists() and run.read(path)!=manifest:raise ValueError('Postprocessing protocol changed')
        write_json(path,manifest)
        for _ in range(480):
            if (run.OUT/'parallel-errors.json').exists():raise RuntimeError('Main has unresolved errors; inspect, never auto-replay')
            summary=run.read(run.OUT/'summary.json') if (run.OUT/'summary.json').exists() else {}
            if summary.get('main_trajectories')==27 and not summary.get('unknown_operations'):break
            time.sleep(15)
        else:raise TimeoutError('Finite main wait exhausted; experiment budgets not extended')
        write_json(run.OUT/'finish-stage.json',dict(stage='confirmation_and_blind_judging',started=time.time()))
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            confirm_future=pool.submit(confirmation.main)
            for _ in range(120):
                if (run.OUT/'confirmation-freeze.json').exists():break
                if confirm_future.done():confirm_future.result()
                time.sleep(.5)
            else:raise TimeoutError('Candidate freeze unavailable')
            judge_future=pool.submit(judging.main)
            confirm_future.result();judge_future.result()
        reporting.main()
        write_json(run.OUT/'finish-stage.json',dict(stage='complete',completed=time.time(),scientific_claim='See actual paired effects, confirmation and limitations; completion is not proof of C superiority'))


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(run.OUT/'finish-errors.json',dict(error=repr(error),at=time.time(),automatic_retry=False));raise
