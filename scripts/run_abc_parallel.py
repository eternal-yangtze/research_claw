"""Six independent paired blocks concurrently; host timing is serialized.

Only run after pilot completion. Preserve the pilot execution snapshot before
freezing scheduling changes, then never alter the main protocol based on wins.
"""
import argparse
import concurrent.futures
import threading
import time
import shutil
import importlib.metadata
import platform
import random
from researchclaw.core.artifacts import write_json,file_hash,workspace_lock
import run_abc_research as run


def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');args=p.parse_args()
    out=run.OUT
    with workspace_lock(out/'parallel-controller-lock'):
        if args.freeze:
            gate=run.read(out/'pilot-gate.json')
            if not gate['passed']:raise ValueError('Pilot gate failed')
            if list((out/'main').glob('**/dispatch.json')):raise ValueError('Cannot refreeze after main dispatch')
            manifest=run.read(out/'manifest.json')
            archive=out/'pilot-manifest.json'
            if not archive.exists():write_json(archive,manifest)
            manifest['main_scheduler']=dict(concurrent_blocks=6,serial_host_evaluation=True,reason='Reduce remote model latency without concurrent benchmark timing; user authorized higher LLM utilization',frozen_at=time.time(),pilot_manifest_sha256=file_hash(archive))
            manifest['main_baselines']=['raw_prefix','fixed_quantized','float32_prefix','scan']
            manifest['main_reviewer']='Production ScientificReview v1 with evidence/source identity and host claim ceiling'
            manifest['pilot_to_main_changes']=['Coverage: float32 compressed prefix comparator added for every arm','Production scientific review schema replaces pilot three-lens smoke schema','Own previous source provided to every planner','Candidate runtime blocks module/function mutations and hidden global/nonlocal/class state','Six concurrent remote blocks with serial timing; finite counts unchanged']
            for path in ('scripts/run_packed_research.py','src/researchclaw/experiments/review_harness.py','src/researchclaw/coding/opencode.py','src/researchclaw/core/artifacts.py','src/researchclaw/experiments/abc_review.py','src/researchclaw/experiments/scientific_review.py'):
                manifest['source_hashes'][path]=file_hash(run.ROOT/path)
            manifest['source_hashes']={path:file_hash(run.ROOT/path) for path in manifest['source_hashes']}
            manifest['source_hashes']['scripts/run_abc_parallel.py']=file_hash(__file__)
            manifest['budget_semantics']='Per-arm cumulative stage elapsed time checked at dispatch boundaries; includes serialized evaluation queue wait, not pure compute. Last admitted stage can overshoot. Individual coding/evaluation/planner/reviewer timeouts are enforced.'
            manifest['python']=platform.python_version()
            manifest['dependencies']=sorted((d.metadata['Name'],d.version) for d in importlib.metadata.distributions())
            for path in manifest['source_hashes']:
                target=out/'execution-source'/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(run.ROOT/path,target)
            write_json(out/'manifest.json',manifest)
            print('MAIN EXECUTION FROZEN',flush=True);return
        manifest=run.read(out/'manifest.json')
        if 'main_scheduler' not in manifest:raise ValueError('Freeze main execution first')
        timing_lock=threading.Lock();evaluate=run.evaluate
        def serialized(*a,**kw):
            with timing_lock:return evaluate(*a,**kw)
        run.evaluate=serialized
        blocks=[(c['id'],i) for c in run.CONFIGS for i in range(3)]
        random.Random(881).shuffle(blocks)
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futures={pool.submit(run.campaign,'main',block):block for block in blocks}
            errors=[]
            for future in concurrent.futures.as_completed(futures):
                block=futures[future]
                try:future.result()
                except Exception as error:
                    errors.append(dict(block=block,error=repr(error)))
                    write_json(out/'parallel-errors.json',errors)
        if errors:raise RuntimeError('Some blocks failed; retained receipts fence all unknown effects')
        run.report()


if __name__=='__main__':main()
