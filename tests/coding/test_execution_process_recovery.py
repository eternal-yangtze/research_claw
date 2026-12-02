"""Actual subprocess crashes, never provider calls or production processes."""
import os
from pathlib import Path
import subprocess
import sys
import time
import pytest
from researchclaw.core.artifacts import workspace_lock
from researchclaw.experiments.cpu_contract import CPUContract
from researchclaw.experiments.cpu_pipeline import CPUPipeline,Stopped


def test_process_death_releases_os_lock_but_not_unknown_paid_dispatch(tmp_path):
    script='''import sys,time,psutil
from pathlib import Path
from researchclaw.core.artifacts import workspace_lock,canonical_hash,write_json
from researchclaw.experiments.cpu_contract import CPUContract
root=Path(sys.argv[1])
with workspace_lock(root):
 write_json(root/'checkpoint.json',dict(spec_hash=canonical_hash(CPUContract().model_dump()),stage='coding_dispatched',calls=[dict(usage='unknown')],coding_process=dict(pid=psutil.Process().pid,created=psutil.Process().create_time())))
 print('locked',flush=True)
 time.sleep(60)
'''
    env=dict(os.environ);env['PYTHONPATH']=str(Path(__file__).resolve().parents[2]/'src')
    child=subprocess.Popen([sys.executable,'-B','-u','-c',script,str(tmp_path)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env,cwd=tmp_path)
    try:
        observed=child.stdout.readline().strip()
        if observed!='locked':
            child.wait(timeout=5)
            pytest.fail(f'Child exit {child.returncode}: '+child.stderr.read())
        with pytest.raises((OSError,RuntimeError)):
            with workspace_lock(tmp_path):pass
        with pytest.raises(Stopped,match='原编码进程仍在运行'):
            CPUPipeline(tmp_path,CPUContract().model_dump())._run()
        # Windows venv python.exe is a launcher; terminate() alone leaves its
        # real interpreter alive. Kill the owned tree to simulate worker death.
        CPUPipeline.kill(child)
        # Crash releases the actual OS lock. Paid checkpoint is still fenced.
        with workspace_lock(tmp_path):pass
        with pytest.raises(Stopped,match='不自动重复'):
            CPUPipeline(tmp_path,CPUContract().model_dump()).run()
    finally:
        if child.poll() is None:CPUPipeline.kill(child)


def test_cancellation_kills_real_child_process_tree(tmp_path):
    script='''import subprocess,sys,time
child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])
print(child.pid,flush=True)
time.sleep(60)
'''
    import psutil
    child=subprocess.Popen([sys.executable,'-u','-c',script],stdout=subprocess.PIPE,text=True,start_new_session=os.name!='nt')
    descendant=None
    try:
        descendant=psutil.Process(int(child.stdout.readline().strip()))
        CPUPipeline.kill(child)
        for _ in range(40):
            if not descendant.is_running() or descendant.status()==psutil.STATUS_ZOMBIE:break
            time.sleep(.05)
        assert not descendant.is_running() or descendant.status()==psutil.STATUS_ZOMBIE
    finally:
        if child.poll() is None:child.kill();child.wait(timeout=10)
        if descendant and descendant.is_running():
            try:descendant.kill()
            except psutil.NoSuchProcess:pass
