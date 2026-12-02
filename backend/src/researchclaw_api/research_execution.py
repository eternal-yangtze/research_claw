"""Owned, durable CPU experiment jobs. Paid work never runs inside a DB transaction."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from fastapi import Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from researchclaw.core.artifacts import canonical_hash, file_hash, write_json
from researchclaw.experiments.cpu_contract import DatasetCPUContract, A14Contract, parse_contract
from .execution_datasets import resolve_dataset
from researchclaw.experiments.cpu_pipeline import CPUPipeline, Stopped
from .task_gates import available, basis, invalidate

SCHEMA = '''CREATE TABLE research_execution_jobs (
 id TEXT PRIMARY KEY, task TEXT NOT NULL REFERENCES research_tasks(id) ON DELETE CASCADE,
 owner TEXT NOT NULL, project TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
CREATE INDEX research_execution_scope ON research_execution_jobs(owner,project,task);'''


class StartExecution(BaseModel):
    model_config = ConfigDict(extra='forbid')
    project_id: str = 'default'
    request_id: str = Field(min_length=1, max_length=128)
    expected_version: int = Field(ge=1)
    basis_hash: str = Field(pattern='^[0-9a-f]{64}$')


class JobAction(BaseModel):
    model_config = ConfigDict(extra='forbid')
    project_id: str = 'default'
    action: str = Field(pattern='^(cancel|recover)$')


def register_execution_routes(api, store, user, pool):
    store.database.migrate('019-research-execution-jobs', SCHEMA)
    root = store.root / 'research-execution'

    def task_row(db, identity, owner, project, lock=False):
        row = db.execute('SELECT * FROM research_tasks WHERE id=? AND owner=? AND project=?'+(' FOR UPDATE' if lock else ''),
                         (identity, owner, project)).fetchone()
        if not row:
            raise HTTPException(404, 'Unknown research task')
        return json.loads(row['payload'])

    def job_row(db, identity, owner, project, lock=False):
        row = db.execute('SELECT * FROM research_execution_jobs WHERE id=? AND owner=? AND project=?'+(' FOR UPDATE' if lock else ''),
                         (identity, owner, project)).fetchone()
        if not row:
            raise HTTPException(404, 'Unknown execution job')
        return json.loads(row['payload'])

    def put(db, job):
        db.execute('UPDATE research_execution_jobs SET status=?,payload=? WHERE id=?',
                   (job['status'], json.dumps(job, ensure_ascii=False), job['id']))
        if job['status']!='running':
            db.execute('UPDATE research_execution_jobs SET lease_token=NULL,lease_until=0 WHERE id=?',(job['id'],))

    def control(identity, owner, project):
        with store.connect() as db:
            job = job_row(db, identity, owner, project)
            task = task_row(db, job['task_id'], owner, project)
        if job.get('cancel_requested') or task['state'] == 'cancelled':
            raise Stopped('作业或任务已终止；不继续执行或发布结果')
        if task['state'] == 'paused':
            raise Stopped('任务已暂停；已保留检查点，继续后可尝试恢复')
        if task.get('input_warning') or not available(task, 'G4') or basis(task) != job['basis_hash']:
            raise Stopped('目标或契约已改变；原作业保留，不覆盖新目标')

    def run(identity, owner, project, token=None):
        # Filesystem OS lock fences multiple recovery requests and survives no process crash.
        try:
            from researchclaw.core.artifacts import workspace_lock
            with workspace_lock(root / identity / 'worker'):
                with store.connect() as db:
                    job = job_row(db, identity, owner, project, True)
                    if token:
                        dispatcher.active(db, identity, token, renew=True)
                    if job['status'] in ('completed', 'cancelled', 'stale'):
                        return
                    job.update(status='running', heartbeat=time.time())
                    put(db, job)

                def progress(stage):
                    with store.connect() as db:
                        current = job_row(db, identity, owner, project, True)
                        if token:
                            dispatcher.active(db, identity, token, renew=True)
                        current.update(stage=stage, heartbeat=time.time())
                        put(db, current)
                        dispatcher.event(db,current,'execution.progress',{'stage':stage})

                last_heartbeat = [0.0]
                def check():
                    if token:
                        with store.connect() as db:
                            dispatcher.active(db,identity,token,renew=True)
                    control(identity, owner, project)
                    if time.monotonic()-last_heartbeat[0] > 5:
                        with store.connect() as db:
                            current=job_row(db, identity, owner, project, True)
                            current['heartbeat']=time.time()
                            put(db,current)
                        last_heartbeat[0]=time.monotonic()

                try:
                    if job.get('dataset_snapshot'):
                        target=root/identity/'dataset-packet.json'
                        packet=job['dataset_snapshot']['packet']
                        if target.exists():
                            if canonical_hash(json.loads(target.read_text(encoding='utf8')))!=canonical_hash(packet):
                                raise Stopped('本地数据快照已改变；拒绝覆盖或复用原实验结果')
                        else:
                            write_json(target,packet)
                    result = CPUPipeline(root/identity, job['experiment_spec'], notify=progress, check=check).run()
                    from researchclaw.experiments.iteration_policy import assess_iteration
                    with store.connect() as db:
                        # Consistent order: task before job, same as admission/cancellation.
                        task = task_row(db, job['task_id'], owner, project, True)
                        result['iteration_decision']=assess_iteration(result,requested_scope=task['requested_scope'])
                        current = job_row(db, identity, owner, project, True)
                        if token:
                            dispatcher.active(db,identity,token)
                        current.update(result=result, stage='completed', heartbeat=time.time())
                        eligible=(not current.get('cancel_requested') and task['state']=='ready'
                                  and not task.get('input_warning') and available(task,'G4') and basis(task)==job['basis_hash'])
                        current['status']='completed' if eligible else 'stale'
                        if eligible:
                            invalidate(task,'G4')
                            # Never claim broader user scope completed by this synthetic mechanism.
                            task.update(delivery_status='partial', validity_status=result['validity_status'],
                                        hypothesis_outcome=result['hypothesis_outcome'],
                                        latest_execution=dict(job_id=identity, scope=result['scope'],
                                            delivery_status=result['delivery_status'], basis_hash=job['basis_hash']))
                            task['version']+=1
                            payload=json.dumps(task,ensure_ascii=False)
                            db.execute('UPDATE research_tasks SET version=?,payload=? WHERE id=?',(task['version'],payload,task['id']))
                            db.execute('INSERT INTO research_task_events(task,version,kind,snapshot) VALUES(?,?,?,?)',
                                       (task['id'],task['version'],'experiment_evaluated',payload))
                        put(db,current)
                        dispatcher.event(db,current,'execution.'+current['status'],{'stage':current['stage']})
                        if eligible:
                            dispatcher.event(db,current,'iteration.'+result['iteration_decision']['signal'],result['iteration_decision'])
                except Exception as exc:
                    with store.connect() as db:
                        current=job_row(db,identity,owner,project,True)
                        if token:
                            row=db.execute('SELECT lease_token FROM research_execution_jobs WHERE id=?',(identity,)).fetchone()
                            if row['lease_token']!=token:
                                return
                        # Provider/raw stderr and credentials never go into API error strings.
                        message=str(exc) if isinstance(exc,Stopped) else '执行环境或持久化失败，请检查本地作业日志并恢复核对'
                        current.update(status='cancelled' if current.get('cancel_requested') else 'blocked', error=message,
                                       error_type=type(exc).__name__, heartbeat=time.time())
                        put(db,current)
                        dispatcher.event(db,current,'execution.'+current['status'],{'error':message})
        except (OSError, RuntimeError):
            # Another live worker holds the OS lock. Never dispatch duplicate coding calls.
            return

    from .execution_queue import ExecutionQueue
    dispatcher=ExecutionQueue(store,run)
    api.state.execution_queue=dispatcher

    @api.post('/api/v1/research-tasks/{identity}/executions', status_code=202)
    def start(identity: str, body: StartExecution, owner=Depends(user)):
        with store.connect() as db:
            task=task_row(db,identity,owner,body.project_id,True)
            fingerprint=json.dumps([identity+':execute',body.model_dump()],sort_keys=True,ensure_ascii=False)
            db.execute('SELECT pg_advisory_xact_lock(hashtext(?))',(owner+':'+body.project_id+':'+body.request_id,))
            old=db.execute('SELECT * FROM research_task_requests WHERE owner=? AND project=? AND request_id=?',
                           (owner,body.project_id,body.request_id)).fetchone()
            if old:
                if old['fingerprint']!=fingerprint:
                    raise HTTPException(409,'请求标识已用于其他内容')
                return json.loads(old['response'])
            if (task['version']!=body.expected_version or task['state']!='ready' or task.get('input_warning')
                    or not available(task,'G4') or basis(task)!=body.basis_hash):
                raise HTTPException(409,'请先确认当前 G1–G3，保持任务就绪并核对执行版本')
            if task['requested_scope'] not in ('full_experiment','bounded_iteration'):
                raise HTTPException(409,'此任务仅授权证据/计划；请新建明确授权执行的任务，不自动扩大范围')
            raw=task['gates']['G3'].get('experiment_spec')
            if raw is None:
                raise HTTPException(409,'G3 缺少结构化 CPU 实验契约，请修订并确认')
            contract=parse_contract(raw)
            snapshot=None
            if isinstance(contract,(DatasetCPUContract,A14Contract)):
                snapshot=resolve_dataset(db,contract.dataset_id,owner,body.project_id,contract.dataset_hash)
            spec=contract.model_dump()
            active=db.execute("SELECT id FROM research_execution_jobs WHERE task=? AND status IN ('queued','running')",(identity,)).fetchone()
            if active:
                raise HTTPException(409,'已有排队或运行作业，请查看原作业；不要重复付费执行')
            for previous in db.execute('SELECT payload FROM research_execution_jobs WHERE task=?',(identity,)):
                if json.loads(previous['payload'])['basis_hash']==body.basis_hash:
                    raise HTTPException(409,'此契约已有作业，请查看或恢复原作业；新实验请先修订契约')
            job=dict(id=uuid.uuid4().hex,task_id=identity,owner=owner,project_id=body.project_id,
                     status='queued',stage='queued',created_at=time.time(),heartbeat=time.time(),
                     basis_hash=body.basis_hash,source_task_version=task['version'],
                     experiment_spec=spec,contract_hash=canonical_hash(spec),cancel_requested=False)
            if snapshot:
                job['dataset_snapshot']=snapshot
            payload=json.dumps(job,ensure_ascii=False)
            db.execute('INSERT INTO research_execution_jobs VALUES(?,?,?,?,?,?)',
                       (job['id'],identity,owner,body.project_id,job['status'],payload))
            db.execute('INSERT INTO research_task_requests VALUES(?,?,?,?,?)',
                       (owner,body.project_id,body.request_id,fingerprint,payload))
            dispatcher.event(db,job,'execution.queued')
        return job

    @api.get('/api/v1/research-tasks/{identity}/executions')
    def listing(identity: str, project_id: str='default',owner=Depends(user)):
        with store.connect() as db:
            task=task_row(db,identity,owner,project_id)
            jobs=[json.loads(row['payload']) for row in db.execute('SELECT payload FROM research_execution_jobs WHERE task=? AND owner=? AND project=? ORDER BY id',
                                                                 (identity,owner,project_id))]
        for job in jobs:
            job['current_basis']=available(task,'G4') and not task.get('input_warning') and basis(task)==job['basis_hash']
            job['worker_unresponsive']=job['status']=='running' and time.time()-job['heartbeat']>60
        return jobs

    @api.post('/api/v1/research-executions/{identity}')
    def action(identity: str, body: JobAction, owner=Depends(user)):
        with store.connect() as db:
            job=job_row(db,identity,owner,body.project_id,True)
            if body.action=='cancel':
                if job['status'] not in ('completed','stale','cancelled'):
                    job.update(cancel_requested=True,status='cancelled')
                    put(db,job)
                    dispatcher.event(db,job,'execution.cancelled')
            elif job['status'] in ('completed','stale','cancelled'):
                raise HTTPException(409,'终态作业不能重新执行；历史产物仍保留')
            elif job['status'] in ('running','queued'):
                return job
        if body.action=='recover':
            try:
                control(identity,owner,body.project_id)
            except Stopped as exc:
                raise HTTPException(409,str(exc))
            with store.connect() as db:
                job=job_row(db,identity,owner,body.project_id,True)
                if job['status']=='blocked':
                    job.update(status='queued',error=None)
                    put(db,job)
                    db.execute('UPDATE research_execution_jobs SET lease_token=NULL,lease_until=0 WHERE id=?',(identity,))
                    dispatcher.event(db,job,'execution.recovery_queued')
        return job

    @api.get('/api/v1/research-execution-events')
    def events(project_id: str='default',after: int=0,owner=Depends(user)):
        with store.connect() as db:
            rows=db.execute('SELECT * FROM research_execution_events WHERE owner=? AND project=? AND seq>? ORDER BY seq LIMIT 256',
                            (owner,project_id,max(0,after))).fetchall()
        return {'events':[dict(seq=row['seq'],job_id=row['job'],event=row['event'],payload=json.loads(row['payload']),created=row['created']) for row in rows],
                'durable':True}

    @api.get('/api/v1/research-executions/{identity}/artifact')
    def artifact(identity: str, path: str, project_id: str='default',owner=Depends(user)):
        with store.connect() as db:
            job=job_row(db,identity,owner,project_id)
        rows=job.get('result',{}).get('manifest',[])
        row=next((row for row in rows if row['path']==path),None)
        if row is None:
            raise HTTPException(404,'Unknown published artifact')
        target=root/identity/path
        if not target.resolve().is_relative_to((root/identity).resolve()) or target.is_symlink() or not target.is_file() or file_hash(target)!=row['sha256']:
            raise HTTPException(409,'产物已改变或丢失，拒绝提供不一致内容')
        return FileResponse(target,filename=Path(path).name,media_type='text/plain')

    api.state.execute_research_job=run
