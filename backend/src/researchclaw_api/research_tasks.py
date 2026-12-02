"""Versioned, user-owned research decisions. No automatic experiment dispatch."""
from __future__ import annotations

import json
import hashlib
import uuid
from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from .task_gates import FIELDS, GATES, available, gates, invalidate, basis
from researchclaw.experiments.cpu_contract import CPUContract, CPUExperiment, DatasetCPUContract, A14Contract, parse_contract


SCHEMA = '''
CREATE TABLE research_tasks (
 id TEXT PRIMARY KEY, owner TEXT NOT NULL, project TEXT NOT NULL,
 session TEXT REFERENCES sessions(id) ON DELETE SET NULL,
 version INTEGER NOT NULL, payload TEXT NOT NULL);
CREATE INDEX research_task_scope ON research_tasks(owner,project,session);
CREATE TABLE research_task_events (
 task TEXT NOT NULL REFERENCES research_tasks(id) ON DELETE CASCADE,
 version INTEGER NOT NULL, kind TEXT NOT NULL, snapshot TEXT NOT NULL,
 created_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY(task,version));
CREATE TABLE research_task_requests (
 owner TEXT NOT NULL, project TEXT NOT NULL, request_id TEXT NOT NULL,
 fingerprint TEXT NOT NULL, response TEXT NOT NULL,
 PRIMARY KEY(owner,project,request_id));
'''


class StrictBody(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Card(StrictBody):
    understanding: str = Field(min_length=1, max_length=12000)
    evidence: list[str] = Field(default_factory=list, max_length=50)
    alternatives: list[str] = Field(default_factory=list, max_length=50)
    uncertainty: list[str] = Field(default_factory=list, max_length=50)
    budget: str = Field(min_length=1, max_length=2000)


class CreateTask(StrictBody):
    project_id: str = 'default'
    session_id: str
    request_id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=200)
    requested_scope: Literal['evidence_review', 'experiment_plan', 'full_experiment', 'bounded_iteration']
    card: Card
    parent_execution_id: str | None = Field(default=None, max_length=128)


class ChangeTask(StrictBody):
    project_id: str = 'default'
    request_id: str = Field(min_length=1, max_length=128)
    expected_version: int = Field(ge=1)
    action: Literal['confirm', 'revise', 'pause', 'resume', 'cancel']
    card: Card | None = None


class InputPreview(StrictBody):
    project_id: str = 'default'
    request_id: str = Field(min_length=1, max_length=128)
    expected_version: int = Field(ge=1)
    document_ids: list[str] = Field(default_factory=list, max_length=50)
    profile_ids: list[str] = Field(default_factory=list, max_length=50)
    correction: str = Field(default='', max_length=12000)


class InputApply(StrictBody):
    project_id: str = 'default'
    request_id: str = Field(min_length=1, max_length=128)
    expected_version: int = Field(ge=1)
    proposal_id: str


class GateChange(StrictBody):
    project_id: str = 'default'
    request_id: str = Field(min_length=1, max_length=128)
    expected_version: int = Field(ge=1)
    action: Literal['revise', 'confirm']
    card: Card | None = None
    details: dict[str, str] = Field(default_factory=dict)
    experiment_spec: CPUExperiment | None = None


class ArtifactReceipt(StrictBody):
    project_id: str = 'default'
    request_id: str = Field(min_length=1, max_length=128)
    expected_version: int = Field(ge=1)
    basis_hash: str = Field(pattern='^[0-9a-f]{64}$')
    kind: Literal['engineering_smoke', 'manual_analysis']
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=200000)


CONTINUATION = '仅保存 G1 目标与边界确认；不会自动启动检索、下载、代码执行或实验。后续执行器接入前，请在会话中继续讨论。'


def register_research_task_routes(api, store, user, project):
    store.database.migrate('017-research-tasks', SCHEMA)
    store.database.migrate('018-task-input-proposals', '''CREATE TABLE research_task_input_proposals (
 id TEXT PRIMARY KEY, task TEXT NOT NULL REFERENCES research_tasks(id) ON DELETE CASCADE,
 version INTEGER NOT NULL, payload TEXT NOT NULL);''')

    def owned(db, identity, owner, project_id, lock=False):
        row = db.execute('SELECT * FROM research_tasks WHERE id=? AND owner=? AND project=?' +
                         (' FOR UPDATE' if lock else ''), (identity, owner, project_id)).fetchone()
        if not row:
            raise HTTPException(404, 'Unknown research task')
        result = json.loads(row['payload'])
        result['session_id'] = row['session']
        return result

    def replay(db, owner, body, identity):
        # Serializes duplicate submissions, including concurrent create requests.
        fingerprint = json.dumps([identity, body.model_dump()], sort_keys=True, ensure_ascii=False)
        db.execute('SELECT pg_advisory_xact_lock(hashtext(?))', (owner + ':' + body.project_id + ':' + body.request_id,))
        row = db.execute('SELECT * FROM research_task_requests WHERE owner=? AND project=? AND request_id=?',
                         (owner, body.project_id, body.request_id)).fetchone()
        if row and row['fingerprint'] != fingerprint:
            raise HTTPException(409, '此请求标识已用于不同内容，请刷新后重试')
        return fingerprint, json.loads(row['response']) if row else None

    def save(db, owner, body, task, kind, fingerprint, create=False):
        payload = json.dumps(task, ensure_ascii=False)
        if create:
            db.execute('INSERT INTO research_tasks VALUES(?,?,?,?,?,?)',
                       (task['id'], owner, body.project_id, task['session_id'], task['version'], payload))
        else:
            db.execute('UPDATE research_tasks SET version=?,payload=? WHERE id=?', (task['version'], payload, task['id']))
        db.execute('INSERT INTO research_task_events(task,version,kind,snapshot) VALUES(?,?,?,?)',
                   (task['id'], task['version'], kind, payload))
        db.execute('INSERT INTO research_task_requests VALUES(?,?,?,?,?)',
                   (owner, body.project_id, body.request_id, fingerprint, payload))
        return task

    @api.post('/api/v1/research-tasks', status_code=201)
    def create(body: CreateTask, owner=Depends(user)):
        project(owner, body.project_id)
        if not body.title.strip() or not body.card.understanding.strip() or not body.card.budget.strip():
            raise HTTPException(422, '目标、标题与预算不能只含空白')
        with store.connect() as db:
            try:
                store._owned(db, body.session_id, owner, body.project_id, True)
            except KeyError:
                raise HTTPException(404, 'Unknown session')
            fingerprint, old = replay(db, owner, body, 'create')
            if old:
                return old
            if body.parent_execution_id:
                row=db.execute("SELECT payload FROM research_execution_jobs WHERE id=? AND owner=? AND project=? AND status='completed'",
                               (body.parent_execution_id,owner,body.project_id)).fetchone()
                if not row:
                    raise HTTPException(404,'Unknown completed parent execution')
            task = dict(id=uuid.uuid4().hex, session_id=body.session_id, title=body.title,
                        requested_scope=body.requested_scope, version=1, gate='G1', state='awaiting_confirmation',
                        card=body.card.model_dump(), card_version=1, confirmed_card_version=None,
                        delivery_status='partial', validity_status='insufficient', hypothesis_outcome='not_tested',
                        continuation=CONTINUATION)
            if body.parent_execution_id:
                task['parent_execution_id']=body.parent_execution_id
                suggested=json.loads(row['payload']).get('result',{}).get('next_iteration',{}).get('proposed_contract')
                if suggested:
                    task['suggested_experiment_spec']=parse_contract(suggested).model_dump()
            return save(db, owner, body, task, 'created', fingerprint, True)

    @api.get('/api/v1/research-tasks')
    def listing(project_id: str = 'default', session_id: str | None = None, owner=Depends(user)):
        with store.connect() as db:
            rows = db.execute('SELECT id FROM research_tasks WHERE owner=? AND project=?' +
                              (' AND session=?' if session_id else '') + ' ORDER BY id',
                              (owner, project_id, session_id) if session_id else (owner, project_id))
            return [owned(db, row['id'], owner, project_id) for row in list(rows)]

    @api.get('/api/v1/research-tasks/{identity}')
    def detail(identity: str, project_id: str = 'default', owner=Depends(user)):
        with store.connect() as db:
            task = owned(db, identity, owner, project_id)
            task['timeline'] = [dict(version=r['version'], kind=r['kind'], at=r['created_at'].isoformat(),
                                     snapshot=json.loads(r['snapshot'])) for r in db.execute(
                'SELECT * FROM research_task_events WHERE task=? ORDER BY version', (identity,))]
            task['context_snapshots'] = []
            task['execution_basis_hash'] = basis(task) if available(task, 'G4') and not task.get('input_warning') else None
            if task['session_id']:
                for row in db.execute('SELECT payload,created_at FROM context_snapshots WHERE session=? ORDER BY created_at DESC LIMIT 20',(task['session_id'],)):
                    stats=json.loads(row['payload'])
                    if stats.get('task_snapshot',{}).get('id')==identity:
                        task['context_snapshots'].append(dict(at=row['created_at'].isoformat(),task=stats['task_snapshot'],
                            adopted_profiles=stats.get('adopted_profiles',[]),memory_ids=stats.get('memory_ids',[])))
            return task

    @api.post('/api/v1/research-tasks/{identity}/inputs/preview')
    def preview_inputs(identity: str, body: InputPreview, owner=Depends(user)):
        from .task_inputs import resolve_inputs
        with store.connect() as db:
            task = owned(db, identity, owner, body.project_id, True)
            fingerprint, old = replay(db, owner, body, identity + ':inputs-preview')
            if old:
                return old
            if task['version'] != body.expected_version or task['state'] == 'cancelled':
                raise HTTPException(409, '任务已变化或终止，请刷新')
            inputs = resolve_inputs(db, owner, body.project_id, body.document_ids, body.profile_ids, body.correction)
            before = task.get('inputs', dict(documents=[], profiles=[], correction=''))
            proposal = dict(id=uuid.uuid4().hex, task_id=identity, expected_version=task['version'], before=before,
                            after=inputs, changed=before != inputs or bool(task.get('input_warning')),
                            impact=['仅更新当前任务的输入快照', '撤销当前目标确认；暂停状态保持', '历史版本和其他任务不改动',
                                    '纠正内容仅用于当前任务讨论；原始文件仍保留，不会改写论文证据或全项目背景库'])
            payload = json.dumps(proposal, ensure_ascii=False)
            db.execute('INSERT INTO research_task_input_proposals VALUES(?,?,?,?)', (proposal['id'], identity, task['version'], payload))
            db.execute('INSERT INTO research_task_requests VALUES(?,?,?,?,?)', (owner, body.project_id, body.request_id, fingerprint, payload))
            return proposal

    @api.post('/api/v1/research-tasks/{identity}/inputs/apply')
    def apply_inputs(identity: str, body: InputApply, owner=Depends(user)):
        from .task_inputs import resolve_inputs
        with store.connect() as db:
            task = owned(db, identity, owner, body.project_id, True)
            fingerprint, old = replay(db, owner, body, identity + ':inputs-apply')
            if old:
                return old
            row = db.execute('SELECT * FROM research_task_input_proposals WHERE id=? AND task=?', (body.proposal_id, identity)).fetchone()
            if not row:
                raise HTTPException(404, 'Unknown input proposal')
            proposal = json.loads(row['payload'])
            if task['version'] != body.expected_version or row['version'] != task['version'] or task['state'] == 'cancelled':
                raise HTTPException(409, '预览已过期，请重新查看差异')
            inputs = proposal['after']
            current = resolve_inputs(db, owner, body.project_id, [d['id'] for d in inputs['documents']], [p['id'] for p in inputs['profiles']], inputs['correction'])
            if current != inputs:
                raise HTTPException(409, '输入已变化，请重新预览')
            if not proposal['changed']:
                # No-op still remembers request, without invalidating an approved goal.
                db.execute('INSERT INTO research_task_requests VALUES(?,?,?,?,?)', (owner, body.project_id, body.request_id, fingerprint, json.dumps(task, ensure_ascii=False)))
                return task
            task.update(inputs=inputs, input_warning=None, version=task['version'] + 1,
                        card_version=task['card_version'] + 1, confirmed_card_version=None)
            invalidate(task, 'G1')
            if task['state'] != 'paused':
                task['state'] = 'awaiting_confirmation'
            return save(db, owner, body, task, 'inputs_changed', fingerprint)

    @api.post('/api/v1/research-tasks/{identity}')
    def change(identity: str, body: ChangeTask, owner=Depends(user)):
        with store.connect() as db:
            task = owned(db, identity, owner, body.project_id, True)
            fingerprint, old = replay(db, owner, body, identity)
            if old:
                return old
            if task['version'] != body.expected_version:
                raise HTTPException(409, detail={'message': '任务已变更，请查看最新卡片后重新决定', 'current': task})
            if task['state'] == 'cancelled':
                raise HTTPException(409, '已终止的任务不能继续，请新建任务')
            action = body.action
            if action == 'revise':
                if not body.card or not body.card.understanding.strip() or not body.card.budget.strip():
                    raise HTTPException(422, '修改必须包含完整目标卡和预算')
                task.update(card=body.card.model_dump(), card_version=task['card_version'] + 1,
                            confirmed_card_version=None)
                invalidate(task, 'G1')
                if task['state'] != 'paused':
                    task['state'] = 'awaiting_confirmation'
            elif body.card is not None:
                raise HTTPException(422, '只有修改操作可以提交卡片')
            elif action == 'confirm':
                if task.get('input_warning'):
                    raise HTTPException(409, task['input_warning'])
                if task['state'] != 'awaiting_confirmation':
                    raise HTTPException(409, '当前没有可确认的卡片；暂停时请先继续')
                task.update(state='ready', confirmed_card_version=task['card_version'])
            elif action == 'pause':
                if task['state'] == 'paused':
                    raise HTTPException(409, '任务已经暂停')
                task['state'] = 'paused'
            elif action == 'resume':
                if task['state'] != 'paused':
                    raise HTTPException(409, '任务未暂停')
                task['state'] = 'ready' if task['confirmed_card_version'] == task['card_version'] else 'awaiting_confirmation'
            elif action == 'cancel':
                task.update(state='cancelled', delivery_status='cancelled')
            task['version'] += 1
            return save(db, owner, body, task, action, fingerprint)

    @api.post('/api/v1/research-tasks/{identity}/gates/{gate}')
    def change_gate(identity: str, gate: str, body: GateChange, owner=Depends(user)):
        if gate not in FIELDS:
            raise HTTPException(422, 'G1 请使用目标卡操作；此入口仅支持 G2–G4')
        with store.connect() as db:
            task = owned(db, identity, owner, body.project_id, True)
            fingerprint, old = replay(db, owner, body, identity + ':' + gate)
            if old:
                return old
            if task['version'] != body.expected_version or task['state'] == 'cancelled':
                raise HTTPException(409, '任务版本已变化或已终止，请重新查看')
            cards = gates(task)
            if body.action == 'revise':
                if not body.card or not body.card.understanding.strip() or not body.card.budget.strip():
                    raise HTTPException(422, '请填写完整决策卡')
                if set(body.details) != set(FIELDS[gate]) or any(not v.strip() or len(v) > 12000 for v in body.details.values()):
                    raise HTTPException(422, dict(message='请填写此门全部专属字段', fields=FIELDS[gate]))
                previous = cards.get(gate, {})
                invalidate(task, gate)
                if body.experiment_spec is not None and gate != 'G3':
                    raise HTTPException(422, '结构化实验契约只能写入 G3')
                cards[gate] = dict(card=body.card.model_dump(), details=body.details,
                                   version=previous.get('version', 0) + 1, confirmed_version=None,
                                   provenance='user_authored', stale=False)
                if body.experiment_spec:
                    if isinstance(body.experiment_spec,(DatasetCPUContract,A14Contract)):
                        from .execution_datasets import resolve_dataset
                        resolve_dataset(db,body.experiment_spec.dataset_id,owner,body.project_id,body.experiment_spec.dataset_hash)
                    cards[gate]['experiment_spec'] = body.experiment_spec.model_dump()
            else:
                if body.card is not None or body.details or body.experiment_spec is not None:
                    raise HTTPException(422, '确认不能同时修改卡片')
                if task['state'] == 'paused' or task.get('input_warning') or not available(task, gate):
                    raise HTTPException(409, '请先恢复任务、更新输入并确认上游决策')
                current = cards.get(gate)
                if not current or current.get('stale') or current.get('confirmed_version') == current['version']:
                    raise HTTPException(409, '没有可确认的新卡片；失效卡片请先修订')
                if gate=='G3' and current.get('experiment_spec'):
                    contract=parse_contract(current['experiment_spec'])
                    if isinstance(contract,(DatasetCPUContract,A14Contract)):
                        from .execution_datasets import resolve_dataset
                        resolve_dataset(db,contract.dataset_id,owner,body.project_id,contract.dataset_hash)
                current['confirmed_version'] = current['version']
                current['parent_versions'] = {name: cards[name]['version'] for name in GATES[:GATES.index(gate)]}
            task['version'] += 1
            return save(db, owner, body, task, gate + '_' + body.action, fingerprint)

    @api.post('/api/v1/research-tasks/{identity}/artifacts')
    def record_artifact(identity: str, body: ArtifactReceipt, owner=Depends(user)):
        with store.connect() as db:
            task = owned(db, identity, owner, body.project_id, True)
            fingerprint, old = replay(db, owner, body, identity + ':artifact')
            if old:
                return old
            if (task['version'] != body.expected_version or task['state'] != 'ready'
                    or task.get('input_warning') or not available(task, 'G4') or basis(task) != body.basis_hash):
                raise HTTPException(409, '产物对应旧版本或未确认契约；不能附着到当前目标，请保留原始产物并重新核对')
            # This endpoint records supplied text, not a trusted runner evaluation.
            artifact = dict(id=uuid.uuid4().hex, basis_hash=body.basis_hash,
                source_task_version=body.expected_version, kind=body.kind, title=body.title,
                content=body.content, content_hash=hashlib.sha256(body.content.encode()).hexdigest(),
                provenance='user_supplied_unverified')
            task.setdefault('artifacts', []).append(artifact)
            task['version'] += 1
            return save(db, owner, body, task, 'artifact_recorded', fingerprint)
