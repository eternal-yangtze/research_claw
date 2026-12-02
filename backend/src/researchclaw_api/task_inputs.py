"""Immutable selected inputs and invalidation of decisions depending on profiles."""
import json
from .task_gates import invalidate

from fastapi import HTTPException


def resolve_inputs(db, owner, project, document_ids, profile_ids, correction):
    documents, profiles = [], []
    for identity in sorted(set(document_ids)):
        row = db.execute('SELECT id,filename,content_hash,characters FROM research_context_documents WHERE id=? AND owner=? AND project=?',
                         (identity, owner, project)).fetchone()
        if not row:
            raise HTTPException(404, 'Unknown owned research document')
        documents.append(dict(row))
    for identity in sorted(set(profile_ids)):
        row = db.execute("SELECT id,category,profile_key,version,content FROM research_profile_entries WHERE id=? AND owner=? AND project=? AND status='active'",
                         (identity, owner, project)).fetchone()
        if not row:
            raise HTTPException(409, '所选记忆已修改或停用，请重新选择当前版本')
        profiles.append(dict(row))
    return dict(documents=documents, profiles=profiles, correction=correction.strip())


def invalidate_profile_tasks(db, owner, project, profile_id):
    # Direct legacy store users may not have installed the task API migration.
    if not db.execute("SELECT to_regclass('research_tasks')").fetchone()[0]:
        return
    rows = db.execute('SELECT * FROM research_tasks WHERE owner=? AND project=? ORDER BY id FOR UPDATE', (owner, project)).fetchall()
    for row in rows:
        task = json.loads(row['payload'])
        if task['state'] == 'cancelled' or not any(p['id'] == profile_id for p in task.get('inputs', {}).get('profiles', [])):
            continue
        task.update(version=task['version'] + 1, card_version=task['card_version'] + 1,
                    confirmed_card_version=None, input_warning='采用的记忆已修改或停用，请重新选择输入并确认')
        invalidate(task, 'G1')
        if task['state'] != 'paused':
            task['state'] = 'awaiting_confirmation'
        payload = json.dumps(task, ensure_ascii=False)
        db.execute('UPDATE research_tasks SET version=?,payload=? WHERE id=?', (task['version'], payload, row['id']))
        db.execute('INSERT INTO research_task_events(task,version,kind,snapshot) VALUES(?,?,?,?)',
                   (row['id'], task['version'], 'memory_invalidated', payload))


def task_context(store, identity, owner, project, session, expected_version):
    with store.connect() as db:
        row = db.execute('SELECT * FROM research_tasks WHERE id=? AND owner=? AND project=? AND session=?',
                         (identity, owner, project, session)).fetchone()
        if not row:
            raise HTTPException(404, 'Unknown session-bound task')
        task = json.loads(row['payload'])
        if task['version'] != expected_version or task['state'] != 'ready' or task.get('input_warning'):
            raise HTTPException(409, '任务已变化、暂停或尚未确认，请重新查看后继续')
        inputs = task.get('inputs', dict(documents=[], profiles=[], correction=''))
        current = resolve_inputs(db, owner, project, [d['id'] for d in inputs['documents']], [p['id'] for p in inputs['profiles']], inputs['correction'])
        if inputs != current:
            raise HTTPException(409, '任务采用的输入已变化，请重新确认')
        latest=task.get('latest_execution')
        if latest:
            row=db.execute("SELECT payload FROM research_execution_jobs WHERE id=? AND owner=? AND project=? AND status='completed'",
                           (latest['job_id'],owner,project)).fetchone()
            if row:
                from .task_gates import basis, available
                job=json.loads(row['payload'])
                if available(task,'G4') and job['basis_hash']==basis(task):
                    result=job['result']
                    task['execution_result']=dict(job_id=job['id'],basis_hash=job['basis_hash'],scope=result['scope'],
                        delivery_status=result['delivery_status'],evaluation=result['evaluation'],next_iteration=result['next_iteration'])
        return task
