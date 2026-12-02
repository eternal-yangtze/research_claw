"""Postgres execution outbox, leases and reconnectable user notifications.

Execution jobs are not conversational runs (the latter's Redis queue has a runs
foreign key). Polling this transactional outbox needs no second queue service.
Expired work is blocked for reconciliation, never automatically paid again.
"""
import json
import logging
import threading
import time
import uuid

SCHEMA = '''ALTER TABLE research_execution_jobs ADD COLUMN lease_token TEXT;
ALTER TABLE research_execution_jobs ADD COLUMN lease_until DOUBLE PRECISION NOT NULL DEFAULT 0;
CREATE TABLE research_execution_events (
 seq BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 job TEXT NOT NULL REFERENCES research_execution_jobs(id) ON DELETE CASCADE,
 owner TEXT NOT NULL, project TEXT NOT NULL, event TEXT NOT NULL,
 payload TEXT NOT NULL, created DOUBLE PRECISION NOT NULL);
CREATE INDEX research_execution_pending ON research_execution_jobs(status,lease_until);
CREATE INDEX research_execution_notifications ON research_execution_events(owner,project,seq);'''


class ExecutionQueue:
    def __init__(self, store, execute, *, workers=2, lease_seconds=60):
        self.store, self.execute = store, execute
        self.workers, self.lease_seconds = workers, lease_seconds
        self.stop = threading.Event()
        self.threads = []
        store.database.migrate('021-execution-outbox', SCHEMA)

    @staticmethod
    def event(db, job, event, payload=None):
        db.execute('INSERT INTO research_execution_events(job,owner,project,event,payload,created) VALUES(?,?,?,?,?,?)',
                   (job['id'], job['owner'], job['project_id'], event,
                    json.dumps(payload or {}, ensure_ascii=False), time.time()))

    def start(self):
        for index in range(self.workers):
            thread = threading.Thread(target=self.consume, name='rc-experiment-'+str(index), daemon=True)
            thread.start()
            self.threads.append(thread)

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=5)

    def claim(self):
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM research_execution_jobs WHERE status='queued' ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1").fetchone()
            if not row:
                return None
            job = json.loads(row['payload'])
            token = uuid.uuid4().hex
            job.update(status='running', heartbeat=time.time(), error=None)
            db.execute('UPDATE research_execution_jobs SET status=?,payload=?,lease_token=?,lease_until=? WHERE id=?',
                       ('running', json.dumps(job, ensure_ascii=False), token, time.time()+self.lease_seconds, job['id']))
            self.event(db, job, 'execution.started')
            return job, token

    def active(self, db, identity, token, *, renew=False):
        row = db.execute('SELECT * FROM research_execution_jobs WHERE id=? FOR UPDATE', (identity,)).fetchone()
        if (not row or row['lease_token'] != token or row['lease_until'] < time.time()
                or row['status'] != 'running' or self.stop.is_set()):
            from researchclaw.experiments.cpu_pipeline import Stopped
            raise Stopped('工作进程租约已失效或服务停止；保留检查点，不发布旧结果，不自动重发付费调用')
        if renew:
            db.execute('UPDATE research_execution_jobs SET lease_until=? WHERE id=?',
                       (time.time()+self.lease_seconds, identity))

    def repair(self):
        with self.store.connect() as db:
            rows = db.execute("SELECT * FROM research_execution_jobs WHERE status='running' AND lease_until<? FOR UPDATE SKIP LOCKED", (time.time(),)).fetchall()
            for row in rows:
                job = json.loads(row['payload'])
                job.update(status='blocked', error='工作进程失联；请恢复核对原进程及检查点。未知付费调用不会自动重发。')
                db.execute("UPDATE research_execution_jobs SET status='blocked',payload=?,lease_token=NULL,lease_until=0 WHERE id=?",
                           (json.dumps(job, ensure_ascii=False), job['id']))
                self.event(db, job, 'execution.interrupted', {'automatic_replay': False})

    def consume(self):
        while not self.stop.is_set():
            try:
                self.repair()
                claimed = self.claim()
                if claimed:
                    job, token = claimed
                    self.execute(job['id'], job['owner'], job['project_id'], token)
                    continue
            except Exception as error:
                logging.warning('Experiment outbox observation: %s', type(error).__name__)
            self.stop.wait(.2)
