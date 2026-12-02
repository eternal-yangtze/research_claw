"""Local password accounts; existing historical identities remain protected."""
import hashlib
import secrets
from datetime import datetime, timezone

from fastapi import HTTPException
from pydantic import BaseModel, Field, field_validator

USER_ID_PATTERN = r'^[a-zA-Z0-9_@.-]{1,64}$'
USER_DAILY_LIMIT = 100
USER_BUCKET_CAPACITY = 10
USER_REFILL_PER_MINUTE = 2.0
ADMIN_QUOTA_MULTIPLIER = 10
ADMIN_DAILY_LIMIT = USER_DAILY_LIMIT * ADMIN_QUOTA_MULTIPLIER
ADMIN_BUCKET_CAPACITY = USER_BUCKET_CAPACITY * ADMIN_QUOTA_MULTIPLIER
ADMIN_REFILL_PER_MINUTE = USER_REFILL_PER_MINUTE * ADMIN_QUOTA_MULTIPLIER


class UserIdentity(BaseModel):
    user_id: str = Field(pattern=USER_ID_PATTERN)

    @field_validator('user_id')
    @classmethod
    def safe_identity(cls, value):
        if value in {'.', '..'}:
            raise ValueError('用户 ID 不能是 . 或 ..')
        return value


class Registration(UserIdentity):
    password: str = Field(min_length=10, max_length=256)
    invite_code: str = Field(default='', max_length=256)


class UserPolicy(BaseModel):
    status: str | None = Field(default=None, pattern=r'^(active|suspended)$')
    daily_request_limit: int | None = Field(default=None, ge=1, le=100000)
    bucket_capacity: int | None = Field(default=None, ge=1, le=10000)
    refill_per_minute: float | None = Field(default=None, gt=0, le=10000)


class AlertDecision(BaseModel):
    approve: bool


class PasswordChange(BaseModel):
    current_password: str = Field(max_length=256)
    new_password: str = Field(min_length=10,max_length=256)


class Accounts:
    def __init__(self, store):
        self.store = store
        store.database.migrate('014-local-accounts', '''CREATE TABLE web_accounts (
            user_id TEXT PRIMARY KEY, salt TEXT NOT NULL, password_hash TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now());''')
        store.database.migrate('015-account-governance', '''
            ALTER TABLE web_accounts ADD COLUMN role TEXT NOT NULL DEFAULT 'user';
            ALTER TABLE web_accounts ADD COLUMN status TEXT NOT NULL DEFAULT 'active';
            ALTER TABLE web_accounts ADD COLUMN daily_request_limit INTEGER NOT NULL DEFAULT 100;
            ALTER TABLE web_accounts ADD COLUMN bucket_capacity INTEGER NOT NULL DEFAULT 10;
            ALTER TABLE web_accounts ADD COLUMN refill_per_minute DOUBLE PRECISION NOT NULL DEFAULT 2;
            ALTER TABLE web_accounts ADD COLUMN bucket_tokens DOUBLE PRECISION NOT NULL DEFAULT 10;
            ALTER TABLE web_accounts ADD COLUMN bucket_refilled_at TIMESTAMPTZ NOT NULL DEFAULT now();
            CREATE TABLE account_daily_usage (
                user_id TEXT NOT NULL REFERENCES web_accounts(user_id) ON DELETE CASCADE,
                usage_day DATE NOT NULL, requests INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(user_id, usage_day));
            CREATE TABLE gateway_admin_alerts (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES web_accounts(user_id) ON DELETE CASCADE,
                state TEXT NOT NULL DEFAULT 'pending', reason TEXT NOT NULL,
                observed_concurrency INTEGER NOT NULL, suggested_daily_limit INTEGER NOT NULL,
                suggested_bucket_capacity INTEGER NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                decided_at TIMESTAMPTZ, decided_by TEXT);
            CREATE UNIQUE INDEX one_pending_gateway_alert_per_user
                ON gateway_admin_alerts(user_id) WHERE state='pending';''')

    @staticmethod
    def derive(password, salt):
        return hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 260000).hex()

    def register(self, body, invite):
        salt = secrets.token_hex(24)
        with self.store.connect() as db:
            # An existing historical ID must not be silently claimed by registration.
            if db.execute('SELECT 1 FROM sessions WHERE owner=? LIMIT 1', (body.user_id,)).fetchone():
                raise HTTPException(409, '此 ID 有历史会话，请使用历史账号认领入口')
            result = db.execute('INSERT INTO web_accounts VALUES(?,?,?,now()) ON CONFLICT DO NOTHING',
                (body.user_id, salt, self.derive(body.password, salt)))
            if not result.rowcount:
                raise HTTPException(409, '用户 ID 已注册')

    def verify(self, identity, password):
        with self.store.connect() as db:
            row = db.execute('SELECT * FROM web_accounts WHERE user_id=?', (identity,)).fetchone()
        return None if not row else secrets.compare_digest(self.derive(password, row['salt']), row['password_hash'])

    def change_password(self, identity, current, replacement):
        with self.store.connect() as db:
            row=db.execute('SELECT * FROM web_accounts WHERE user_id=? FOR UPDATE',(identity,)).fetchone()
            if not row or not secrets.compare_digest(self.derive(current,row['salt']),row['password_hash']):
                raise HTTPException(403,'当前密码不正确')
            salt=secrets.token_hex(24)
            db.execute('UPDATE web_accounts SET salt=?,password_hash=? WHERE user_id=?',
                       (salt,self.derive(replacement,salt),identity))

    def bootstrap_admin(self, configured_user=None):
        """Keep existing identities intact while assigning exactly the initial local owner."""
        with self.store.connect() as db:
            db.execute('SELECT pg_advisory_xact_lock(hashtext(?))',('rc-initial-admin',))
            if configured_user:
                db.execute('''UPDATE web_accounts SET role='admin',daily_request_limit=?,
                    bucket_capacity=?,refill_per_minute=?,bucket_tokens=? WHERE user_id=?''',
                    (ADMIN_DAILY_LIMIT, ADMIN_BUCKET_CAPACITY, ADMIN_REFILL_PER_MINUTE,
                     ADMIN_BUCKET_CAPACITY, configured_user))
            elif not db.execute("SELECT 1 FROM web_accounts WHERE role='admin' LIMIT 1").fetchone():
                first = db.execute('SELECT user_id FROM web_accounts ORDER BY created_at,user_id LIMIT 1').fetchone()
                if first:
                    db.execute('''UPDATE web_accounts SET role='admin',daily_request_limit=?,
                        bucket_capacity=?,refill_per_minute=?,bucket_tokens=? WHERE user_id=?''',
                        (ADMIN_DAILY_LIMIT, ADMIN_BUCKET_CAPACITY, ADMIN_REFILL_PER_MINUTE,
                         ADMIN_BUCKET_CAPACITY, first['user_id']))

    def account(self, identity):
        with self.store.connect() as db:
            row = db.execute('SELECT user_id,role,status,daily_request_limit,bucket_capacity,refill_per_minute,created_at '
                             'FROM web_accounts WHERE user_id=?', (identity,)).fetchone()
        return dict(row) if row else None

    def require_active(self, identity):
        account = self.account(identity)
        if not account:
            raise HTTPException(401, 'Account is not registered')
        if account['status'] != 'active':
            raise HTTPException(403, 'Account is suspended by an administrator')
        return account

    def admit_request(self, identity):
        """Atomically apply a persistent token bucket and a UTC daily request quota."""
        now = datetime.now(timezone.utc)
        with self.store.connect() as db:
            row = db.execute('SELECT * FROM web_accounts WHERE user_id=? FOR UPDATE', (identity,)).fetchone()
            if not row or row['status'] != 'active':
                raise HTTPException(403, 'Account is suspended by an administrator')
            elapsed = max(0.0, (now - row['bucket_refilled_at']).total_seconds())
            tokens = min(float(row['bucket_capacity']), float(row['bucket_tokens']) + elapsed * float(row['refill_per_minute']) / 60.0)
            usage = db.execute('SELECT requests FROM account_daily_usage WHERE user_id=? AND usage_day=? FOR UPDATE',
                               (identity, now.date())).fetchone()
            used = int(usage['requests']) if usage else 0
            if used >= int(row['daily_request_limit']):
                raise HTTPException(429, 'Daily request quota exhausted')
            if tokens < 1.0:
                raise HTTPException(429, 'Request rate exceeded; wait for the token bucket to refill')
            db.execute('UPDATE web_accounts SET bucket_tokens=?,bucket_refilled_at=? WHERE user_id=?',
                       (tokens - 1.0, now, identity))
            db.execute('INSERT INTO account_daily_usage(user_id,usage_day,requests) VALUES(?,?,1) '
                       'ON CONFLICT(user_id,usage_day) DO UPDATE SET requests=account_daily_usage.requests+1',
                       (identity, now.date()))

    def users(self):
        with self.store.connect() as db:
            rows = db.execute('''SELECT a.user_id,a.role,a.status,a.daily_request_limit,a.bucket_capacity,
                a.refill_per_minute,a.created_at,COALESCE(u.requests,0) AS requests_today
                FROM web_accounts a LEFT JOIN account_daily_usage u
                ON u.user_id=a.user_id AND u.usage_day=(now() AT TIME ZONE 'UTC')::date
                ORDER BY a.created_at,a.user_id''')
            return [dict(row) for row in rows]

    def update_policy(self, identity, policy):
        values = policy.model_dump(exclude_none=True)
        if not values:
            return self.account(identity)
        with self.store.connect() as db:
            account = db.execute('SELECT role FROM web_accounts WHERE user_id=?', (identity,)).fetchone()
            if not account:
                raise HTTPException(404, 'Unknown user')
            if account['role'] == 'admin':
                values.pop('status', None)
                values.update(daily_request_limit=ADMIN_DAILY_LIMIT,
                              bucket_capacity=ADMIN_BUCKET_CAPACITY,
                              refill_per_minute=ADMIN_REFILL_PER_MINUTE)
            columns = ','.join(f'{name}=?' for name in values)
            row = db.execute(f'UPDATE web_accounts SET {columns} WHERE user_id=?', (*values.values(), identity))
            if 'bucket_capacity' in values:
                db.execute('UPDATE web_accounts SET bucket_tokens=LEAST(bucket_tokens,bucket_capacity) WHERE user_id=?', (identity,))
        return self.account(identity)

    def alert_overload(self, identity, concurrency, threshold):
        if concurrency < threshold:
            return
        with self.store.connect() as db:
            account = db.execute('SELECT * FROM web_accounts WHERE user_id=?', (identity,)).fetchone()
            if not account or account['role'] == 'admin':
                return
            db.execute('''INSERT INTO gateway_admin_alerts
                (id,user_id,reason,observed_concurrency,suggested_daily_limit,suggested_bucket_capacity)
                VALUES(?,?,?,?,?,?) ON CONFLICT DO NOTHING''',
                (secrets.token_hex(16), identity, 'gateway_concurrency_threshold', concurrency,
                 max(10, min(int(account['daily_request_limit']), 50)),
                 max(1, min(int(account['bucket_capacity']), 3))))

    def alerts(self):
        with self.store.connect() as db:
            return [dict(row) for row in db.execute(
                'SELECT * FROM gateway_admin_alerts ORDER BY created_at DESC LIMIT 200')]

    def decide_alert(self, alert_id, administrator, approve):
        with self.store.connect() as db:
            row = db.execute('SELECT * FROM gateway_admin_alerts WHERE id=? FOR UPDATE', (alert_id,)).fetchone()
            if not row:
                raise HTTPException(404, 'Unknown alert')
            if row['state'] != 'pending':
                raise HTTPException(409, 'Alert was already decided')
            if approve:
                db.execute('UPDATE web_accounts SET daily_request_limit=?,bucket_capacity=?,bucket_tokens=LEAST(bucket_tokens,?) WHERE user_id=?',
                           (row['suggested_daily_limit'], row['suggested_bucket_capacity'], row['suggested_bucket_capacity'], row['user_id']))
            db.execute("UPDATE gateway_admin_alerts SET state=?,decided_at=now(),decided_by=? WHERE id=?",
                       ('approved' if approve else 'rejected', administrator, alert_id))

    def claim(self, body, invite):
        if not secrets.compare_digest(body.invite_code.encode(), invite.encode()):
            raise HTTPException(403, '历史账号认领需要本机邀请码')
        salt = secrets.token_hex(24)
        with self.store.connect() as db:
            if not db.execute('SELECT 1 FROM sessions WHERE owner=? LIMIT 1', (body.user_id,)).fetchone():
                raise HTTPException(404, '没有此 ID 的历史会话，请注册新账号')
            row = db.execute('INSERT INTO web_accounts VALUES(?,?,?,now()) ON CONFLICT DO NOTHING',
                (body.user_id, salt, self.derive(body.password, salt)))
            if not row.rowcount:
                raise HTTPException(409, '账号已认领，请直接登录')
