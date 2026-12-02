"""Owned immutable datasets for explicitly supported CPU protocols."""
import json
import uuid
from fastapi import Depends,HTTPException
from pydantic import BaseModel,ConfigDict,Field
from researchclaw.experiments.integer_data import IntegerPacket,digits_packet

SCHEMA='''CREATE TABLE execution_datasets (
 id TEXT PRIMARY KEY,owner TEXT NOT NULL,project TEXT NOT NULL,name TEXT NOT NULL,
 content_hash TEXT NOT NULL,payload TEXT NOT NULL,manifest TEXT NOT NULL,
 UNIQUE(owner,project,content_hash));'''


class UploadDataset(BaseModel):
    model_config=ConfigDict(extra='forbid')
    project_id: str='default'
    name: str=Field(min_length=1,max_length=200)
    packet: IntegerPacket


class BuiltinDataset(BaseModel):
    model_config=ConfigDict(extra='forbid')
    project_id: str='default'


def resolve_dataset(db,identity,owner,project,expected_hash=None):
    row=db.execute('SELECT * FROM execution_datasets WHERE id=? AND owner=? AND project=?',(identity,owner,project)).fetchone()
    if not row:
        raise HTTPException(404,'Unknown owned execution dataset')
    packet=IntegerPacket.model_validate(json.loads(row['payload']))
    manifest=packet.manifest()
    if manifest['content_hash']!=row['content_hash'] or (expected_hash and expected_hash!=row['content_hash']):
        raise HTTPException(409,'数据内容与冻结版本不符，请重新核对数据并确认 G3')
    return dict(id=row['id'],name=row['name'],manifest=manifest,packet=packet.model_dump())


def register_dataset_routes(api,store,user,project):
    store.database.migrate('020-execution-datasets',SCHEMA)

    def save(owner,project_id,name,packet):
        project(owner,project_id)
        if not name.strip():
            raise HTTPException(422,'数据集名称不能为空白')
        manifest=packet.manifest()
        with store.connect() as db:
            db.execute('SELECT pg_advisory_xact_lock(hashtext(?))',(owner+':'+project_id+':dataset:'+manifest['content_hash'],))
            old=db.execute('SELECT id FROM execution_datasets WHERE owner=? AND project=? AND content_hash=?',(owner,project_id,manifest['content_hash'])).fetchone()
            if old:
                return resolve_dataset(db,old['id'],owner,project_id)
            identity=uuid.uuid4().hex
            db.execute('INSERT INTO execution_datasets VALUES(?,?,?,?,?,?,?)',
                       (identity,owner,project_id,name,manifest['content_hash'],json.dumps(packet.model_dump(),ensure_ascii=False),json.dumps(manifest,ensure_ascii=False)))
            return resolve_dataset(db,identity,owner,project_id)

    @api.post('/api/v1/execution-datasets',status_code=201)
    def upload(body: UploadDataset,owner=Depends(user)):
        return save(owner,body.project_id,body.name,body.packet)

    @api.post('/api/v1/execution-datasets/builtin-digits',status_code=201)
    def builtin(body: BuiltinDataset,owner=Depends(user)):
        try:
            packet=digits_packet()
        except ImportError:
            raise HTTPException(409,'当前运行环境缺少 scikit-learn；可安装项目已有依赖或导入整数 JSON 数据集')
        return save(owner,body.project_id,'UCI digits 固定 192 条压缩子集',packet)

    @api.get('/api/v1/execution-datasets')
    def listing(project_id: str='default',owner=Depends(user)):
        with store.connect() as db:
            return [dict(id=row['id'],name=row['name'],manifest=json.loads(row['manifest'])) for row in db.execute('SELECT * FROM execution_datasets WHERE owner=? AND project=? ORDER BY id',(owner,project_id))]

    @api.get('/api/v1/execution-datasets/{identity}')
    def detail(identity: str,project_id: str='default',owner=Depends(user)):
        with store.connect() as db:
            return resolve_dataset(db,identity,owner,project_id)
