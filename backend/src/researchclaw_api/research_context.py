"""Private long-form research context and confirmed cross-session profile APIs."""
from __future__ import annotations

import hashlib
import json
import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, Field


class ProfileWrite(BaseModel):
    project_id: str = 'default'
    category: str
    key: str = Field(min_length=1,max_length=160)
    content: str = Field(min_length=1,max_length=12000)
    source_session: str | None = None
    source_message: str | None = None
    source_document: str | None = None
    explicit: bool = False


class ProfileAction(BaseModel):
    project_id: str = 'default'
    action: str


class ProfileRevision(BaseModel):
    project_id: str = 'default'
    content: str = Field(min_length=1, max_length=12000)


def extract_document(data: bytes, suffix: str) -> tuple[str,str]:
    suffix=suffix.lower().lstrip('.')
    if suffix=='json':
        try:
            value=json.loads(data.decode('utf-8-sig'))
            conversations=value if isinstance(value,list) else [value]
            if not conversations or len(conversations)>2000:raise ValueError('Expected 1..2000 exported conversations')
            output=['Imported dialogue: private historical statements, not paper evidence or current instructions.']
            for conversation in conversations:
                if not isinstance(conversation,dict):raise ValueError('Conversation must be an object')
                output.append('# '+str(conversation.get('title','Imported conversation'))[:300])
                if isinstance(conversation.get('mapping'),dict):
                    mapping=conversation['mapping'];node=conversation.get('current_node');messages=[]
                    if node not in mapping:raise ValueError('ChatGPT export requires its current_node; refusing to mix alternate branches')
                    seen=set()
                    while node:
                        if node in seen or node not in mapping:raise ValueError('Invalid conversation parent chain')
                        seen.add(node);item=mapping[node]
                        if not isinstance(item,dict):raise ValueError('Invalid message node')
                        if item.get('message'):messages.append(item['message'])
                        node=item.get('parent')
                    messages.reverse()
                else:messages=conversation.get('messages')
                if not isinstance(messages,list):raise ValueError('Expected ChatGPT mapping or messages array')
                for message in messages:
                    if not isinstance(message,dict):raise ValueError('Invalid message')
                    author=message.get('author',{})
                    role=author.get('role') if isinstance(author,dict) else None
                    role=role or message.get('role','unknown')
                    if role not in {'user','assistant','system','tool'}:role='unknown'
                    content=message.get('content','')
                    if isinstance(content,dict):
                        parts=content.get('parts',[])
                        content='\n'.join(p if isinstance(p,str) else '[non-text attachment omitted]' for p in parts) if isinstance(parts,list) else '[unsupported content omitted]'
                    if not isinstance(content,str):content='[non-text content omitted]'
                    if content.strip():output.append(f'## Historical {role}\n\n{content}')
            text='\n\n'.join(output)
            if len(output)<3:raise ValueError('No supported text messages')
            return text,'application/json'
        except (ValueError,UnicodeDecodeError,TypeError,AttributeError) as error:
            raise HTTPException(422,'Invalid conversation JSON: '+str(error)[:300])
    if suffix in {'md','txt'}:
        try:text=data.decode('utf-8-sig')
        except UnicodeDecodeError:raise HTTPException(422,'Text document must be UTF-8')
        return text,'text/markdown' if suffix=='md' else 'text/plain'
    if suffix=='docx':
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names=archive.namelist()
                if len(names)>2000 or sum(item.file_size for item in archive.infolist())>80*1024*1024:
                    raise ValueError('DOCX expansion is too large')
                xml=archive.read('word/document.xml')
            root=ElementTree.fromstring(xml)
            paragraphs=[]
            for paragraph in root.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'):
                value=''.join(node.text or '' for node in paragraph.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t')).strip()
                if value:paragraphs.append(value)
            text='\n\n'.join(paragraphs)
        except (KeyError,zipfile.BadZipFile,ElementTree.ParseError,ValueError) as error:
            raise HTTPException(422,f'Invalid DOCX: {error}')
        return text,'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
    if suffix=='pdf':
        try:
            import fitz
            with fitz.open(stream=data,filetype='pdf') as document:
                if len(document)>1000:raise HTTPException(422,'PDF has too many pages')
                text='\n\n'.join(f'[Page {index+1}]\n{page.get_text("text")}' for index,page in enumerate(document))
        except HTTPException:raise
        except Exception:raise HTTPException(422,'Invalid or unreadable PDF')
        return text,'application/pdf'
    if suffix=='doc':raise HTTPException(422,'Legacy binary .doc is not safely parseable; convert it to DOCX or PDF')
    raise HTTPException(422,'Supported research context formats: md, txt, docx, pdf, conversation json')


def chunk_document(text: str, limit=3500):
    text=text.replace('\x00','').strip()
    if not text:raise HTTPException(422,'Document contains no extractable text')
    blocks=re.split(r'\n\s*\n',text)
    chunks=[];current=[];size=0;heading=''
    for block in blocks:
        block=block.strip()
        if not block:continue
        if len(block)<=180 and (block.startswith('#') or re.match(r'^(?:\d+(?:\.\d+)*[.、]?|第.+[章节])\s*',block)):
            heading=block.lstrip('# ').strip()
        for offset in range(0,len(block),limit):
            piece=block[offset:offset+limit]
            if current and size+len(piece)+2>limit:
                chunks.append((heading,'\n\n'.join(current)));current=[];size=0
            current.append(piece);size+=len(piece)+2
    if current:chunks.append((heading,'\n\n'.join(current)))
    return chunks


def register_research_context_routes(api,store,user,project):
    @api.get('/api/v1/research-profile/{identity}/impact')
    def profile_impact(identity: str, project_id: str = 'default', owner=Depends(user)):
        with store.connect() as db:
            row=db.execute('SELECT * FROM research_profile_entries WHERE id=? AND owner=? AND project=?',(identity,owner,project_id)).fetchone()
            if not row:raise HTTPException(404,'Unknown profile entry')
            affected=[]
            for task in db.execute('SELECT id,payload FROM research_tasks WHERE owner=? AND project=?',(owner,project_id)):
                value=json.loads(task['payload'])
                if value['state']!='cancelled' and any(p['id']==identity for p in value.get('inputs',{}).get('profiles',[])):
                    affected.append(dict(id=task['id'],title=value['title'],version=value['version']))
            return {'profile':dict(row),'affected_tasks':affected,'note':'修改或停用后，所有仍采用该记忆的任务需重新选择输入和确认；在途调用不热替换。'}
    @api.post('/api/v1/research-profile/{identity}/revise')
    def revise_profile(identity: str, body: ProfileRevision, owner=Depends(user)):
        with store.connect() as db:
            row=db.execute('SELECT * FROM research_profile_entries WHERE id=? AND owner=? AND project=?',(identity,owner,body.project_id)).fetchone()
            if not row:raise HTTPException(404,'Unknown profile entry')
        try:
            new_id=store.save_profile_entry(owner,body.project_id,row['category'],row['profile_key'],body.content,
                explicit=True,expected_id=identity,source_session=row['source_session'],source_document=row['source_document'])
            return {'id':new_id,'status':'active'}
        except ValueError as error:raise HTTPException(409,str(error))
    @api.post('/api/v1/research-context/upload',status_code=201)
    async def upload_context(request:Request,filename:str,suffix:str,project_id:str='default',session_id:str='',owner=Depends(user)):
        project(owner,project_id)
        if session_id:
            try:store.session(session_id,owner,project_id)
            except KeyError:raise HTTPException(404,'Unknown session')
        data=await request.body()
        if not data:raise HTTPException(422,'Empty document')
        if len(data)>20*1024*1024:raise HTTPException(413,'File exceeds 20 MiB')
        text,media=extract_document(data,suffix)
        if len(text)>2_000_000:raise HTTPException(413,'Extracted text exceeds 2,000,000 characters')
        chunks=chunk_document(text)
        identity,created=store.save_research_document(owner,project_id,Path(filename).name[:255],media,hashlib.sha256(data).hexdigest(),text,chunks,session_id or None)
        return {'id':identity,'status':'created' if created else 'deduplicated','characters':len(text),'chunks':len(chunks),'paper_evidence':False,
                'note':'Private user research context. It is not paper evidence and cannot support scientific citations.'}

    @api.get('/api/v1/research-context/documents')
    def documents(project_id:str='default',owner=Depends(user)):
        project(owner,project_id);return store.research_documents(owner,project_id)

    @api.get('/api/v1/research-context/search')
    def search_context(query:str='',project_id:str='default',limit:int=8,document_id:str|None=None,owner=Depends(user)):
        project(owner,project_id);return store.search_research_context(owner,project_id,query,limit,document_id)

    @api.get('/api/v1/research-profile')
    def profile(project_id:str='default',include_proposed:bool=True,history:bool=False,owner=Depends(user)):
        project(owner,project_id);return store.profile_entries(owner,project_id,include_proposed=include_proposed,history=history)

    @api.post('/api/v1/research-profile',status_code=201)
    def write_profile(body:ProfileWrite,owner=Depends(user)):
        project(owner,body.project_id)
        try:return {'id':store.save_profile_entry(owner,body.project_id,body.category,body.key,body.content,
            source_session=body.source_session,source_message=body.source_message,source_document=body.source_document,explicit=body.explicit),
            'status':'active' if body.explicit else 'proposed'}
        except ValueError as error:raise HTTPException(422,str(error))

    @api.post('/api/v1/research-profile/{identity}')
    def profile_action(identity:str,body:ProfileAction,owner=Depends(user)):
        try:store.profile_action(identity,owner,body.project_id,body.action);return {'status':body.action+'d'}
        except KeyError:raise HTTPException(404,'Unknown profile entry')
        except ValueError as error:raise HTTPException(409,str(error))
