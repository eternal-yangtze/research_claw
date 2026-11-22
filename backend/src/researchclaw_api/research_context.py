"""Private long-form research context and confirmed cross-session profile APIs."""
from __future__ import annotations

import hashlib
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


def extract_document(data: bytes, suffix: str) -> tuple[str,str]:
    suffix=suffix.lower().lstrip('.')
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
    raise HTTPException(422,'Supported research context formats: md, txt, docx, pdf')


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
