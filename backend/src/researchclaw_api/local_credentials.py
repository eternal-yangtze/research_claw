"""User-bound Windows DPAPI credential storage; permission-restricted Unix fallback."""
import ctypes
import json
import os
from pathlib import Path
import tempfile


class Blob(ctypes.Structure):
    _fields_=[('size',ctypes.c_ulong),('data',ctypes.POINTER(ctypes.c_ubyte))]


def crypt(data, decrypt=False):
    buffer=ctypes.create_string_buffer(data)
    source=Blob(len(data),ctypes.cast(buffer,ctypes.POINTER(ctypes.c_ubyte)))
    output=Blob()
    function=ctypes.windll.crypt32.CryptUnprotectData if decrypt else ctypes.windll.crypt32.CryptProtectData
    if not function(ctypes.byref(source),None,None,None,None,1,ctypes.byref(output)):
        raise ctypes.WinError()
    try:return ctypes.string_at(output.data,output.size)
    finally:ctypes.windll.kernel32.LocalFree(output.data)


def save_credentials(path,values):
    path=Path(path);data=json.dumps(values).encode()
    data=b'DPAPI1\n'+crypt(data) if os.name=='nt' else b'LOCAL1\n'+data
    fd,temporary=tempfile.mkstemp(dir=path.parent,prefix='.credentials-')
    try:
        with os.fdopen(fd,'wb') as out:out.write(data)
        if os.name!='nt':os.chmod(temporary,0o600)
        os.replace(temporary,path)
    finally:
        if Path(temporary).exists():Path(temporary).unlink()


def load_credentials(path):
    path=Path(path)
    if not path.exists():return {}
    header,data=path.read_bytes().split(b'\n',1)
    if header==b'DPAPI1':data=crypt(data,decrypt=True)
    elif header!=b'LOCAL1':raise ValueError('Unknown credential format')
    values=json.loads(data)
    return {key:str(value) for key,value in values.items() if key in {
        'RESEARCHCLAW_MODEL_BASE_URL','RESEARCHCLAW_MODEL_NAME','RESEARCHCLAW_MODEL_API_KEY'}}
