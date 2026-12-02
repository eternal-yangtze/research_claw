"""Restricted candidate execution; private evaluator is never model-visible."""
import builtins
import hashlib
import json
import sys
import types
import traceback
import packed_idea_evaluator_v3 as driver
from researchclaw.experiments.abc_harness import validate_candidate


def load(source):
    validate_candidate(source)
    allowed={'math','array','fractions','struct','bisect'}
    def limited_import(name,globals=None,locals=None,fromlist=(),level=0):
        if level:raise ImportError('Relative import denied')
        if name=='sys':return types.SimpleNamespace(getsizeof=sys.getsizeof,float_info=sys.float_info)
        if name not in allowed:raise ImportError('Import denied')
        return builtins.__import__(name,globals,locals,fromlist,0)
    safe={k:v for k,v in vars(builtins).items() if k not in {'open','eval','exec','compile','globals','locals','vars','getattr','setattr','delattr','input','breakpoint','help','exit','quit'}}
    safe['__import__']=limited_import
    module=types.ModuleType('compression');module.__dict__['__builtins__']=safe
    exec(compile(source,'compression.py','exec'),module.__dict__)
    return module


def main():
    raw_source=open('/candidate/compression.py','rb').read();source=raw_source.decode('utf8')
    packet=json.load(open('/datasets.json'));rows=[];failures=[]
    try:
        module=load(source)
        for row in packet['datasets']:
            try:rows.append(driver.evaluate(module,row,packet['seed']))
            except Exception:failures.append(dict(dataset=row['name'],error=traceback.format_exc()))
    except Exception:failures.append(dict(error=traceback.format_exc()))
    print(json.dumps(dict(valid=bool(rows) and not failures,rows=rows,failures=failures,candidate_sha256=hashlib.sha256(raw_source).hexdigest()),allow_nan=False))

if __name__=='__main__':main()
