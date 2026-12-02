import json
import pytest
from researchclaw.experiments.abc_harness import visible_packet,paid_operation,validate_candidate


def test_visibility_canaries():
    feedback=[{'metric':'HOST_METRIC_CANARY'}];reviews=[{'advice':'REVIEW_CANARY'}]
    packets={g:visible_packet(g,{'evidence':'PUBLIC'},[],feedback,reviews) for g in 'ABC'}
    assert 'HOST_METRIC_CANARY' not in json.dumps(packets['A'])
    assert 'REVIEW_CANARY' not in json.dumps(packets['B'])
    assert 'REVIEW_CANARY' in json.dumps(packets['C'])
    packets['C']['experimental_feedback'].clear()
    assert len(feedback)==1


def test_paid_receipt_resume_and_unknown_fence(tmp_path):
    assert paid_operation(tmp_path/'ok',{'a':1},lambda:{'done':True})=={'done':True}
    assert paid_operation(tmp_path/'ok',{'a':1},lambda:pytest.fail('Replayed'))=={'done':True}
    with pytest.raises(ValueError):paid_operation(tmp_path/'ok',{'a':2},lambda:None)
    with pytest.raises(RuntimeError):paid_operation(tmp_path/'unknown',{},lambda:(_ for _ in ()).throw(RuntimeError('lost connection')))
    with pytest.raises(RuntimeError,match='fenced'):paid_operation(tmp_path/'unknown',{},lambda:pytest.fail('Replayed'))


@pytest.mark.parametrize('source',["import os", "open('/driver.py')", "x.__class__", "getattr(x,'read')", "from pathlib import Path", "math.isfinite = lambda x: True", "global query", "class Hidden: pass", "__builtins__['open']('secret')"])
def test_candidate_cannot_read_host_or_introspect(source):
    with pytest.raises(ValueError):validate_candidate(source)


def test_candidate_standard_numeric_code_allowed():
    validate_candidate('import math\nfrom array import array\ndef build(x,e): return {"payload":array("d",x)}')


def test_runtime_import_proxy_cannot_expose_host_files(monkeypatch):
    import importlib
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'scripts'))
    evaluator=importlib.import_module('abc_idea_evaluator')
    module=evaluator.load('import sys\nfrom array import array\ndef size(x): return sys.getsizeof(array("d",x))')
    assert module.size([1.,2.])>0
    assert not hasattr(module.sys,'modules')
    assert not hasattr(module.sys,'path')
    assert 'open' not in module.__dict__['__builtins__']
    with pytest.raises(ImportError):module.__dict__['__builtins__']['__import__']('os')
