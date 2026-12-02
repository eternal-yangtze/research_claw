"""Cross-check host baseline numerical certificates independent of candidates."""
import importlib.util
from pathlib import Path
from fractions import Fraction as F
import pytest

path=Path(__file__).resolve().parents[2]/'scripts/packed_idea_evaluator_v3.py'
spec=importlib.util.spec_from_file_location('packed_driver',path);driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)

@pytest.mark.parametrize('xs',[[1.,2.,3.],[10000.,-10000.01,.00001],[3.25]*8,[.1,.2,-.3,.7]])
@pytest.mark.parametrize('mode',['raw_prefix','fixed_quantized'])
def test_baseline_state_wrapper_preserves_array_and_certifies_all_ranges(xs,mode):
    state,query=driver.baseline(xs,max(.001,.01*(max(xs)-min(xs))),mode)
    assert 'bound' in state and state['n']==len(xs)
    for l in range(len(xs)):
        for r in range(l+1,len(xs)+1):
            for k in ('sum','mean'):
                out=query(l,r,k);truth=sum(map(F,xs[l:r]))/(r-l if k=='mean' else 1)
                assert abs(F(out['answer'])-truth)<=F(out['bound'])

@pytest.mark.parametrize('mode',['raw_prefix','fixed_quantized'])
def test_zero_epsilon_constant_series_keeps_accuracy_budget(mode):
    xs=[3.25]*128;state,query=driver.baseline(xs,0.,mode)
    for l in range(len(xs)):
        for r in range(l+1,len(xs)+1):
            out=query(l,r,'mean');assert abs(out['answer']-3.25)<=out['bound']<=1e-7*3.25
