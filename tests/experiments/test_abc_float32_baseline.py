"""Float32 is a comparator, never a newly discovered method claim."""
import importlib.util
from pathlib import Path
from fractions import Fraction
import pytest

spec=importlib.util.spec_from_file_location('abc_driver_test',Path(__file__).resolve().parents[2]/'scripts/packed_idea_evaluator_v3.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)


@pytest.mark.parametrize('xs',[[.1,.2,-.3,.7],[1.125,2.25,3.5,-4.],list(map(float,range(32)))])
def test_float32_comparator_certifies_every_range(xs):
    epsilon=.01*(max(xs)-min(xs));state,query=driver.baseline(xs,epsilon,'float32_prefix')
    assert state['index'].typecode=='f'
    for left in range(len(xs)):
        for right in range(left+1,len(xs)+1):
            for kind in ('sum','mean'):
                truth=sum(map(Fraction,xs[left:right]))/(right-left if kind=='mean' else 1)
                result=query(left,right,kind)
                assert abs(Fraction(result['answer'])-truth)<=Fraction(result['bound'])
                assert result['bound']<=epsilon*(right-left if kind=='sum' else 1)+1e-7*max(1,abs(float(truth)))
