import math
import pytest
from pydantic import ValidationError
from researchclaw.experiments.bounded_queries import QueryPilotContract,check_reconstruction,range_query_bound,linear_error_bound,accuracy_gate

def test_pointwise_sum_mean_and_signed_linear_bounds_are_different():
    assert range_query_bound(100,.5,'range_sum')==pytest.approx(50)
    assert range_query_bound(100,.5,'range_mean')==pytest.approx(.5)
    assert linear_error_bound([-2,3],.5)==pytest.approx(2.5)
    assert range_query_bound(1,0,'range_sum')==0

def test_empirical_close_answer_cannot_replace_requested_guarantee():
    result=accuracy_gate(100,100.01,50,.1)
    assert result['bound_valid'] and not result['accuracy_guaranteed'] and not result['passed']
    assert not accuracy_gate(100,101,.5,1)['bound_valid']

def test_original_unit_max_error_has_no_hidden_scaling_or_softening():
    assert check_reconstruction([1,2],[1.5,1.5],.5)['passed']
    assert not check_reconstruction([1,2],[1.50001,1.5],.5)['passed']
    with pytest.raises(ValueError):check_reconstruction([1],[True],1)
    with pytest.raises(ValueError):check_reconstruction([1],[math.nan],1)

@pytest.mark.parametrize('patch',[{'epsilon_absolute':True},{'epsilon_absolute':math.inf},{'epsilon_absolute':-1},{'queries':[]},{'mode':'streaming'},{'compression_objective':'guessed_ratio'}])
def test_unfrozen_or_unsupported_assumptions_cannot_sneak_into_contract(patch):
    body=dict(dataset_hash='a'*64,epsilon_absolute=.5,sum_absolute_tolerance=5,mean_absolute_tolerance=.5)
    with pytest.raises(ValidationError):QueryPilotContract(**(body|patch))

def test_pointwise_bounded_fit_need_not_be_least_squares_projection():
    # Constants form a vector space. This minimax constant has max error .5,
    # yet its residual is not orthogonal to constants; the LS constant is 1/3.
    original=[0,0,1];minimax=[.5]*3
    assert check_reconstruction(original,minimax,.5)['passed']
    assert math.fsum(a-b for a,b in zip(original,minimax))!=0

def test_new_research_contract_is_not_silently_run_as_old_l2_protocol():
    from researchclaw.experiments.cpu_contract import parse_contract
    spec=QueryPilotContract(dataset_hash='a'*64,epsilon_absolute=.5,sum_absolute_tolerance=5,mean_absolute_tolerance=.5)
    with pytest.raises(ValidationError):parse_contract(spec.model_dump())

def test_whole_segment_signed_sum_error_cannot_certify_arbitrary_subranges():
    original=[1,-1];reconstructed=[0,0]
    whole_segment_error=abs(sum(original)-sum(reconstructed))
    prefix_error=abs(original[0]-reconstructed[0])
    assert whole_segment_error==0 and prefix_error==1
    assert prefix_error<=range_query_bound(1,1,'range_sum')

def test_epsilon_feasibility_does_not_justify_projection_optimized_product_bound():
    # Plato p8 Eq(3) removes cross terms using orthogonal projection. A
    # merely epsilon-feasible constant fit need not satisfy that condition.
    original=[1,1];fit=[.5,.5]
    assert check_reconstruction(original,fit,.5)['passed']
    actual_energy_error=abs(sum(x*x for x in original)-sum(x*x for x in fit))
    residual_norm_squared=sum((x-f)**2 for x,f in zip(original,fit))
    assert actual_energy_error==1.5 and residual_norm_squared==.5
    assert actual_energy_error>residual_norm_squared
