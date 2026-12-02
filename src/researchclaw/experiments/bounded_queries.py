"""Independent elementary checks for the revised single-series research task.

These are generic L-infinity consequences, NOT a reproduction of Plato's
tight bounds or an implementation of PLA/NeaTS. No compressor is supplied here.
"""
import math
from pydantic import BaseModel,ConfigDict,Field,field_validator
from typing import Literal

class QueryPilotContract(BaseModel):
    model_config=ConfigDict(extra='forbid',frozen=True,allow_inf_nan=False)
    protocol:Literal['single_series_epsilon_query_pilot_v1']='single_series_epsilon_query_pilot_v1'
    dataset_hash:str=Field(pattern='^[0-9a-f]{64}$')
    epsilon_absolute:float=Field(ge=0)
    mode:Literal['static']='static'
    queries:tuple[Literal['range_sum','range_mean'],...]=('range_sum','range_mean')
    sum_absolute_tolerance:float=Field(ge=0)
    mean_absolute_tolerance:float=Field(ge=0)
    primary_metric:Literal['query_latency_p95_at_declared_accuracy']='query_latency_p95_at_declared_accuracy'
    compression_objective:None=None
    compression_reporting:Literal['bytes_build_time_descriptive_only']='bytes_build_time_descriptive_only'
    scope:Literal['exploratory_static_single_series']='exploratory_static_single_series'

    @field_validator('epsilon_absolute','sum_absolute_tolerance','mean_absolute_tolerance',mode='before')
    @classmethod
    def reject_bool(cls,value):
        if isinstance(value,bool): raise ValueError('Numeric bounds cannot be bool')
        return value

    @field_validator('queries')
    @classmethod
    def nonempty_queries(cls,value):
        if not value or len(set(value))!=len(value): raise ValueError('Queries must be nonempty and unique')
        return value

def finite(value):
    if type(value) not in (int,float) or not math.isfinite(value): raise ValueError('Expected finite numeric value, not bool')
    return value

def check_reconstruction(original,reconstructed,epsilon):
    epsilon=finite(epsilon)
    if epsilon<0 or not original or len(original)!=len(reconstructed): raise ValueError('Invalid reconstruction contract')
    errors=[abs(finite(a)-finite(b)) for a,b in zip(original,reconstructed)]
    maximum=max(errors)
    return dict(max_absolute_error=maximum,epsilon_absolute=epsilon,passed=maximum<=epsilon)

def linear_error_bound(weights,epsilon):
    """|sum(w*x)-sum(w*xhat)| <= epsilon*sum(|w|), by triangle inequality."""
    epsilon=finite(epsilon)
    if epsilon<0 or not weights: raise ValueError('Nonempty weights and nonnegative epsilon required')
    bound=epsilon*math.fsum(abs(finite(w)) for w in weights)
    if not math.isfinite(bound): raise ValueError('Error bound overflow')
    return math.nextafter(bound,math.inf) if bound else 0.0

def range_query_bound(count,epsilon,query):
    if type(count) is not int or count<1: raise ValueError('Range length must be positive integer')
    if query=='range_sum': return linear_error_bound([count],epsilon)
    if query=='range_mean': return linear_error_bound([1],epsilon)
    raise ValueError('Unsupported query; derive and verify its own propagation rule')

def accuracy_gate(oracle,answer,reported_bound,target):
    oracle,answer,reported_bound,target=map(finite,(oracle,answer,reported_bound,target))
    if min(reported_bound,target)<0: raise ValueError('Negative error tolerance')
    error=abs(oracle-answer)
    return dict(answer_error=error,bound_valid=error<=reported_bound,
        accuracy_guaranteed=reported_bound<=target,
        passed=error<=reported_bound and reported_bound<=target)
