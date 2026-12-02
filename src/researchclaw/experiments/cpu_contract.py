"""An explicit, bounded scientific contract for the first real v0.7 runner."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
import random


class CPUContract(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    protocol: Literal['synthetic_integer_rle_v1'] = 'synthetic_integer_rle_v1'
    population: Literal['iid', 'runs'] = 'iid'
    seed: int = Field(default=731, ge=1, le=1000000)
    minimum_saving: float = Field(default=.2, ge=0, le=.99)
    sample_count: Literal[8] = 8
    sample_length: Literal[512] = 512
    metric: Literal['mean_json_utf8_byte_saving'] = 'mean_json_utf8_byte_saving'
    baseline: Literal['plain_integer_json'] = 'plain_integer_json'
    compute: Literal['docker_cpu_no_network'] = 'docker_cpu_no_network'
    scope: Literal['synthetic_mechanism_only'] = 'synthetic_mechanism_only'


class DatasetCPUContract(BaseModel):
    model_config=ConfigDict(extra='forbid',frozen=True)
    protocol: Literal['integer_dataset_rle_v1']='integer_dataset_rle_v1'
    dataset_id: str=Field(pattern='^[0-9a-f]{32}$')
    dataset_hash: str=Field(pattern='^[0-9a-f]{64}$')
    minimum_saving: float=Field(default=.2,ge=0,le=.99)
    metric: Literal['mean_json_utf8_byte_saving']='mean_json_utf8_byte_saving'
    baseline: Literal['plain_integer_json']='plain_integer_json'
    compute: Literal['docker_cpu_no_network']='docker_cpu_no_network'
    scope: Literal['versioned_integer_dataset_only']='versioned_integer_dataset_only'


class A14Contract(BaseModel):
    """Original A14 shared residual L2 model; a bounded audit, not paper completion."""
    model_config=ConfigDict(extra='forbid',frozen=True)
    protocol: Literal['a14_static_certificate_v1']='a14_static_certificate_v1'
    dataset_id: str=Field(pattern='^[0-9a-f]{32}$')
    dataset_hash: str=Field(pattern='^[0-9a-f]{64}$')
    block_size: Literal[8]=8
    repeats: Literal[11]=11
    seed: Literal[731]=731
    baseline: Literal['raw_full_decode_independent_difference']='raw_full_decode_independent_difference'
    metric: Literal['correctness_then_warm_query_p50_p95']='correctness_then_warm_query_p50_p95'
    compute: Literal['docker_cpu_no_network']='docker_cpu_no_network'
    scope: Literal['a14_bounded_static_p0_only']='a14_bounded_static_p0_only'


CPUExperiment=CPUContract|DatasetCPUContract|A14Contract


def parse_contract(value):
    return TypeAdapter(CPUExperiment).validate_python(value)


def dataset(spec: CPUContract, split: str):
    offsets = {'train': 0, 'validation': 1000003, 'test': 2000003}
    if split not in offsets:
        raise ValueError('Unknown split')
    rng = random.Random(spec.seed + offsets[split])
    result = []
    for _ in range(spec.sample_count):
        if spec.population == 'iid':
            values = [rng.randrange(-100, 101) for _ in range(spec.sample_length)]
        else:
            values = []
            while len(values) < spec.sample_length:
                values.extend([rng.randrange(-100, 101)] * rng.randrange(8, 33))
            values = values[:spec.sample_length]
        result.append(values)
    return result
