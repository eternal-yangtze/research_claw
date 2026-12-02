"""Host-owned evaluation: never accepts success claims or metrics from candidate code."""
import json
import math
from .cpu_contract import CPUContract, dataset
from researchclaw.core.artifacts import canonical_hash


def json_bytes(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))


def validate_encoding(values, encoded):
    if not isinstance(encoded, list) or len(encoded) > len(values):
        raise ValueError('Invalid or oversized run list')
    decoded = []
    previous = None
    for pair in encoded:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError('Invalid run pair')
        value, count = pair
        if type(value) is not int or type(count) is not int or count <= 0 or len(decoded) + count > len(values):
            raise ValueError('Invalid integer/count or decompression size')
        if decoded and previous == value:
            raise ValueError('Noncanonical adjacent runs')
        decoded.extend([value] * count)
        previous = value
    if decoded != values:
        raise ValueError('Lossless roundtrip failed')


def engineering(report):
    try:
        samples = [[], [0], [1, 1, -3, -3, -3, 7]]
        if len(report['cases']) != 4 or len(report['invalid']) != 7 or not all(v is True for v in report['invalid']):
            raise ValueError('Input validation failed')
        for expected, result in zip(samples, report['cases'][:3]):
            validate_encoding(expected, result['encoded'])
            if result['decoded'] != expected:
                raise ValueError('Candidate decode failed')
        if report['cases'][3].get('error') not in ('ValueError', 'TypeError'):
            raise ValueError('Boolean input was accepted')
        return dict(passed=True, checks=['empty', 'signed_integers', 'canonical_rle', 'invalid_counts', 'reject_bool'])
    except (KeyError, TypeError, ValueError) as exc:
        return dict(passed=False, error=str(exc))


def evaluate(spec, split: str, raw: dict, *, samples=None):
    samples = dataset(spec, split) if samples is None else samples
    result = dict(schema='researchclaw-cpu-evaluation-v1', split=split,
                  dataset_hash=canonical_hash(samples), spec_hash=canonical_hash(spec.model_dump()),
                  scope=spec.scope, engineering_success_is_not_science=True)
    try:
        rows = raw['samples']
        if len(rows) != len(samples):
            raise ValueError('Missing or extra samples')
        metrics = []
        for values, row in zip(samples, rows):
            validate_encoding(values, row['encoded'])
            if row['decoded'] != values or any(type(v) is not int for v in row['decoded']):
                raise ValueError('Candidate decoding mismatch')
            baseline, candidate = json_bytes(values), json_bytes(row['encoded'])
            metrics.append(dict(baseline_bytes=baseline, candidate_bytes=candidate, saving=1-candidate/baseline))
        saving = math.fsum(row['saving'] for row in metrics) / len(metrics)
        result.update(validity_status='verified', hypothesis_outcome='supported' if saving >= spec.minimum_saving else 'not_supported',
                      mean_saving=saving, minimum_saving=spec.minimum_saving, samples=metrics,
                      interpretation='Only this frozen dataset/split and representation metric; no speed, classification, writer-generalization or novelty claim')
    except (KeyError, TypeError, ValueError) as exc:
        result.update(validity_status='invalid', hypothesis_outcome='inconclusive', error=str(exc))
    return result
