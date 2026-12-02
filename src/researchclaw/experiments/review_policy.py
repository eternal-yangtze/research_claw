"""Post-trained small review-action policy; advisory only, never authorization.

This is supervised fine-tuning and DPO of a categorical neural decision head,
not generative-language-model fine-tuning. Inference uses portable JSON weights.
Inputs are host-observed experiment packets; no free-form source instructions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from researchclaw.core.artifacts import canonical_hash, file_hash

ACTIONS = ('repair_execution', 'retrieve_first', 'iterate', 'stop_scoped')
FEATURES = ('candidate', 'baseline', 'executed', 'correctness', 'fairness',
            'mechanism', 'comparison', 'tradeoff', 'confirmation',
            'log_ratio', 'literature_gap', 'coverage')


def observation_features(packet):
    """Normalize facts, NOT host_assessment's answer, into a fixed feature vector."""
    trials = packet.get('trials', [])
    candidates = [t for t in trials if t.get('role') == 'idea']
    baselines = [t for t in trials if t.get('role') == 'baseline']
    ratios = []
    for row in packet.get('comparisons', []):
        a, b = row.get('candidate_value'), row.get('baseline_value')
        if type(a) not in (int, float) or type(b) not in (int, float):
            continue
        if not math.isfinite(a) or not math.isfinite(b) or a <= 0 or b <= 0:
            continue
        ratios.append(a / b if row.get('lower_is_better', True) else b / a)
    required = packet.get('frozen_gate', {}).get('required_comparisons', [])
    # Count is a policy feature, never the host's stronger identity/coverage gate.
    coverage = bool(required) and len(required) == len(packet.get('comparisons', []))
    return [float(bool(candidates)), float(bool(baselines)),
            float(bool(trials) and all(t.get('executed') is True for t in trials)),
            float(packet.get('correctness_passed') is True),
            float(packet.get('fair_comparison') is True),
            float(packet.get('idea_validation', {}).get('passed') is True),
            float(bool(ratios)), float(packet.get('tradeoff_gate_passed') is True),
            float(packet.get('fresh_confirmation_passed') is True),
            max(-2., min(2., math.log(max(ratios)))) if ratios else 2.,
            float(packet.get('literature_gap') is True), float(coverage)]


class ReviewActionPolicy:
    def __init__(self, path, *, expected_sha256=None):
        self.path = Path(path)
        self.sha256 = file_hash(self.path)
        if expected_sha256 and self.sha256 != expected_sha256:
            raise ValueError('Review policy artifact changed')
        self.weights = json.loads(self.path.read_text(encoding='utf8'))
        self.quantization = self.weights.get('quantization', 'float')
        if self.quantization == 'int8_per_row':
            scales = self.weights.get('scales', [])
            rows = self.weights.get('weight_int8', [])
            if (len(scales) != len(ACTIONS) or len(rows) != len(ACTIONS)
                    or any(type(s) not in (int, float) or not math.isfinite(s) or s <= 0 for s in scales)
                    or any(len(row) != len(FEATURES) for row in rows)
                    or any(type(v) is not int or not -127 <= v <= 127 for row in rows for v in row)
                    or 'weight' in self.weights):
                raise ValueError('Invalid int8 policy weights')
            self.weights['weight'] = [[v * s for v in row] for row, s in zip(rows, scales)]
        elif self.quantization != 'float':
            raise ValueError('Unsupported policy quantization')
        if (self.weights.get('schema_version') != 1
                or self.weights.get('features') != list(FEATURES)
                or self.weights.get('actions') != list(ACTIONS)):
            raise ValueError('Incompatible review policy')
        if self.weights.get('stage') not in ('untrained', 'sft', 'sft_dpo'):
            raise ValueError('Unregistered training stage')
        if len(self.weights['weight']) != len(ACTIONS) or len(self.weights['bias']) != len(ACTIONS):
            raise ValueError('Invalid policy dimensions')
        if any(len(row) != len(FEATURES) for row in self.weights['weight']):
            raise ValueError('Invalid policy features')
        if any(type(v) not in (int, float) or not math.isfinite(v)
               for row in [*self.weights['weight'], self.weights['bias']] for v in row):
            raise ValueError('Nonfinite policy weights')

    def predict(self, packet):
        features = observation_features(packet)
        logits = [sum(a * b for a, b in zip(row, features)) + bias
                  for row, bias in zip(self.weights['weight'], self.weights['bias'])]
        exps = [math.exp(x - max(logits)) for x in logits]
        probabilities = [x / sum(exps) for x in exps]
        index = max(range(len(ACTIONS)), key=lambda i: probabilities[i])
        return dict(action=ACTIONS[index], confidence=probabilities[index],
                    probabilities=dict(zip(ACTIONS, probabilities)),
                    model_sha256=self.sha256, training_stage=self.weights['stage'],
                    packet_hash=canonical_hash(packet), advisory_only=True,
                    quantization=self.quantization,
                    limitation='Small structured action head; host evidence and authorization gates prevail')


def configured_policy():
    """Pinned release advisory; use RESEARCHCLAW_REVIEW_POLICY=off to ablate."""
    import os
    path = os.getenv('RESEARCHCLAW_REVIEW_POLICY')
    if path == 'off':
        return None
    if not path:
        return ReviewActionPolicy(Path(__file__).parent / 'assets' / 'review-policy-int8.json',
            expected_sha256='5818ac9b813a584324a69ad833d1e351c28586bd7c9d2e1efba1dd6845aec2ea')
    expected = os.getenv('RESEARCHCLAW_REVIEW_POLICY_SHA256')
    if not expected:
        raise ValueError('Configured policy requires a pinned SHA256')
    return ReviewActionPolicy(path, expected_sha256=expected)
