"""One fixed int8 export and disjoint silver check; no training or test tuning."""
import json
from pathlib import Path
from researchclaw.core.artifacts import file_hash, write_json
from researchclaw.experiments.review_policy import ReviewActionPolicy
from train_review_action_policy import examples

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.cpu-runtime/research-loop-v2/quantization'


def main():
    source = ROOT / '.cpu-runtime/research-acceptance-v1/policy-r2/sft_dpo.json'
    original = json.loads(source.read_text(encoding='utf8'))
    rows = original.pop('weight')
    scales = [max(abs(v) for v in row)/127 or 1. for row in rows]
    original.update(quantization='int8_per_row', scales=scales,
        weight_int8=[[round(v/s) for v in row] for row, s in zip(rows, scales)],
        source_sha256=file_hash(source))
    path = OUT / 'sft-dpo-int8.json'
    write_json(path, original)
    baseline, quantized = ReviewActionPolicy(source), ReviewActionPolicy(path)
    # New generator seed revision, fixed before looking at labels; synthetic
    # transfer check only, no claim of real-paper reasoning quality.
    heldout = examples('heldout', revision=3)
    a = [baseline.predict(r['packet'])['action'] for r in heldout]
    b = [quantized.predict(r['packet'])['action'] for r in heldout]
    agreement = sum(x == y for x, y in zip(a,b))/len(a)
    accuracy = sum(x == r['target'] for x,r in zip(b,heldout))/len(b)
    report = dict(schema_version=1, n=len(b), agreement=agreement, accuracy=accuracy,
        source_sha256=file_hash(source), quantized_sha256=file_hash(path),
        parameter_storage_bytes_float32=52*4, parameter_storage_bytes_int8=48+8*4,
        json_bytes_before=source.stat().st_size, json_bytes_after=path.stat().st_size,
        heldout_provenance='programmatic_silver; new fixed generator seed, no optimization',
        generative_model=False, gate_passed=agreement >= .99 and accuracy >= .90,
        latency_improvement_claimed=False)
    write_json(OUT/'report.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
