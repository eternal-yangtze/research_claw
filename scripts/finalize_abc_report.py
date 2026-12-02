"""Offline reporting repair: recover one JSON object after a model preamble.

Original frozen reporting source and all paid receipts remain immutable.
No model calls or experimental reruns occur here.
"""
import json
import run_abc_research as run
import report_abc_research as report
from researchclaw.core.artifacts import write_json, file_hash


def recover_object(text):
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        offset = text.find('{')
        if offset < 0:
            raise ValueError('No JSON object')
        # A single object and no trailing prose; do not search alternate scores.
        value, end = json.JSONDecoder().raw_decode(text[offset:])
        if not isinstance(value, dict) or text[offset + end:].strip():
            raise ValueError('Ambiguous JSON or trailing material')
        return value


def main():
    stage = run.read(run.OUT / 'finish-stage.json')
    if stage['stage'] != 'complete':
        raise ValueError('Frozen execution must finish first')
    audit = []
    for path in sorted((run.OUT / 'blind-judgments').glob('*/receipt.json')):
        text = run.read(path)['result']['text']
        recovered = recover_object(text)
        try:
            json.loads(text.strip())
            strict = True
        except json.JSONDecodeError:
            strict = False
        if set(recovered) != {'scores', 'fatal_flags', 'rationale'}:
            raise ValueError(f'Unexpected judgment fields: {path}')
        if not isinstance(recovered['fatal_flags'], list) or not all(isinstance(x, str) for x in recovered['fatal_flags']):
            raise ValueError('Invalid flags')
        if not isinstance(recovered['rationale'], str):
            raise ValueError('Invalid rationale')
        audit.append(dict(id=path.parent.name, strict_json=strict,
                          recovered_without_model_call=not strict,
                          receipt_sha256=file_hash(path)))
    destination = report.DELIVERY
    write_json(destination / 'blind-format-audit.json', dict(
        judgments=audit, strict_valid=sum(r['strict_json'] for r in audit),
        preamble_recovered=sum(not r['strict_json'] for r in audit),
        raw_receipts_modified=False, additional_paid_calls=0,
        repair_source_sha256=file_hash(__file__),
        explanation='One complete JSON object recovered after leading prose; unchanged scores; frozen strict reporter retained.'))
    # All production review and planner outputs already passed their original
    # strict validator during execution. Compatibility applies only offline.
    run.parse_object = recover_object
    report.main()


if __name__ == '__main__':
    main()
