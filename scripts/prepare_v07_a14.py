"""Prepare reviewable A14 public-data inputs locally; never calls any model.

The private-source manifest contains hashes only and stays local. Prepared
model input contains public protocol/data metadata only. No model invocation,
API key access, private document upload or chat workflow is performed here.
"""
import argparse
import csv
from decimal import Decimal
from pathlib import Path
from researchclaw.core.artifacts import file_hash,write_json,canonical_hash
from researchclaw.experiments.integer_data import IntegerPacket
from researchclaw.experiments.cpu_contract import A14Contract
from researchclaw.experiments.a14_evaluation import CODING_PROMPT

ROOT=Path(__file__).resolve().parents[1]


def prepare(source,output):
    with source.open(encoding='utf8') as stream:rows=list(csv.DictReader(stream))
    if len(rows)!=309 or rows[0]['YEAR']!='1700' or rows[-1]['YEAR']!='2008':
        raise ValueError('Expected frozen annual 1700–2008 sunspots source')
    splits={}
    for index,name in enumerate(('train','validation','test')):
        part=rows[index*100:(index+1)*100] if index<2 else rows[200:]
        middle=len(part)//2
        splits[name]=[dict(id=f"sunspots-{chunk[0]['YEAR']}-{chunk[-1]['YEAR']}",
            values=[int(Decimal(row['SUNACTIVITY'])*10) for row in chunk]) for chunk in (part[:middle],part[middle:])]
    packet=IntegerPacket.model_validate(dict(provenance=dict(
        source='https://raw.githubusercontent.com/statsmodels/statsmodels/main/statsmodels/datasets/sunspots/sunspots.csv',
        license='statsmodels BSD-3-Clause distribution; retain upstream annual observation attribution; declaration, not independent legal review',
        citation='Annual sunspot activity 1700–2008, statsmodels sunspots dataset, SHA256 '+file_hash(source),
        transformation='First 100/next 100/remaining 109 chronological years; two contiguous records per split. Activity x10 using Decimal. No shuffle/interpolation or official forecasting split claim.',
        declaration='Public series; bounded static L2 constant-block certificate audit. One dataset, warm memory, logical reads. Not the full pointwise-epsilon PLA/NeaTS/Plato experiment.'),splits=splits))
    write_json(output/'dataset-packet.json',packet.model_dump())
    write_json(output/'dataset-manifest.json',packet.manifest())
    contract=A14Contract(dataset_id=canonical_hash(packet.model_dump())[:32],dataset_hash=packet.manifest()['content_hash'])
    write_json(output/'proposed-contract.json',dict(**contract.model_dump(),note='dataset_id is an offline placeholder; import packet through dataset API before G3 confirmation'))
    write_json(output/'public-coding-request.json',dict(prompt=CODING_PROMPT,public_dataset=packet.manifest(),protocol=contract.model_dump(),
        private_materials_included=False,token_cap=None,status='prepared_not_dispatched'))
    write_json(output/'public-evaluation-protocol.json',dict(status='prepared_not_dispatched',input_allowlist=['public dataset citation and hashes','public numerical protocol','measured aggregate query P50/P95','logical read/decode counters','independent correctness verdict'],
        excluded=['private source names/text','chat history','user/task IDs','credentials','candidate code and raw logs'],
        rubric=dict(anchors={'0':'unsupported/incorrect','1':'major gaps','2':'usable with material limits','3':'good within declared scope','4':'complete traceable bounded support'},
            dimensions=['evidence_support','correctness','falsifiability','resource_feasibility','distinction_clarity','scope_honesty']),
        hard_gates='LLM silver cannot override independent evaluation; never a novelty probability',
        original_goal_gate_status='partial: missing full epsilon/PLA/NeaTS/Plato/physical-I/O/cold-cache matrix',
        publication_claim=False,five_task_release_set_complete=False))
    paths=sorted((ROOT/'self-revisev0.6/inputs/A14_Joint').glob('*'))
    write_json(output/'local-private-source-hashes.json',[dict(filename=path.name,sha256=file_hash(path)) for path in paths if path.is_file()])
    write_json(output/'readiness.json',dict(status='ready_for_authorized_model_run',dataset_validated=True,private_sources_local_only=True,
        model_calls=0,scientific_result='not_tested',llm_review='not_run',original_delivery='partial',
        v_ecr=None,reason='No accepted real A14 coding/runner task in this continuation; do not invent a completed denominator or scientific result.'))
    return packet


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'.cpu-runtime/a14-s3-input/sunspots.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'.cpu-runtime/a14-s3-prepared')
    args=parser.parse_args();output=args.output.resolve()
    if not output.is_relative_to(ROOT/'.cpu-runtime'):raise ValueError('Use isolated .cpu-runtime output')
    prepared=prepare(args.data,output)
    print(dict(output=str(output),counts=prepared.manifest()['counts'],model_calls=0))
