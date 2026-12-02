"""Real no-network Docker verification with a conspicuously host-written fixture.

No model calls, credentials or private source uploads. This validates the
driver/oracle, not coding-agent delivery or completion of original A14 research.
"""
import argparse
import json
from pathlib import Path
import shutil
from researchclaw.core.artifacts import file_hash,write_json
from researchclaw.experiments.a14_evaluation import engineering,evaluate
from researchclaw.experiments.cpu_contract import A14Contract
from researchclaw.experiments.cpu_pipeline import CPUPipeline,docker_image
from prepare_v07_a14 import prepare,ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'.cpu-runtime/a14-s3-driver')
    args=parser.parse_args();output=args.output.resolve()
    if not output.is_relative_to(ROOT/'.cpu-runtime'):raise ValueError('Isolated output required')
    packet=prepare(ROOT/'.cpu-runtime/a14-s3-input/sunspots.csv',output/'inputs')
    spec=A14Contract(dataset_id=packet.manifest()['content_hash'][:32],dataset_hash=packet.manifest()['content_hash'])
    project=output/'project';project.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ROOT/'tests/fixtures/a14/compression.py',project/'compression.py')
    pipeline=CPUPipeline(output,spec.model_dump());image=docker_image()
    raw=pipeline.docker(image,dict(mode='engineering',spec=spec.model_dump()),'engineering')
    checked=engineering(raw);write_json(output/'engineering.json',checked)
    assert checked['passed'],checked
    reports={}
    for split in ('validation','test'):
        raw=pipeline.docker(image,dict(mode='experiment',samples=packet.samples(split),spec=spec.model_dump()),split)
        write_json(output/(split+'-raw.json'),raw)
        reports[split]=evaluate(spec,split,raw,packet.samples(split))
        write_json(output/(split+'-report.json'),reports[split])
        assert reports[split]['validity_status']=='verified',reports[split]
    evidence=dict(status='passed',scope='driver_oracle_fixture_acceptance_only',host_wrote_candidate=True,model_calls=0,
        coding_agent_delivery='not_tested',original_a14_research='partial',llm_review='not_run',image_id=image,
        fixture_sha256=file_hash(project/'compression.py'),dataset=packet.manifest(),reports=reports,
        scientific_claim='No new scientific claim. Negative-control certificate equivalence and exact fallback hold for this test fixture.',
        excluded=['real coding-agent delivery','full A14 matrix','LLM quality score','product V-ECR'])
    write_json(output/'driver-acceptance.json',evidence)
    print(json.dumps(dict(status=evidence['status'],scope=evidence['scope'],model_calls=0,output=str(output))))


if __name__=='__main__':main()
