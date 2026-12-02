"""Versioned real-data boundaries, independent of a model or database."""
import copy
import pytest
from pydantic import ValidationError
from researchclaw.experiments.integer_data import IntegerPacket,digits_packet
from researchclaw.experiments.cpu_contract import DatasetCPUContract,CPUContract,parse_contract
from researchclaw.experiments.cpu_evaluation import evaluate
from researchclaw.experiments.cpu_pipeline import CPUPipeline,Stopped
from researchclaw.core.artifacts import write_json,canonical_hash
from .test_cpu_evaluation import encode


def packet():
    return dict(provenance=dict(source='local:test',license='CC0',citation='test fixture',transformation='none',declaration='test only'),
        splits={name:[dict(id=f'{name}-{i}',values=[offset+i]*8) for i in range(2)] for name,offset in [('train',0),('validation',10),('test',20)]})


@pytest.mark.parametrize('bad',[True,1.2,'1',2**31])
def test_invalid_integer_cannot_silently_change_data(bad):
    raw=packet();raw['splits']['test'][0]['values'][0]=bad
    with pytest.raises(ValidationError):IntegerPacket.model_validate(raw)


@pytest.mark.parametrize('case',['content','id','missing','blank'])
def test_split_leakage_and_missing_provenance_rejected(case):
    raw=packet()
    if case=='content':raw['splits']['test'][0]['values']=raw['splits']['train'][0]['values']
    if case=='id':raw['splits']['test'][0]['id']=raw['splits']['train'][0]['id']
    if case=='missing':del raw['splits']['train']
    if case=='blank':raw['provenance']['source']=' '*8
    with pytest.raises(ValidationError):IntegerPacket.model_validate(raw)


def test_version_covers_provenance_values_and_split_membership():
    original=packet();digest=IntegerPacket.model_validate(original).manifest()['content_hash']
    for case in ('provenance','values','split'):
        raw=copy.deepcopy(original)
        if case=='provenance':raw['provenance']['citation']='changed citation'
        if case=='values':raw['splits']['test'][0]['values'][0]=99
        if case=='split':raw['splits']['train'],raw['splits']['test']=raw['splits']['test'],raw['splits']['train']
        assert IntegerPacket.model_validate(raw).manifest()['content_hash']!=digest
    assert parse_contract(CPUContract().model_dump()).model_dump()==CPUContract().model_dump()


def test_real_digits_reproducible_and_independently_measured():
    data=digits_packet()
    assert data.manifest()==digits_packet().manifest()
    assert data.manifest()['counts']==dict(train=64,validation=64,test=64)
    spec=DatasetCPUContract(dataset_id='a'*32,dataset_hash=data.manifest()['content_hash'])
    samples=data.samples('test')
    report=evaluate(spec,'test',dict(samples=[dict(encoded=encode(v),decoded=v) for v in samples]),samples=samples)
    assert report['validity_status']=='verified'
    assert report['hypothesis_outcome']=='not_supported'
    assert report['scope']=='versioned_integer_dataset_only'


def test_changed_dataset_blocks_even_completed_cache(tmp_path):
    data=IntegerPacket.model_validate(packet())
    spec=DatasetCPUContract(dataset_id='a'*32,dataset_hash=data.manifest()['content_hash']).model_dump()
    write_json(tmp_path/'checkpoint.json',dict(spec_hash=canonical_hash(spec),stage='completed'))
    raw=packet();raw['splits']['test'][0]['values'][0]=99
    write_json(tmp_path/'dataset-packet.json',raw)
    with pytest.raises(Stopped,match='数据版本'):CPUPipeline(tmp_path,spec).run()
