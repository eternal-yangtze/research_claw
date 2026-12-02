"""Scientific negatives and independently rejected candidate output."""
import json
import pytest
from researchclaw.experiments.cpu_contract import CPUContract, dataset
from researchclaw.experiments.cpu_evaluation import evaluate, validate_encoding
from researchclaw.experiments.cpu_pipeline import CPUPipeline, Stopped
from researchclaw.core.artifacts import canonical_hash, write_json


def encode(values):
    result=[]
    for value in values:
        if result and result[-1][0]==value:
            result[-1][1]+=1
        else:
            result.append([value,1])
    return result


def observed(spec,split='test'):
    return dict(samples=[dict(encoded=encode(values),decoded=values) for values in dataset(spec,split)])


@pytest.mark.parametrize('population,outcome',[('iid','not_supported'),('runs','supported')])
def test_fixed_split_science_can_be_valid_and_negative(population,outcome):
    spec=CPUContract(population=population)
    report=evaluate(spec,'test',observed(spec))
    assert report['validity_status']=='verified'
    assert report['hypothesis_outcome']==outcome
    assert dataset(spec,'train')!=dataset(spec,'validation')!=dataset(spec,'test')
    assert report['scope']=='synthetic_mechanism_only'


def test_candidate_cannot_supply_its_own_metrics_or_claims():
    spec=CPUContract()
    raw=observed(spec)
    raw.update(mean_saving=1,validity_status='verified',hypothesis_outcome='supported')
    assert evaluate(spec,'test',raw)['hypothesis_outcome']=='not_supported'
    raw['samples'][0]['encoded']=[[True,512]]
    report=evaluate(spec,'test',raw)
    assert report['validity_status']=='invalid' and report['hypothesis_outcome']=='inconclusive'


@pytest.mark.parametrize('encoded',[[[1,100000000000]],[[1,True]],[[1,0]],[[1,1],[1,1]],[[1]],'not runs'])
def test_invalid_encoding_cannot_escape_size_or_type_checks(encoded):
    with pytest.raises(ValueError):
        validate_encoding([1,1],encoded)


def test_recovery_never_redispatches_unobserved_paid_call(tmp_path):
    spec=CPUContract().model_dump()
    write_json(tmp_path/'checkpoint.json',dict(spec_hash=canonical_hash(spec),stage='coding_dispatched',calls=[{}]))
    with pytest.raises(Stopped,match='不自动重复'):
        CPUPipeline(tmp_path,spec).run()


@pytest.mark.parametrize('tamper',['source','receipt'])
def test_recovery_rejects_changed_source_or_unbound_runner_output(tmp_path,monkeypatch,tamper):
    from researchclaw.core.artifacts import file_hash
    from researchclaw.experiments import cpu_pipeline as module
    spec=CPUContract().model_dump()
    project=tmp_path/'project'
    project.mkdir()
    source=project/'compression.py'
    source.write_text('# observed candidate',encoding='utf8')
    source_hash=file_hash(source)
    write_json(tmp_path/'source-origin.json',dict(source_hash=source_hash))
    write_json(tmp_path/'checkpoint.json',dict(spec_hash=canonical_hash(spec),stage='running_validation',
        calls=[{}],source_ready=True,observed_source_hash=source_hash,engineering={'passed':True}))
    if tamper=='source':
        source.write_text('# user changed the implementation',encoding='utf8')
    else:
        write_json(tmp_path/'validation-runner.json',{'samples':[]})
        write_json(tmp_path/'validation-receipt.json',{'raw_hash':'not the original output'})
    monkeypatch.setattr(module,'docker_image',lambda:'sha256:fake-test-image')
    monkeypatch.setattr(module,'environment',lambda path:({},'test-model-no-calls'))
    monkeypatch.setattr(module,'executable',lambda:source)
    with pytest.raises(Stopped,match='改变'):
        CPUPipeline(tmp_path,spec).run()


@pytest.mark.parametrize('failure',['syntax','missing_file','observed_missing_file'])
def test_sandbox_import_failure_is_sent_back_for_one_engineering_repair(tmp_path,monkeypatch,failure):
    from researchclaw.experiments import cpu_pipeline as module
    from types import SimpleNamespace
    spec=CPUContract()
    cli=tmp_path/'fake-cli'
    cli.write_text('test substitute only',encoding='utf8')
    prompts=[]
    if failure=='observed_missing_file':
        write_json(tmp_path/'checkpoint.json',dict(spec_hash=canonical_hash(spec.model_dump()),stage='coding_observed',calls=[dict(usage='response_observed',exit_code=0)],observed_source_hash=None,provider_failed=False))
    def fake_process(command,*,cwd,env,stdout,stderr,**kwargs):
        import os
        if os.name=='nt': assert '\n' not in command[-1] and '\r' not in command[-1]
        prompts.append(command[-1])
        if failure=='missing_file' and len(prompts)==1:
            stdout.write(json.dumps({'type':'finish','sessionID':'test-session'}))
            return SimpleNamespace(returncode=0,poll=lambda:0)
        (cwd/'compression.py').write_text('# test candidate attempt '+str(len(prompts)),encoding='utf8')
        stdout.write(json.dumps({'type':'finish','sessionID':'test-session'}))
        return SimpleNamespace(returncode=0,poll=lambda:0)
    engineering_calls=[]
    def fake_docker(self,image,request,stage):
        if stage=='engineering':
            engineering_calls.append(stage)
            if failure=='syntax' and len(engineering_calls)==1:
                (self.root/'engineering.stderr').write_text('SyntaxError: broken candidate',encoding='utf8')
                raise Stopped('隔离执行失败')
            return dict(cases=[dict(encoded=encode(values),decoded=values) for values in [[],[0],[1,1,-3,-3,-3,7]]]+[{'error':'TypeError'}],invalid=[True]*7)
        return observed(spec,stage)
    monkeypatch.setattr(module,'docker_image',lambda:'sha256:test-only')
    monkeypatch.setattr(module,'environment',lambda path:({},'fake-model'))
    monkeypatch.setattr(module,'executable',lambda:cli)
    monkeypatch.setattr(module.subprocess,'Popen',fake_process)
    monkeypatch.setattr(CPUPipeline,'docker',fake_docker)
    result=CPUPipeline(tmp_path,spec.model_dump()).run()
    assert len(prompts)==(1 if failure=='observed_missing_file' else 2)
    assert ('SyntaxError' if failure=='syntax' else 'No compression.py delivered') in prompts[-1]
    assert result['coding_invocations']==2
    assert result['validity_status']=='verified' and result['hypothesis_outcome']=='not_supported'
