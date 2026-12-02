import threading, time
import pytest
from researchclaw.inference import BackendPolicy, CircuitState, GovernedBackend, GovernedModelPort, InferenceGateway, ModelBackend, ModelStage, ServiceProfile

def policy(**changes):
    values=dict(concurrency=1,queue_capacity=1,queue_timeout_seconds=.05,failure_threshold=2,cooldown_seconds=.02); values.update(changes); return BackendPolicy(**values)

def test_profile_rejects_backend_with_explicit_degradation():
    gateway=InferenceGateway(ServiceProfile.CPU_DEFAULT,{})
    value,trace=gateway.invoke('r',ModelStage.RESEARCH_SYNTHESIS,ModelBackend.EXTERNAL_API,lambda:'x',timeout_seconds=1)
    assert value is None and trace.reason=='backend_not_enabled'
    assert trace.degradation_plan==('persist_evidence_packet','resume_when_backend_available')

def test_queue_is_bounded_and_never_replays():
    backend=GovernedBackend(ModelBackend.LOCAL_QWEN_CPU,policy(queue_capacity=0)); gate=threading.Event(); calls=[]
    thread=threading.Thread(target=lambda: backend.execute(lambda:(calls.append(1),gate.wait(.2))[0],deadline_at=time.monotonic()+1)); thread.start()
    while backend.health()['active']!=1: time.sleep(.001)
    try:
        backend.execute(lambda:calls.append(2),deadline_at=time.monotonic()+1)
        assert False
    except RuntimeError as error: assert str(error)=='queue_full'
    gate.set(); thread.join(); assert calls==[1]

def test_circuit_opens_then_one_half_open_probe_closes_it():
    backend=GovernedBackend(ModelBackend.EXTERNAL_API,policy())
    for _ in range(2):
        try: backend.execute(lambda:(_ for _ in ()).throw(ValueError('bad')),deadline_at=time.monotonic()+1)
        except ValueError: pass
    assert backend.health()['state']==CircuitState.OPEN.value
    time.sleep(.05); value,*_=backend.execute(lambda:'ok',deadline_at=time.monotonic()+1)
    assert value=='ok' and backend.health()['state']==CircuitState.CLOSED.value

def test_model_port_is_governed_and_cpu_profile_degrades_explicitly():
    class Model:
        def complete(self,*args): return 'ok'
    traces=[]; gateway=InferenceGateway(ServiceProfile.API_ENHANCED,{ModelBackend.EXTERNAL_API:GovernedBackend(ModelBackend.EXTERNAL_API,policy())})
    assert GovernedModelPort(Model(),gateway,request_id='r',trace_sink=traces.append).complete([],[],1)=='ok'
    assert traces[-1]['status']=='success'
    cpu=InferenceGateway(ServiceProfile.CPU_DEFAULT,{})
    with pytest.raises(RuntimeError,match='backend_not_enabled'):
        GovernedModelPort(Model(),cpu,request_id='r').complete([],[],1)
