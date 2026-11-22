"""Run deterministic P5 concurrency and failure-injection evidence."""
from __future__ import annotations
import json, threading, time
from datetime import datetime, timezone
from pathlib import Path
from researchclaw.inference import BackendPolicy, GovernedBackend, InferenceGateway, ModelBackend, ModelStage, ServiceProfile
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'self-revisev0.6/workspace/p5-service-governance-r1/results.json'
def main():
    cpu=GovernedBackend(ModelBackend.LOCAL_QWEN_CPU,BackendPolicy(1,2,.05,2,.05)); api=GovernedBackend(ModelBackend.EXTERNAL_API,BackendPolicy(2,2,.05,2,.05)); gateway=InferenceGateway(ServiceProfile.API_ENHANCED,{ModelBackend.LOCAL_QWEN_CPU:cpu,ModelBackend.EXTERNAL_API:api})
    traces=[]; lock=threading.Lock(); barrier=threading.Barrier(6); calls=[]
    def request(i):
        barrier.wait(); value,trace=gateway.invoke(f'load-{i}',ModelStage.QUERY_PLAN,ModelBackend.LOCAL_QWEN_CPU,lambda:(calls.append(i),time.sleep(.025),'ok')[2],timeout_seconds=.2)
        with lock: traces.append(trace.to_dict())
    threads=[threading.Thread(target=request,args=(i,)) for i in range(6)]
    for t in threads:t.start()
    for t in threads:t.join()
    overload={'requests':6,'executed_calls':len(calls),'success':sum(t['status']=='success' for t in traces),'degraded':sum(t['status']=='degraded' for t in traces),'reasons':sorted(t['reason'] for t in traces),'health':cpu.health()}
    failures=[]
    for i in range(2):
        _,trace=gateway.invoke(f'api-fail-{i}',ModelStage.RESEARCH_SYNTHESIS,ModelBackend.EXTERNAL_API,lambda:(_ for _ in ()).throw(RuntimeError('provider_down')),timeout_seconds=.2); failures.append(trace.to_dict())
    _,open_trace=gateway.invoke('api-open',ModelStage.RESEARCH_SYNTHESIS,ModelBackend.EXTERNAL_API,lambda:'must-not-run',timeout_seconds=.2)
    time.sleep(.06); value,recovery=gateway.invoke('api-probe',ModelStage.RESEARCH_SYNTHESIS,ModelBackend.EXTERNAL_API,lambda:'recovered',timeout_seconds=.2)
    offline=InferenceGateway(ServiceProfile.OFFLINE_DEGRADED,{ModelBackend.LOCAL_QWEN_CPU:cpu}); _,disabled=offline.invoke('offline-api',ModelStage.SHORT_ANSWER,ModelBackend.EXTERNAL_API,lambda:'must-not-run',timeout_seconds=.2)
    payload={'schema_version':1,'created_at':datetime.now(timezone.utc).isoformat(),'overload':overload,'traces':traces,'circuit':{'failures':failures,'open_rejection':open_trace.to_dict(),'recovery':recovery.to_dict(),'recovery_value':value,'health':api.health()},'profile_degradation':disabled.to_dict()}
    payload['audit']={'bounded':overload['executed_calls']<=3 and overload['degraded']>=3,'no_replay':all(not t['replayed'] for t in traces+failures+[open_trace.to_dict(),recovery.to_dict()]),'circuit_rejected':open_trace.reason=='circuit_open','half_open_recovered':value=='recovered' and api.health()['state']=='closed','offline_api_disabled':disabled.reason=='backend_not_enabled','structured_short_answer_degradation':disabled.degradation_plan==('return_evidence_packet','mark_generation_unavailable')}
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf8'); print(json.dumps({'overload':overload,'audit':payload['audit']}))
    if not all(payload['audit'].values()): raise RuntimeError('P5 governance audit failed')
if __name__=='__main__':main()
