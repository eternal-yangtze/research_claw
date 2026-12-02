"""Process-level P6-B CPU-profile degradation and restart recovery audit."""
from __future__ import annotations
import http.cookiejar, json, os, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'self-revisev0.6/workspace/p6b-live-degradation-r1'; PORT=18121
def client():
    jar=http.cookiejar.CookieJar(); return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
def request(opener,path,method='GET',body=None):
    data=None if body is None else json.dumps(body).encode(); req=urllib.request.Request(f'http://127.0.0.1:{PORT}{path}',data=data,method=method,headers={'Content-Type':'application/json'})
    try:
        with opener.open(req,timeout=10) as response:
            raw=response.read().decode(); return response.status,json.loads(raw) if raw and response.headers.get_content_type()=='application/json' else raw
    except urllib.error.HTTPError as error:
        raw=error.read().decode(); return error.code,json.loads(raw) if raw.startswith(('{','[')) else raw
def start():
    env=os.environ.copy(); env.update(RESEARCHCLAW_INFERENCE_PROFILE='cpu_default',RESEARCHCLAW_ALLOW_LEGACY_LOGIN='1',RESEARCHCLAW_WEB_WORKSPACE=str((OUT/'web').resolve()))
    log=(OUT/'server.log').open('ab'); process=subprocess.Popen([sys.executable,'-B','scripts/serve_backend.py','--port',str(PORT),'--workspace',str(OUT/'web')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    opener=client(); deadline=time.monotonic()+40
    while time.monotonic()<deadline:
        if process.poll() is not None: raise RuntimeError(f'backend exited: {process.returncode}')
        try:
            status,value=request(opener,'/api/v1/health')
            if status==200:return process,log,value
        except Exception: pass
        time.sleep(.2)
    process.terminate(); raise TimeoutError('backend readiness deadline')
def stop(process,log):
    process.terminate()
    try:process.wait(timeout=10)
    except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
    log.close()
def login(opener):
    status,value=request(opener,'/api/v1/auth/login','POST',{'user_id':'p6audit','password':os.environ['RESEARCHCLAW_WEB_PASSWORD']})
    if status!=200:raise RuntimeError(f'login failed: {status} {value}')
def main():
    from dotenv import load_dotenv
    OUT.mkdir(parents=True,exist_ok=True); load_dotenv(ROOT/'config/runtime/.env.web',override=False); load_dotenv(ROOT/'.env',override=False)
    process=log=None
    try:
        process,log,health1=start(); opener=client(); login(opener)
        status,created=request(opener,'/api/v1/chat','POST',{'message':'P6 CPU degradation probe','project_id':'p6audit','request_id':'p6audit-request-002'})
        if status not in (200,202):raise RuntimeError(f'chat admission failed: {status} {created}')
        run_id=created['run_id']; deadline=time.monotonic()+30; run=None
        while time.monotonic()<deadline:
            code,run=request(opener,'/api/v1/runs/'+run_id)
            if code==200 and run['status']!='running':break
            time.sleep(.2)
        if not run or run['status']=='running':raise TimeoutError('degraded run did not settle')
        _,events=request(opener,'/api/v1/runs/'+run_id+'/events'); stop(process,log); process=log=None
        process,log,health2=start(); recovered=client(); login(recovered); code,reloaded=request(recovered,'/api/v1/runs/'+run_id)
        private_log=(OUT/'server.log').read_text(encoding='utf8',errors='replace')
        external=health1.get('model_backends',{}).get('external_api',{})
        payload={'health_before':health1,'admission':created,'settled_run':run,'events':events,'health_after_restart':health2,'reload_status':code,'reloaded_run':reloaded,
            'audit':{'cpu_profile_visible':health1.get('inference_profile')=='cpu_default','run_settled':run['status']!='running','explicit_backend_degradation':'backend_not_enabled' in private_log and 'persist_evidence_packet,resume_when_backend_available' in private_log,'restart_reloaded':code==200 and reloaded['status']==run['status'],'external_backend_disabled_by_profile':external.get('enabled_by_profile') is False,'public_error_redacted':'backend_not_enabled' not in json.dumps(run,ensure_ascii=False) and 'backend_not_enabled' not in str(events)}}
        (OUT/'results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf8'); print(json.dumps({'run':run,'audit':payload['audit']},ensure_ascii=False))
        if not all(payload['audit'].values()):raise RuntimeError('P6-B audit failed')
    finally:
        if process is not None:stop(process,log)
if __name__=='__main__':main()
