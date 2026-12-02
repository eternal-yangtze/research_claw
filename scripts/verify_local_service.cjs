/* Public connection probe once; read-only concurrent HTTP test, no research egress. */
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..'),base='http://127.0.0.1:8011';
const out=path.join(root,'local-data/acceptance');
const credentials=JSON.parse(fs.readFileSync(path.join(root,'local-data/first-login.json'),'utf8'));
async function main(){
  const response=await fetch(base+'/api/v1/auth/login',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(credentials)});
  assert.equal(response.status,200);const cookie=response.headers.get('set-cookie').split(';')[0];
  const auth={cookie};
  const samples=[];const codes={};
  for(let batch=0;batch<10;batch++)await Promise.all(Array.from({length:100},async()=>{
    const start=performance.now();const r=await fetch(base+'/api/v1/health');await r.text();
    samples.push(performance.now()-start);codes[r.status]=(codes[r.status]||0)+1;
  }));
  samples.sort((a,b)=>a-b);const percentile=p=>samples[Math.min(samples.length-1,Math.floor(p*samples.length))];
  const concurrency={clients:100,requests:samples.length,status_codes:codes,p50_ms:percentile(.5),p95_ms:percentile(.95),p99_ms:percentile(.99),scope:'100 concurrent read-only health requests per batch; not LLM or experiment throughput',passed:codes[200]===1000&&percentile(.95)<500};
  fs.writeFileSync(path.join(out,'concurrency.json'),JSON.stringify(concurrency,null,2));
  const checkdir=path.join(root,'local-data/model-checks');
  let probe;
  if(fs.existsSync(checkdir)&&fs.readdirSync(checkdir).some(n=>n.endsWith('.json'))){
    const receipts=fs.readdirSync(checkdir).filter(n=>n.endsWith('.json')).map(n=>JSON.parse(fs.readFileSync(path.join(checkdir,n),'utf8')));
    assert.ok(receipts.every(r=>r.status==='completed'),'Existing unknown operation: no automatic retry');
    probe={available:true,model:receipts.at(-1).model,reused_completed_receipt:true,new_calls:0};
  }else{
    const r=await fetch(base+'/api/v1/local/model/check',{method:'POST',headers:auth,signal:AbortSignal.timeout(65000)});
    probe=await r.json();probe.new_calls=1;assert.equal(r.status,200,JSON.stringify(probe));
  }
  const profiles=await fetch(base+'/api/v1/research-profile?project_id=a14',{headers:auth}).then(r=>r.json());assert.ok(profiles.length>=4);
  const projects=await fetch(base+'/api/v1/local/projects',{headers:auth}).then(r=>r.json());assert.equal(projects.find(p=>p.id==='a14').import.assets,872);
  const report={status:concurrency.passed&&probe.available?'passed':'failed',concurrency,model_connection:probe,restart_persisted_profiles:profiles.length,a14_import_preserved:true};
  fs.writeFileSync(path.join(out,'service-report.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report,null,2));
  if(report.status!=='passed')process.exitCode=1;
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
