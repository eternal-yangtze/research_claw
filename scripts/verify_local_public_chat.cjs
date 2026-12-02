/* One bounded real chat on PUBLIC Plato evidence, in default project, no A14 inputs. */
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..'),base='http://127.0.0.1:8011/api/v1';
const out=path.join(root,'local-data/acceptance/public-chat.json');
const credentials=JSON.parse(fs.readFileSync(path.join(root,'local-data/first-login.json'),'utf8'));
async function main(){
  const auth=await fetch(base+'/auth/login',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(credentials)});
  assert.equal(auth.status,200);const cookie=auth.headers.get('set-cookie').split(';')[0];
  const headers={'content-type':'application/json',cookie};
  let record=fs.existsSync(out)?JSON.parse(fs.readFileSync(out,'utf8')):null;
  if(record&&!record.run_id)throw Error('Prior dispatch has unknown outcome; refusing replay');
  if(!record){
    record={status:'dispatching',project_id:'default',request_id:'public_plato_web_acceptance_01',
      message:'只根据公共论文库中的 Plato，简短解释其查询误差保证适用于什么，给出一条原文引用。不要使用任何私有材料，不下载、不执行实验。',
      privacy:'public paper question, default project without imported private A14 context; one bounded agent run'};
    fs.writeFileSync(out,JSON.stringify(record,null,2));
    const r=await fetch(base+'/chat',{method:'POST',headers,body:JSON.stringify({project_id:'default',request_id:record.request_id,message:record.message})});
    assert.equal(r.status,202,await r.clone().text());Object.assign(record,await r.json());
    fs.writeFileSync(out,JSON.stringify(record,null,2));
  }
  console.log('Inspecting one admitted public-paper run: '+record.run_id);
  const started=Date.now();let previous='';
  while(Date.now()-started<270000){
    const r=await fetch(base+'/runs/'+record.run_id,{headers});assert.equal(r.status,200);const run=await r.json();
    if(run.status!==previous){console.log('Run status: '+run.status);previous=run.status;}
    if(run.status!=='running'){
      record.result=run;
      const sources=await fetch(base+'/runs/'+record.run_id+'/sources?project_id=default',{headers});
      record.sources=sources.ok?await sources.json():{status:sources.status};
      record.status=run.status==='completed'?'passed':'failed';fs.writeFileSync(out,JSON.stringify(record,null,2));
      console.log(JSON.stringify({status:record.status,run_id:record.run_id,answer:run.answer,sources:record.sources},null,2));
      assert.equal(record.status,'passed');return;
    }
    await new Promise(r=>setTimeout(r,1500));
  }
  await fetch(base+'/runs/'+record.run_id+'/cancel',{method:'POST',headers});
  record.status='timeout_cancellation_requested';fs.writeFileSync(out,JSON.stringify(record,null,2));throw Error('Bounded verification time expired; cancellation requested, no replay');
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
