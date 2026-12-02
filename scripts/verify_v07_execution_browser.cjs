/* Real completed CPU jobs in their isolated workspace; no new model calls. */
const { chromium } = require('../frontend/node_modules/playwright');
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const root=path.resolve(__dirname,'..');
const source=path.resolve(root,process.argv[2]||'.cpu-runtime/s3-live-r2');
assert.ok(source.startsWith(path.join(root,'.cpu-runtime')+path.sep));
const accepted=JSON.parse(fs.readFileSync(path.join(source,'acceptance.json'),'utf8'));
assert.equal(accepted.status,'passed');
const out=fs.mkdtempSync(path.join(root,'.cpu-runtime/s3-browser-'));
const log=fs.openSync(path.join(out,'services.log'),'w');
const env={...process.env,RESEARCHCLAW_POSTGRES_DSN:'postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',
 RESEARCHCLAW_QDRANT_URL:'http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL:'',RESEARCHCLAW_SHARED_CORPUS:'off',
 RESEARCHCLAW_WEB_PASSWORD:'s3-isolated-invite',RESEARCHCLAW_ALLOW_LEGACY_LOGIN:'0',RESEARCHCLAW_FRONTEND_ORIGINS:'http://127.0.0.1:5181'};
const backend=spawn(path.join(root,'.venv/Scripts/python.exe'),['-u','-B','scripts/serve_backend.py','--port','8021','--workspace',path.join(source,'web')],{cwd:root,env,windowsHide:true,stdio:['ignore',log,log]});
const frontend=spawn(process.execPath,['node_modules/vite/bin/vite.js','--host','127.0.0.1','--port','5181','--strictPort'],{cwd:path.join(root,'frontend'),env:{...env,RESEARCHCLAW_API_TARGET:'http://127.0.0.1:8021'},windowsHide:true,stdio:['ignore',log,log]});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function ready(url){for(let i=0;i<160;i++){try{if((await fetch(url)).ok)return;}catch{}await sleep(500);}throw Error('Service unavailable');}
(async()=>{
 let browser;const result={checks:{},model_calls:0,source};
 try{
  await ready('http://127.0.0.1:8021/api/v1/health');await ready('http://127.0.0.1:5181');
  browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
  const page=await browser.newPage({viewport:{width:1440,height:1000}});page.setDefaultTimeout(30000);
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto('http://127.0.0.1:5181');await page.fill('#user','s3_live_acceptance');await page.fill('#password','S3Personal!2026');await page.click('#login-submit');
  await page.waitForSelector('#shell:visible');
  async function openIid(){
   await page.getByRole('button',{name:'研究任务与决策',exact:true}).click();
   const row=page.locator('.task-summary').filter({has:page.getByText('S3 合成整数压缩 iid',{exact:true})});
   await row.getByRole('button',{name:'查看决策与时间线',exact:true}).click();
   await page.getByRole('heading',{name:'S3 合成整数压缩 iid',exact:true}).waitFor();
  }
  await openIid();
  assert.ok((await page.locator('#modal-body').innerText()).includes('已验证（见实验范围）'));
  const job=page.locator('details').filter({has:page.locator('summary').filter({hasText:/^作业 /})}).first();
  await job.locator('summary').click();
  await page.getByText('平均字节节省率：-115.65%',{exact:false}).waitFor();
  assert.ok((await job.innerText()).includes('假设未获支持'));result.checks.real_negative_readable=true;
  assert.ok((await job.innerText()).includes('合成整数压缩机制'));result.checks.scope_visible=true;
  const reportLink=job.getByRole('link',{name:'evaluation-report.json',exact:true});
  const downloaded=await page.request.get(new URL(await reportLink.getAttribute('href'),page.url()).href);
  assert.equal(downloaded.status(),200);assert.equal((await downloaded.json()).hypothesis_outcome,'not_supported');result.checks.raw_report_download=true;
  assert.equal(await page.getByRole('button',{name:'提交已确认的 CPU 实验…',exact:true}).count(),0);result.checks.no_accidental_paid_rerun=true;
  await page.screenshot({path:path.join(out,'negative-desktop.png'),fullPage:true});
  await page.reload();await page.waitForSelector('#shell:visible');await openIid();result.checks.job_survives_server_and_page_reload=true;
  await page.setViewportSize({width:390,height:844});
  const mobileJob=page.locator('details').filter({has:page.locator('summary').filter({hasText:/^作业 /})}).first();await mobileJob.locator('summary').click();
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=document.documentElement.clientWidth+1));
  await page.screenshot({path:path.join(out,'negative-mobile.png'),fullPage:true});result.checks.mobile_results=true;
  await page.getByRole('button',{name:'从此结果创建下一轮待确认任务',exact:true}).click();
  await page.getByRole('heading',{name:'S3 合成整数压缩 iid · 下一轮机制检验',exact:true}).waitFor();
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).waitFor();
  const tasks=await page.evaluate(()=>fetch('/api/v1/research-tasks').then(r=>r.json()));
  const next=tasks.find(t=>t.title==='S3 合成整数压缩 iid · 下一轮机制检验');
  assert.equal(next.parent_execution_id,accepted.iid.id);assert.equal(next.state,'awaiting_confirmation');
  assert.equal(next.suggested_experiment_spec.population,'runs');assert.equal(next.suggested_experiment_spec.seed,732);
  assert.equal(next.hypothesis_outcome,'not_tested');result.checks.next_iteration_requires_new_approval=true;
  assert.deepEqual(errors,[]);result.checks.no_page_errors=true;result.status='passed';
 }catch(error){result.status='failed';result.error=String(error.stack||error);process.exitCode=1;}
 finally{if(browser)await browser.close();backend.kill();frontend.kill();fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify({out,...result},null,2));}
})();
