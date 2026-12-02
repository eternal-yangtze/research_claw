/* Read the real A14 result in desktop/mobile UI. No model calls. */
const {chromium}=require('../frontend/node_modules/playwright');
const {spawn}=require('node:child_process');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..'),source=path.resolve(root,process.argv[2]||'.cpu-runtime/a14-s3-live-authorized-r3');
assert.ok(source.startsWith(path.join(root,'.cpu-runtime')+path.sep));
const accepted=JSON.parse(fs.readFileSync(path.join(source,'acceptance.json'),'utf8'));assert.equal(accepted.status,'passed');
const out=fs.mkdtempSync(path.join(root,'.cpu-runtime/a14-browser-')),log=fs.openSync(path.join(out,'services.log'),'w');
const env={...process.env,RESEARCHCLAW_POSTGRES_DSN:'postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',RESEARCHCLAW_QDRANT_URL:'http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL:'',RESEARCHCLAW_SHARED_CORPUS:'off',RESEARCHCLAW_WEB_PASSWORD:'a14-public-only',RESEARCHCLAW_ALLOW_LEGACY_LOGIN:'0',RESEARCHCLAW_FRONTEND_ORIGINS:'http://127.0.0.1:5181'};
const backend=spawn(path.join(root,'.venv/Scripts/python.exe'),['-u','-B','scripts/serve_backend.py','--port','8021','--workspace',path.join(source,'web')],{cwd:root,env,windowsHide:true,stdio:['ignore',log,log]});
const frontend=spawn(process.execPath,['node_modules/vite/bin/vite.js','--host','127.0.0.1','--port','5181','--strictPort'],{cwd:path.join(root,'frontend'),env:{...env,RESEARCHCLAW_API_TARGET:'http://127.0.0.1:8021'},windowsHide:true,stdio:['ignore',log,log]});
const delay=ms=>new Promise(r=>setTimeout(r,ms));
async function ready(url){for(let i=0;i<160;i++){try{if((await fetch(url)).ok)return;}catch{}await delay(500);}throw Error('Service unavailable');}
(async()=>{
 let browser,page;const result={source,checks:{},model_calls:0};
 try{
  await ready('http://127.0.0.1:8021/api/v1/health');await ready('http://127.0.0.1:5181');
  browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
  page=await browser.newPage({viewport:{width:1440,height:1000}});page.setDefaultTimeout(30000);
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto('http://127.0.0.1:5181');await page.fill('#user','a14_public_acceptance');await page.fill('#password','A14Public!2026');await page.click('#login-submit');await page.waitForSelector('#shell:visible');
  async function open(){
   await page.getByRole('button',{name:'研究任务与决策',exact:true}).click();
   const tasks=await page.evaluate(()=>fetch('/api/v1/research-tasks?project_id=default').then(r=>r.json()));
   const index=tasks.findIndex(task=>task.id===accepted.task_id);assert.ok(index>=0);
   await page.locator('.task-summary').nth(index).getByRole('button',{name:'查看决策与时间线',exact:true}).click();
   await page.getByRole('heading',{name:'A14 public bounded static P0 audit',exact:true}).waitFor();
  }
  await open();
  const job=page.locator('details').filter({has:page.locator('summary').filter({hasText:/^作业 /})}).first();await job.locator('summary').click();
  const text=await job.innerText();assert.ok(text.includes('假设未获支持'));assert.ok(text.includes('A14'));result.checks.verified_negative_and_scope_visible=true;
  const link=job.getByRole('link',{name:'evaluation-report.json',exact:true});const response=await page.request.get(new URL(await link.getAttribute('href'),page.url()).href);
  assert.equal(response.status(),200);const report=await response.json();assert.equal(report.validity_status,'verified');assert.equal(report.scope,'a14_bounded_static_p0_only');assert.equal(report.hypothesis_outcome,'not_supported');result.checks.report_download=true;
  assert.equal(await page.getByRole('button',{name:'提交已确认的 CPU 实验…',exact:true}).count(),0);result.checks.no_paid_rerun_button=true;
  await page.screenshot({path:path.join(out,'a14-desktop.png'),fullPage:true});
  await page.reload();await page.waitForSelector('#shell:visible');await open();result.checks.restart_and_reload=true;
  await page.setViewportSize({width:390,height:844});const mobile=page.locator('details').filter({has:page.locator('summary').filter({hasText:/^作业 /})}).first();await mobile.locator('summary').click();
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=document.documentElement.clientWidth+1));await page.screenshot({path:path.join(out,'a14-mobile.png'),fullPage:true});result.checks.mobile=true;
  assert.deepEqual(errors,[]);result.checks.no_page_errors=true;result.status='passed';
 }catch(error){result.status='failed';result.error=String(error.stack||error);process.exitCode=1;if(page){await page.screenshot({path:path.join(out,'failure.png'),fullPage:true}).catch(()=>{});fs.writeFileSync(path.join(out,'failure.html'),await page.content());}}
 finally{if(browser)await browser.close();for(const service of [backend,frontend]){if(process.platform==='win32')spawn('taskkill',['/pid',String(service.pid),'/T','/F'],{windowsHide:true,stdio:'ignore'});else service.kill();}fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify({out,...result},null,2));}
})();
