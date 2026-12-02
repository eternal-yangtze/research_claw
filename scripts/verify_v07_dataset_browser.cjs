/* Read actual real-data results and exercise G3 dataset selection, without paid calls. */
const {chromium}=require('../frontend/node_modules/playwright');
const {spawn}=require('node:child_process');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..'),source=path.resolve(root,process.argv[2]||'.cpu-runtime/s32-live-final');
assert.ok(source.startsWith(path.join(root,'.cpu-runtime')+path.sep));
const accepted=JSON.parse(fs.readFileSync(path.join(source,'acceptance.json'),'utf8'));assert.equal(accepted.status,'passed');
const out=fs.mkdtempSync(path.join(root,'.cpu-runtime/s32-browser-')),log=fs.openSync(path.join(out,'services.log'),'w');
const env={...process.env,RESEARCHCLAW_POSTGRES_DSN:'postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',RESEARCHCLAW_QDRANT_URL:'http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL:'',RESEARCHCLAW_SHARED_CORPUS:'off',RESEARCHCLAW_WEB_PASSWORD:'s32-isolated',RESEARCHCLAW_FRONTEND_ORIGINS:'http://127.0.0.1:5181'};
const backend=spawn(path.join(root,'.venv/Scripts/python.exe'),['-u','-B','scripts/serve_backend.py','--port','8021','--workspace',path.join(source,'web')],{cwd:root,env,windowsHide:true,stdio:['ignore',log,log]});
const frontend=spawn(process.execPath,['node_modules/vite/bin/vite.js','--host','127.0.0.1','--port','5181','--strictPort'],{cwd:path.join(root,'frontend'),env:{...env,RESEARCHCLAW_API_TARGET:'http://127.0.0.1:8021'},windowsHide:true,stdio:['ignore',log,log]});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function ready(url){for(let i=0;i<160;i++){try{if((await fetch(url)).ok)return;}catch{}await sleep(500);}throw Error('Service unavailable');}
(async()=>{let browser,page;const result={checks:{},model_calls:0,source};try{
 await ready('http://127.0.0.1:8021/api/v1/health');await ready('http://127.0.0.1:5181');
 browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 page=await browser.newPage({viewport:{width:1440,height:1000}});page.setDefaultTimeout(30000);const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('http://127.0.0.1:5181');await page.fill('#user','s32_acceptance');await page.fill('#password','S32Personal!2026');await page.click('#login-submit');await page.waitForSelector('#shell:visible');
 async function open(){await page.getByRole('button',{name:'研究任务与决策',exact:true}).click();const row=page.locator('.task-summary').filter({has:page.getByText('S3.2a UCI digits compression',{exact:true})});await row.getByRole('button',{name:'查看决策与时间线',exact:true}).click();await page.getByRole('heading',{name:'S3.2a UCI digits compression',exact:true}).waitFor();}
 await open();const job=page.locator('details').filter({has:page.locator('summary').filter({hasText:/^作业 /})}).first();await job.locator('summary').click();
 assert.ok((await job.innerText()).includes('冻结真实整数数据版本'));assert.ok((await job.innerText()).includes('假设未获支持'));result.checks.real_scope_and_negative_visible=true;
 const link=job.getByRole('link',{name:'dataset-manifest.json',exact:true});const response=await page.request.get(new URL(await link.getAttribute('href'),page.url()).href);assert.equal(response.status(),200);assert.deepEqual((await response.json()).counts,{train:64,validation:64,test:64});result.checks.manifest_download=true;
 assert.equal(await page.getByRole('button',{name:'提交已确认的 CPU 实验…',exact:true}).count(),0);result.checks.no_paid_rerun=true;
 await page.screenshot({path:path.join(out,'dataset-desktop.png'),fullPage:true});
 await page.reload();await page.waitForSelector('#shell:visible');await open();result.checks.reload_preserves_real_job=true;
 await page.locator('details').filter({has:page.locator('summary').filter({hasText:/^G3 ·/})}).locator('summary').first().click();
 await page.getByRole('button',{name:'填写/修订 G3',exact:true}).click();await page.waitForSelector('#cpu-contract');assert.equal(await page.locator('#cpu-contract').inputValue(),'dataset:'+accepted.dataset.id);
 assert.ok((await page.locator('#modal-body').innerText()).includes('10.24432/C50P49'));result.checks.selected_dataset_provenance_visible=true;
 await page.getByRole('button',{name:'准备内置 UCI digits 真实整数数据',exact:true}).click();await page.waitForTimeout(1200);assert.equal(await page.locator('#cpu-contract').inputValue(),'dataset:'+accepted.dataset.id);result.checks.builtin_idempotent=true;
 await page.locator('#cpu-contract').selectOption('a14:'+accepted.dataset.id);assert.ok((await page.locator('#modal-body').innerText()).includes('非逐点')||(await page.locator('#modal-body').innerText()).includes('不是逐点'));result.checks.a14_bounded_protocol_explained=true;
 await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=document.documentElement.clientWidth+1));await page.screenshot({path:path.join(out,'dataset-mobile.png'),fullPage:true});result.checks.mobile_editor=true;
 assert.deepEqual(errors,[]);result.checks.no_page_errors=true;result.status='passed';
 }catch(error){result.status='failed';result.error=String(error.stack||error);if(page){result.modal=await page.locator('#modal-body').innerText().catch(()=>null);await page.screenshot({path:path.join(out,'failure.png'),fullPage:true}).catch(()=>{});}process.exitCode=1;}finally{if(browser)await browser.close();backend.kill();frontend.kill();fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify({out,...result},null,2));}})();
