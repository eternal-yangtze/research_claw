/* Isolated S2.1 UI acceptance. No model calls, no production workspace. */
const { chromium } = require('../frontend/node_modules/playwright');
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '..');
const out = fs.mkdtempSync(path.join(root, '.cpu-runtime/s21-browser-'));
const log = fs.openSync(path.join(out, 'services.log'), 'w');
const env = { ...process.env, RESEARCHCLAW_POSTGRES_DSN: 'postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',
  RESEARCHCLAW_QDRANT_URL: 'http://127.0.0.1:58333', RESEARCHCLAW_REDIS_URL: '', RESEARCHCLAW_SHARED_CORPUS: 'off',
  RESEARCHCLAW_RETRIEVAL_BACKEND: 'hashing', RESEARCHCLAW_WEB_PASSWORD: 's21-isolated-invite',
  RESEARCHCLAW_ALLOW_LEGACY_LOGIN: '0', RESEARCHCLAW_FRONTEND_ORIGINS: 'http://127.0.0.1:5179' };
const backend = spawn(path.join(root, '.venv/Scripts/python.exe'), ['-u','-B','scripts/serve_backend.py','--port','8019','--workspace',path.join(out,'web')], {cwd:root,env,windowsHide:true,stdio:['ignore',log,log]});
const frontend = spawn(process.execPath, ['node_modules/vite/bin/vite.js','--host','127.0.0.1','--port','5179','--strictPort'], {cwd:path.join(root,'frontend'),env:{...env,RESEARCHCLAW_API_TARGET:'http://127.0.0.1:8019'},windowsHide:true,stdio:['ignore',log,log]});
const sleep = ms => new Promise(resolve => setTimeout(resolve,ms));
async function ready(url) { for(let i=0;i<160;i++) { try { if((await fetch(url)).ok)return; }catch{} await sleep(500); } throw Error('Service unavailable: '+url); }
(async()=>{
 let browser; const result={checks:{},model_calls:0};
 try {
  await ready('http://127.0.0.1:8019/api/v1/health'); await ready('http://127.0.0.1:5179');
  browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
  const page=await browser.newPage({viewport:{width:1440,height:1000}}); page.setDefaultTimeout(30000);
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto('http://127.0.0.1:5179');
  await page.click('#show-register');await page.fill('#user','s21_'+Date.now());await page.fill('#password','S21Personal!2026');await page.fill('#invite','s21-isolated-invite');await page.click('#login-submit');
  await page.waitForSelector('#shell:visible');await page.waitForFunction(()=>!document.querySelector('#send').disabled);
  await page.getByRole('button',{name:'研究任务与决策',exact:true}).click();
  await page.getByRole('button',{name:'为当前会话创建任务',exact:true}).click();
  await page.getByLabel('任务标题',{exact:true}).fill('S2.1 用户决策验收');
  await page.getByLabel('G1 · 目标、约束与验收边界',{exact:true}).fill('逐点误差约束；先确认数据边界');
  await page.getByLabel('预算与资源边界', {exact:false}).fill('不设 token 上限；未经确认不执行 GPU 实验');
  await page.getByRole('button',{name:'创建待确认任务',exact:true}).click();
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).waitFor();result.checks.create=true;
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).click();
  await page.getByText('G1 · 任务 v2', {exact:false}).waitFor();result.checks.confirm=true;
  // S2.3: real UI entry, complete dedicated fields, confirm ordered decisions.
  for(const gate of ['G2','G3','G4']){
    const section=page.locator('details').filter({has:page.locator('summary').filter({hasText:new RegExp('^'+gate+' ·')})}).first();
    await section.locator('summary').click();
    await page.getByRole('button',{name:`填写/修订 ${gate}`,exact:true}).click();
    await page.getByRole('heading',{name:`修改 ${gate} 决策卡`,exact:true}).waitFor();
    const fields=page.locator('#modal-body textarea');
    for(let i=0;i<await fields.count();i++) await fields.nth(i).fill('用户记录：证据不足，尚未运行科研实验');
    await page.getByRole('button',{name:'保存新版本',exact:true}).click();
    const updated=page.locator('details').filter({has:page.locator('summary').filter({hasText:new RegExp('^'+gate+' ·')})}).first();
    await updated.locator('summary').click();
    await page.getByRole('button',{name:`确认 ${gate}（仅保存）`,exact:true}).click();
    await page.getByText(`${gate} · v1 · 已确认`,{exact:true}).waitFor();
  }
  result.checks.g2_g4_ui=true;
  const gateTask=await page.evaluate(()=>fetch('/api/v1/research-tasks').then(r=>r.json()).then(rows=>rows[0]));
  assert.equal(gateTask.validity_status,'insufficient');assert.equal(gateTask.hypothesis_outcome,'not_tested');result.checks.manual_cards_not_scientific_success=true;
  await page.getByRole('button',{name:'暂停任务',exact:true}).click();
  await page.getByRole('button',{name:'继续（不自动执行）',exact:true}).waitFor();
  await page.getByRole('button',{name:'修改目标',exact:true}).click();
  await page.getByLabel('G1 · 目标、约束与验收边界',{exact:true}).fill('调整后的目标：误差 0.01');
  await page.getByRole('button',{name:'保存新版本，重新确认',exact:true}).click();
  await page.getByRole('button',{name:'继续（不自动执行）',exact:true}).click();
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).waitFor();result.checks.pause_revise_resume=true;
  await page.reload();await page.waitForSelector('#shell:visible');
  await page.getByRole('button',{name:'研究任务与决策',exact:true}).click();await page.getByRole('button',{name:'查看决策与时间线',exact:true}).click();
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).waitFor();result.checks.reload_pending=true;
  // Simulate another tab revising the goal while this page holds an old card.
  await page.evaluate(async()=>{
    const [task]=await fetch('/api/v1/research-tasks').then(r=>r.json());
    const r=await fetch('/api/v1/research-tasks/'+task.id,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({request_id:'other-tab',expected_version:task.version,action:'revise',card:{...task.card,understanding:'其他标签页调整后的目标'}})});
    if(!r.ok)throw Error('Other-tab revision failed');
  });
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).click();
  await page.getByText('其他标签页调整后的目标',{exact:true}).waitFor();
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).waitFor();result.checks.stale_confirmation_blocked=true;
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=document.documentElement.clientWidth+1));
  await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});result.checks.mobile=true;
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).scrollIntoViewIfNeeded();
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).click();
  await page.getByRole('button',{name:'暂停任务',exact:true}).waitFor();result.checks.mobile_confirm_reachable=true;
  await page.setViewportSize({width:1440,height:1000});await page.screenshot({path:path.join(out,'desktop.png'),fullPage:true});
  assert.deepEqual(errors,[]);result.checks.no_page_errors=true;
  // S2.2: upload is staging; only explicit adoption invalidates the goal.
  await page.getByRole('button',{name:'材料、纠正与采用记忆',exact:true}).click();
  await page.getByLabel('上传任务补充材料',{exact:true}).setInputFiles({name:'correction.md',mimeType:'text/markdown',buffer:Buffer.from('New user constraints: pointwise error 0.01')});
  await page.getByText('correction.md · 已暂存，确认采用后生效',{exact:true}).waitFor();
  await page.getByLabel('任务纠正说明',{exact:true}).fill('用户纠正：最大绝对误差 0.01，替换旧目标中的误差设置');
  const before=await page.evaluate(()=>fetch('/api/v1/research-tasks').then(r=>r.json()).then(rows=>rows[0]));
  await page.getByRole('button',{name:'预览变更与影响',exact:true}).click();
  await page.getByRole('button',{name:'确认采用新版本',exact:true}).waitFor();
  const during=await page.evaluate(()=>fetch('/api/v1/research-tasks').then(r=>r.json()).then(rows=>rows[0]));
  assert.equal(during.version,before.version);assert.equal(during.state,'ready');result.checks.preview_no_effect=true;
  await page.getByRole('button',{name:'确认采用新版本',exact:true}).click();
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).waitFor();result.checks.adoption_requires_reconfirmation=true;
  await page.getByRole('button',{name:'确认此版目标（仅保存）',exact:true}).click();
  await page.getByRole('button',{name:'用此任务讨论',exact:true}).click();
  await page.getByRole('button',{name:'任务讨论中 · 点击管理或退出',exact:true}).waitFor();result.checks.task_discussion_visible=true;
  await page.reload();await page.waitForSelector('#shell:visible');
  await page.getByRole('button',{name:'任务讨论中 · 点击管理或退出',exact:true}).waitFor();result.checks.task_binding_survives_reload=true;
  await page.getByRole('button',{name:'任务讨论中 · 点击管理或退出',exact:true}).click();
  await page.getByRole('button',{name:'退出任务讨论，恢复普通会话',exact:true}).click();
  await page.getByRole('button',{name:'研究任务与决策',exact:true}).waitFor();result.checks.explicit_exit_task_mode=true;
  await page.setViewportSize({width:1440,height:1000});
  await page.click('#open-research-profile');
  const pid=await page.evaluate(async()=>{const r=await fetch('/api/v1/research-profile',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({category:'constraint',key:'browser-memory',content:'CPU only',explicit:true})});return (await r.json()).id;});
  await page.click('#close-modal');await page.click('#open-research-profile');
  await page.getByRole('button',{name:'修改为新版本',exact:true}).click();
  await page.getByRole('heading',{name:'修改科研画像',exact:true}).waitFor();
  await page.locator('#modal-body textarea').fill('CPU corrected');await page.getByRole('button',{name:'保存新版本',exact:true}).click();
  await page.getByRole('button',{name:'修改为新版本',exact:true}).waitFor();
  assert.ok((await page.locator('#modal-body').innerText()).includes('CPU corrected'));result.checks.memory_revision_ui=true;
  await page.getByRole('button',{name:'停用此记忆',exact:true}).click();
  await page.getByRole('button',{name:'确认停用记忆',exact:true}).click();
  await page.getByText('尚无已确认画像。可从下方手工建立初始或当前 Idea。',{exact:true}).waitFor();result.checks.memory_disable_ui=true;
  assert.deepEqual(errors,[]);
  await page.screenshot({path:path.join(out,'s22-memory.png'),fullPage:true});
  result.status='passed';
 }catch(error){result.status='failed';result.error=String(error.stack||error);process.exitCode=1;}
 finally {if(browser)await browser.close();backend.kill();frontend.kill();fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify({out,...result},null,2));}
})();
