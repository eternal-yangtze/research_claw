/* Verify actual imported A14 records under the user's existing account.
   A short-lived LOCAL maintenance cookie is signed in memory; no password
   reset, browser storage export, model dispatch, or fabricated messages. */
const {chromium}=require('../frontend/node_modules/playwright');
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..'),base='http://127.0.0.1:8011',owner='demo1@2026';
const report={version:'0.8',account:owner,model_calls:0,checks:{},screenshots:[]};
const identity=JSON.parse(fs.readFileSync(path.join(root,'local-data/server-identity.json'),'utf8'));
const header=Buffer.from(JSON.stringify({alg:'HS256',typ:'JWT'})).toString('base64url');
const claims=Buffer.from(JSON.stringify({sub:owner,iss:'researchclaw',exp:Math.floor(Date.now()/1000)+600})).toString('base64url');
const payload=header+'.'+claims;
const token=payload+'.'+crypto.createHmac('sha256',identity.jwt_secret).update(payload).digest('base64url');
(async()=>{let browser;try{
 browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 const context=await browser.newContext({viewport:{width:1440,height:1000}});
 await context.addCookies([{name:'researchclaw_session',value:token,domain:'127.0.0.1',path:'/api',httpOnly:true,secure:false,sameSite:'Strict'}]);
 const request=async route=>{const r=await context.request.get(base+'/api/v1'+route);assert.equal(r.status(),200,route);return r.json();};
 assert.equal((await request('/auth/me')).user_id,owner);
 const sessions=await request('/sessions?project_id=a14');assert.ok(sessions.length>=19);
 const final=sessions.find(s=>s.title==='A14 研究总览 · 结论、强基线与 reviewer 纠错');assert.ok(final);
 const legacy=sessions.find(s=>s.title==='历史 · PLA误差保证与NeaTS压缩核验');assert.ok(legacy);
 const history=await request('/sessions/'+legacy.id+'?project_id=a14');assert.equal(history.messages.length,41);assert.equal(history.read_only,true);
 report.checks.original_40_messages_preserved=true;
 const finalDetail=await request('/sessions/'+final.id+'?project_id=a14');assert.ok(finalDetail.history_import);assert.ok(finalDetail.messages.some(m=>m.content.includes('parent_goal_complete')));
 const denied=await context.request.post(base+'/api/v1/chat',{data:{project_id:'a14',session_id:legacy.id,message:'This history must remain local'}});assert.equal(denied.status(),409);report.checks.history_dispatch_blocked=true;
 const profiles=await request('/research-profile?project_id=a14');assert.ok(profiles.length>=4);report.profile_count=profiles.length;
 const assets=await request('/local/assets?project_id=a14');assert.ok(assets.total>=872);report.assets=assets.total;
 const page=await context.newPage();page.setDefaultTimeout(30000);const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.addInitScript(({owner})=>localStorage.setItem('researchclaw-project:'+owner,'a14'),{owner});
 await page.goto(base);await page.waitForSelector('#shell:visible');await page.waitForFunction(()=>document.querySelector('#local-project')?.value==='a14');
 await page.locator('.session-item').filter({hasText:'A14 研究总览'}).click();await page.waitForFunction(()=>document.querySelector('#session-title')?.textContent.includes('A14 研究总览'));
 await page.waitForFunction(()=>document.querySelector('#send')?.disabled===true);report.checks.readonly_ui=true;
 // Capture the opening actual evidence message; do not alter displayed data.
 await page.locator('#conversation-scroll').evaluate(n=>n.scrollTop=0);
 const out=path.join(root,'docs/images');fs.mkdirSync(out,{recursive:true});
 async function shot(name){await page.screenshot({path:path.join(out,name),fullPage:false});report.screenshots.push('docs/images/'+name);}
 await shot('research-workspace.png');
 await page.click('#open-local-assets');await page.getByRole('button',{name:'已执行实验看板',exact:true}).click();await page.locator('.experiment-table').waitFor();
 assert.ok(await page.locator('.experiment-table').innerText().then(t=>t.includes('macrodata_realgdp')&&t.includes('1393')));
 await shot('experiment-results.png');await page.click('#close-modal');
 await page.click('#open-local-trace');await page.getByRole('heading',{name:'只读历史来源',exact:true}).waitFor();await shot('trace-inspection.png');await page.click('#close-modal');
 await page.click('#open-research-profile');await page.getByText('a14-research-goal',{exact:false}).first().waitFor();
 await page.screenshot({path:path.join(root,'local-data/acceptance/demo-profile.png'),fullPage:false});await page.click('#close-modal');report.checks.profile_visible=true;
 await page.reload();await page.waitForSelector('#shell:visible');await page.waitForFunction(()=>document.querySelector('#local-project')?.value==='a14');report.checks.reload_retained=true;
 assert.deepEqual(errors,[]);report.checks.no_browser_errors=true;report.sessions=sessions.length;report.status='passed';
 }catch(e){report.status='failed';report.error=String(e.stack||e);process.exitCode=1;}
 finally{if(browser)await browser.close();fs.writeFileSync(path.join(root,'local-data/acceptance/v08-history-ui.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report,null,2));}
})();
