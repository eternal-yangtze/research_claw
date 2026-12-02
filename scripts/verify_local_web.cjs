/* Real production WebUI, durable A14 import and account isolation. No paid calls. */
const {chromium}=require('../frontend/node_modules/playwright');
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..'),base='http://127.0.0.1:8011';
const out=path.join(root,'local-data','acceptance');fs.mkdirSync(out,{recursive:true});
const credentials=path.join(root,'local-data','first-login.json');
const login=fs.existsSync(credentials)?JSON.parse(fs.readFileSync(credentials,'utf8')):{user_id:'researcher',password:'RC-'+crypto.randomBytes(18).toString('base64url')};
const report={checks:{},model_calls:0};
(async()=>{let browser,page;
 try{
  browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
  const context=await browser.newContext({viewport:{width:1440,height:1000}});page=await context.newPage();page.setDefaultTimeout(90000);
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(base);await page.waitForSelector('#auth-screen:visible');
  if(!fs.existsSync(credentials)){
    await page.click('#show-register');assert.equal(await page.locator('#invite-label').isVisible(),false);
    await page.fill('#user',login.user_id);await page.fill('#password',login.password);await page.click('#login-submit');
    await page.waitForSelector('#shell:visible');fs.writeFileSync(credentials,JSON.stringify(login,null,2),{mode:0o600});
  }else{await page.fill('#user',login.user_id);await page.fill('#password',login.password);await page.click('#login-submit');await page.waitForSelector('#shell:visible');}
  report.checks.username_password_registration=true;
  const request=async(route,body)=>{
    const r=await context.request[body===undefined?'get':'post'](base+'/api/v1'+route,body===undefined?{}:{data:body,timeout:180000});
    assert.ok(r.ok(),route+' '+r.status()+' '+(r.ok()?'':await r.text()));return r.json();
  };
  await page.click('#open-local-assets');
  await page.getByRole('button',{name:'导入 / 校验 A14 历史课题',exact:true}).click();
  await page.getByText(/A14 已导入：/).waitFor({timeout:180000});
  await page.waitForFunction(()=>document.querySelector('#local-project')?.value==='a14',null,{timeout:180000});
  await page.getByText(/共 \d+ 个历史文件/).waitFor();
  const assets=await request('/local/assets?project_id=a14&kind=result');assert.ok(assets.total>20);report.assets=assets.total;
  const selected=assets.items.find(x=>x.bytes<100000)||assets.items[0];
  const detail=await request('/local/assets/'+selected.id+'?project_id=a14');assert.equal(detail.verified,true);assert.ok(detail.text);report.checks.a14_verified_partial_read=true;
  const search=await request('/local/assets?project_id=a14&q=closest-confirmation-summary');assert.ok(search.total>0);report.checks.historical_result_search=true;
  const datasets=await request('/local/assets?project_id=a14&kind=dataset');assert.ok(datasets.items.some(x=>x.metadata.datasets?.length));report.dataset_assets=datasets.total;report.checks.dataset_metadata_and_samples=true;
  const profiles=await request('/research-profile?project_id=a14');assert.ok(profiles.length>=4);assert.ok(profiles.some(x=>x.content.includes('暂时停止')));report.checks.research_profile_persisted=true;
  const contextHits=await request('/research-context/search?'+new URLSearchParams({project_id:'a14',query:'误差'}));assert.ok(contextHits.length);report.checks.private_background_searchable=true;
  const papers=await request('/local/papers?project_id=a14');assert.ok(papers.corpora.some(c=>c.papers===204&&c.children===10955));report.paper_count=papers.total;
  const plato=papers.items.find(p=>p.title.toLowerCase().includes('plato'));assert.ok(plato);report.plato={paper_id:plato.paper_id,source_available:plato.source_available};
  const excerpt=await request('/local/papers/'+plato.paper_id+'/excerpt?project_id=a14');assert.ok(excerpt.chunks.some(c=>c.text?.length>20));report.checks.published_metadata_and_text=true;
  await page.getByRole('button',{name:'论文元数据与摘录',exact:true}).click();await page.getByRole('textbox',{name:'论文元数据搜索'}).fill('Plato');await page.getByRole('button',{name:'查询论文',exact:true}).click();
  await page.getByText(/匹配 1 篇/).waitFor();await page.getByRole('button',{name:'查看已入库正文摘录',exact:true}).click();
  await page.screenshot({path:path.join(out,'paper-library.png'),fullPage:true});
  await page.click('#close-modal');await page.reload();await page.waitForSelector('#shell:visible');await page.waitForFunction(()=>document.querySelector('#local-project')?.value==='a14');report.checks.reload_and_project_memory=true;
  await page.click('#open-research-profile');await page.getByText('a14-research-goal',{exact:false}).first().waitFor();await page.screenshot({path:path.join(out,'a14-profile.png'),fullPage:true});await page.click('#close-modal');
  const other=await browser.newContext();const oid='isolation_'+crypto.randomBytes(4).toString('hex');
  let r=await other.request.post(base+'/api/v1/auth/register',{data:{user_id:oid,password:'Isolated-test-pass!2026'}});assert.equal(r.status(),201);
  r=await other.request.post(base+'/api/v1/auth/login',{data:{user_id:oid,password:'Isolated-test-pass!2026'}});assert.equal(r.status(),200);
  r=await other.request.get(base+'/api/v1/local/assets?project_id=a14');assert.equal((await r.json()).total,0);
  r=await other.request.get(base+'/api/v1/local/assets/'+selected.id+'?project_id=a14');assert.equal(r.status(),404);
  r=await other.request.post(base+'/api/v1/local/import-a14',{data:{project_id:'a14'}});assert.equal(r.status(),403);await other.close();report.checks.other_user_cannot_read_or_import_private_a14=true;
  const projects=await request('/local/projects');const receipt=projects.find(p=>p.id==='a14').import;assert.ok(receipt.assets>100);report.import=receipt;
  const repeat=await request('/local/import-a14',{project_id:'a14'});assert.equal(repeat.assets,receipt.assets);assert.equal(repeat.session_id,receipt.session_id);report.checks.idempotent_import=true;
  await page.screenshot({path:path.join(out,'research-workspace.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(out,'mobile-workspace.png'),fullPage:true});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=document.documentElement.clientWidth+1));report.checks.mobile_no_horizontal_overflow=true;
  assert.deepEqual(errors,[]);report.checks.no_browser_errors=true;report.status='passed';
 }catch(e){report.status='failed';report.error=String(e.stack||e);process.exitCode=1;if(page)await page.screenshot({path:path.join(out,'failure.png'),fullPage:true}).catch(()=>{});}
 finally{if(browser)await browser.close();fs.writeFileSync(path.join(out,'browser-report.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report,null,2));}
})();
