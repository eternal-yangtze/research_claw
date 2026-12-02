import { api, post } from './api';

const node = (tag, text, cls) => { const n=document.createElement(tag); if(text!==undefined)n.textContent=text; if(cls)n.className=cls; return n; };
const action = (text, fn) => { const b=node('button',text);b.type='button';b.onclick=async()=>{b.disabled=true;try{await fn();}catch(e){window.dispatchEvent(new CustomEvent('rc-notice',{detail:e}));}finally{b.disabled=false;}};return b; };
let current;
async function modal(title) {
  const dialog=document.getElementById('modal');
  if(dialog.open)dialog.close();
  document.getElementById('modal-title').textContent=title;
  const body=document.getElementById('modal-body');body.replaceChildren();
  document.getElementById('modal-footer').replaceChildren();dialog.showModal();return body;
}

export async function installLocalWorkbench(options) {
  current=options;
  if(!document.getElementById('local-project')) {
    window.addEventListener('rc-notice',e=>current.notice(e.detail));
    const select=node('select');select.id='local-project';select.setAttribute('aria-label','当前科研项目');
    select.onchange=()=>current.switchProject(select.value).catch(current.notice);
    document.querySelector('.sidebar .new-chat').before(select);
    const b=action('科研资产与历史',openAssets);b.id='open-local-assets';b.className='library-button';
    document.getElementById('open-research-profile').before(b);
    const model=action('模型与运行状态',openModel);model.id='open-local-model';model.className='library-button';b.after(model);
    const trace=action('运行轨迹 · Trace',openTrace);trace.id='open-local-trace';trace.className='library-button';model.after(trace);
    const password=action('修改个人密码',async()=>{
      const body=await modal('修改个人密码');
      const old=node('input');old.type='password';old.autocomplete='current-password';old.placeholder='当前密码';old.setAttribute('aria-label','当前密码');
      const fresh=node('input');fresh.type='password';fresh.autocomplete='new-password';fresh.placeholder='新密码（至少 10 位）';fresh.setAttribute('aria-label','新密码');
      body.append(old,fresh,action('确认修改密码',async()=>{
        await post('/auth/change-password',{current_password:old.value,new_password:fresh.value});old.value='';fresh.value='';
        document.getElementById('modal').close();current.notice('个人密码已修改；交付时的初始密码文件现已失效，可删除。');
      }));
    });password.id='change-local-password';password.className='text-button';document.getElementById('open-local-model').after(password);
  }
  await refreshProjects();
}

async function openTrace(){
  const body=await modal('运行轨迹 · Trace');
  body.append(node('p','先核对项目和会话，再看运行状态、工具返回、独立实验与评审。completed 只表示本次运行结束，不等于科研目标达成。','muted'));
  const detail=current.session()?await api(`/sessions/${current.session()}?`+new URLSearchParams({project_id:current.project()})):null;
  if(detail?.history_import){
    body.append(node('h3','只读历史来源'),node('pre',JSON.stringify(detail.history_import,null,2),'asset-preview'));
    body.append(node('p','本会话是实际执行记录的历史回放，不会重新派发实验或模型。原始事件、评审和指标可在科研资产中按下列名称搜索。'));
  }
  const debug=await api('/debug?'+new URLSearchParams({project_id:current.project(),session_id:current.session()||''}));
  body.append(node('h3','当前会话运行记录'),node('pre',JSON.stringify(debug,null,2),'asset-preview'));
  if(current.project()==='a14'){
    body.append(node('h3','A14 关键历史证据'));
    for(const term of ['timeout-reconciliation','review-fact-check','same-kernel-prefix-audit','stop-signal','opencode.jsonl']){
      body.append(action(term,async()=>{await openAssets();const input=document.querySelector('[aria-label="搜索科研资产"]');input.value=term;
        const button=[...document.querySelectorAll('#modal-body button')].find(b=>b.textContent==='搜索');button.click();}));
    }
  }
}

async function refreshProjects() {
  const select=document.getElementById('local-project');select.replaceChildren();
  const projects=await api('/local/projects');
  for(const p of projects){const option=node('option',p.title);option.value=p.id;select.append(option);}
  select.value=localStorage.getItem(`researchclaw-project:${current.user}`)||'default';
}

async function openAssets() {
  const body=await modal('科研资产与历史');body.classList.add('local-workbench');
  body.append(node('p','原始实验、用户观点与论文证据分别管理。历史索引不会启动新实验，也不会把历史结论当作已验证的新结果。','muted'));
  if(current.role==='admin')body.append(action('导入 / 校验 A14 历史课题',async()=>{
    const progress=node('p','正在核验并导入，保留原文件，请稍候…');body.append(progress);
    try {
      const r=await post('/local/import-a14',{project_id:'a14'});
      await refreshProjects();document.getElementById('local-project').value='a14';
      await current.switchProject('a14');
      await openAssets();
      current.notice(`A14 已导入：${r.assets} 个历史文件，${r.documents} 份背景材料；${r.warnings.length} 条读取例外。`);
    } finally {progress.remove();}
  }));
  const tabs=node('div',undefined,'asset-tabs');body.append(tabs);
  const content=node('div');body.append(content);
  tabs.append(action('实验结果与历史',()=>history(content)),action('数据集元数据',()=>history(content,'dataset')),
    action('论文元数据与摘录',()=>papers(content)));
  if(current.project()==='a14')tabs.append(action('已执行实验看板',()=>experimentSummary(content)));
  await history(content);
}

async function experimentSummary(container){
  container.replaceChildren(node('h3','A14 · 已执行实验结果'),node('p','历史实测 · 只读回放。下表来自同查询内核的独立补充审计，未在本次重新运行实验。'));
  const rows=await api('/local/assets?'+new URLSearchParams({project_id:current.project(),q:'same-kernel-prefix-audit.json'}));
  const asset=rows.items.find(r=>r.path==='.cpu-runtime/a14-float-idea-v3/same-kernel-prefix-audit.json');
  if(!asset){container.append(node('p','尚未导入这一实验，请由本机管理员核对历史来源。'));return;}
  const detail=await api(`/local/assets/${asset.id}?`+new URLSearchParams({project_id:current.project(),limit:32000}));
  const result=JSON.parse(detail.text);const table=node('table',undefined,'experiment-table');
  const head=node('tr');for(const label of ['数据集','Idea p95 ns','强前缀 p95 ns','Idea 持久化字节','强前缀字节'])head.append(node('th',label));table.append(head);
  for(const row of result.rows){const tr=node('tr');for(const value of [row.dataset,row.performance.lossy_candidate.p95_ns,row.performance.exact_prefix_same_kernel.p95_ns,row.sizes.candidate_zlib_json,row.sizes.same_kernel_exact_prefix_zlib_json])tr.append(node('td',String(value)));table.append(tr);}
  container.append(table,node('p','候选：有误差证书的有损浮点累积端点；静态单序列 SUM/MEAN。冻结逼近条件已达到，整体稳定超越强基线尚未建立；LLM review 后仍需人工最终审查。'),node('small',`来源：${asset.path} · SHA256 ${asset.sha256} · 校验 ${detail.verified?'通过':'未通过'}`));
}

async function history(container,kind='') {
  container.replaceChildren();
  const search=node('input');search.placeholder='搜索历史路径、方法、指标或 bad case';search.setAttribute('aria-label','搜索科研资产');
  const filter=node('select');filter.setAttribute('aria-label','历史类型');
  for(const [value,label] of [['','全部历史'],['result','实验结果'],['review','评审'],['dataset','数据集'],['code','方法代码'],['dialogue','交互记录'],['document','背景材料']]){
    const o=node('option',label);o.value=value;filter.append(o);
  }filter.value=kind;
  const results=node('div'),nav=node('div');let offset=0;
  const load=async()=>{
    const response=await api('/local/assets?'+new URLSearchParams({project_id:current.project(),q:search.value,kind:filter.value,offset,limit:30}));
    results.replaceChildren(node('p',`共 ${response.total} 个历史文件 · 当前 ${Math.min(offset+1,response.total)}–${Math.min(offset+30,response.total)}`));
    for(const item of response.items){
      const card=node('section',undefined,'asset-card');
      card.append(node('strong',item.path),node('small',`${item.kind} · ${(item.bytes/1024).toFixed(1)} KiB · SHA256 ${item.sha256.slice(0,16)}…`));
      if(item.metadata.datasets?.length)card.append(node('pre',JSON.stringify(item.metadata.datasets,null,2),'asset-preview'));
      card.append(action('查看元数据与部分内容',async()=>{
        const detail=await api(`/local/assets/${item.id}?`+new URLSearchParams({project_id:current.project()}));
        const d=document.createElement('details');d.open=true;d.append(node('summary','已重新核验 SHA256 · 历史证据'));
        d.append(node('pre',JSON.stringify(detail.metadata,null,2),'asset-preview'));
        const text=node('pre',detail.text,'asset-preview');d.append(text);
        if(detail.next_offset!==null){let next=detail.next_offset;const more=action('继续读取下一段',async()=>{
          const page=await api(`/local/assets/${item.id}?`+new URLSearchParams({project_id:current.project(),offset:next}));
          text.textContent=page.text;next=page.next_offset;if(next===null)more.remove();
        });d.append(more);}card.append(d);
      }));results.append(card);
    }
    nav.replaceChildren();if(offset>0)nav.append(action('上一页',async()=>{offset=Math.max(0,offset-30);await load();}));
    if(offset+30<response.total)nav.append(action('下一页',async()=>{offset+=30;await load();}));
  };
  container.append(search,filter,action('搜索',async()=>{offset=0;await load();}),results,nav);await load();
}

async function papers(container) {
  container.replaceChildren();const input=node('input');input.placeholder='搜索论文标题，如 Plato';input.setAttribute('aria-label','论文元数据搜索');
  const results=node('div');let revision=0;container.append(input,action('查询论文',load),results);
  async function load(){
    const requestRevision=++revision;
    const data=await api('/local/papers?'+new URLSearchParams({project_id:current.project(),q:input.value}));
    if(requestRevision!==revision||!container.isConnected)return;
    results.replaceChildren(node('p',data.corpora.map(c=>`${c.version}：${c.papers} 篇 / ${c.children} 检索块`).join('；')),
      node('p',`匹配 ${data.total} 篇。元数据查询不调用 LLM；科研问答沿用原 BGE/BM25/RRF/精排检索链。`,'muted'));
    for(const paper of data.items){const card=node('section',undefined,'asset-card');card.append(node('strong',paper.title),node('pre',JSON.stringify(paper,null,2),'asset-preview'));
      card.append(action('查看已入库正文摘录',async()=>{const r=await api(`/local/papers/${paper.paper_id}/excerpt?`+new URLSearchParams({project_id:current.project()}));card.append(node('pre',JSON.stringify(r.chunks,null,2),'asset-preview'));}));results.append(card);}
  }await load();
}

async function openModel(){
  const body=await modal('模型与运行状态');
  const status=await api('/local/model');
  body.append(node('p','RC 在本机运行，无需填写 RC 服务地址。模型供应商地址是 API 配置，科研数据仍在本机。','muted'));
  body.append(node('pre',JSON.stringify(status,null,2),'asset-preview'));
  if(current.role!=='admin'){body.append(node('p','由本机管理员维护共享模型配置；你的项目、对话与画像保持隔离。'));return;}
  const url=node('input');url.placeholder='模型 API Base URL';url.value=status.base_url||'';url.setAttribute('aria-label','模型 API 地址');
  const model=node('input');model.placeholder='模型标识';model.value=status.model||'';model.setAttribute('aria-label','模型标识');
  const key=node('input');key.type='password';key.autocomplete='off';key.placeholder='API Key（留空沿用现有 Key）';key.setAttribute('aria-label','模型 API Key');
  body.append(url,model,key,action('保存并检查模型',async()=>{await post('/local/model',{base_url:url.value,model:model.value,api_key:key.value});key.value='';const r=await post('/local/model/check');body.append(node('pre',JSON.stringify(r,null,2),'asset-preview'));current.notice('模型配置已保存，真实连接检查成功。');}),
    action('验证现有模型（一次真实调用）',async()=>{const r=await post('/local/model/check');body.append(node('pre',JSON.stringify(r,null,2),'asset-preview'));}));
}
