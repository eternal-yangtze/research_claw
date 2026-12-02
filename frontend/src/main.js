import './style.css';
import { marked } from 'marked';
import DOMPurify from 'dompurify';
import { api, post, uploadFile, uploadResearchContext } from './api';
import { installLocalWorkbench } from './workbench';

const $ = id => document.getElementById(id);
const icons = {
  plus: '<path d="M12 5v14M5 12h14"/>', chat: '<path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5H4l-3 3V11.5A8.5 8.5 0 0 1 9.5 3h3a8.5 8.5 0 0 1 8.5 8.5Z"/>',
  book: '<path d="M4 4h6a3 3 0 0 1 3 3v14a4 4 0 0 0-4-3H3V4Zm9 3a3 3 0 0 1 3-3h5v14h-4a4 4 0 0 0-4 3"/>',
  arrow: '<path d="m6 12 6-6 6 6M12 6v14"/>', clip: '<path d="m8 13 7-7a3 3 0 0 1 4 4L9 20a5 5 0 0 1-7-7L13 2"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>', close: '<path d="m6 6 12 12M18 6 6 18"/>',
  chevron: '<path d="m9 5 7 7-7 7"/>', check: '<path d="m5 12 4 4L19 6"/>',
};
const icon = name => `<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${icons[name] || icons.chat}</svg>`;
const brand = '<span class="brand-mark">R<span>c</span></span>';
const state = { user: null, role: 'user', project: 'default', session: null, sessions: [], messages: [], library: null, actions: [], run: null, submitting: false, uploading: false, refreshBusy: false, epoch: 0, sources: [], mode: 'login', researchMode: 'conversation', health: null };
let executionWatch=null, executionPollBusy=false;
const scope = () => ({ project_id: state.project });
const query = extra => new URLSearchParams({ ...scope(), ...extra }).toString();
function el(tag, className, text) { const n = document.createElement(tag); if (className) n.className = className; if (text !== undefined) n.textContent = text; return n; }
function button(label, handler, className = '') { const b = el('button', className, label); b.type = 'button'; b.onclick = handler; return b; }
function notice(error) { const n = $('notice'); n.textContent = error.message || String(error); n.hidden = false; clearTimeout(notice.timer); notice.timer = setTimeout(() => { n.hidden = true; }, 9000); }
function markdown(text) {
  const node = el('div', 'markdown'); node.innerHTML = DOMPurify.sanitize(marked.parse(text || '', { breaks: true }), { FORBID_TAGS: ['img', 'style', 'input', 'form'], FORBID_ATTR: ['style'] });
  for (const link of node.querySelectorAll('a')) { link.target = '_blank'; link.rel = 'noopener noreferrer'; }
  return node;
}
function storageKey() { return `researchclaw-chat:${state.user}:${state.project}`; }
function saveSelection() { localStorage.setItem(storageKey(), state.session || ''); }

$('app').innerHTML = `
<section id="auth-screen" class="auth-screen" hidden>
  <div class="auth-story"><div class="brand">${brand}<span>ResearchClaw</span></div><div><span class="eyebrow">A SPACE FOR YOUR RESEARCH</span><h1>让一个想法，<br>慢慢成为一篇论文。</h1><p>读懂文献，追问证据，校准方向。<br>你的研究始终由你掌握。</p><div class="story-lines"><i></i><i></i><i></i><span>从提问开始 · 在证据中前进</span></div></div><small>为硕士科研而设计的个人研究助手</small></div>
  <div class="auth-form-wrap"><form id="login-form"><span class="eyebrow">YOUR RESEARCH DESK</span><h2 id="auth-title">欢迎回来</h2><p id="auth-description">登录后，继续你的研究对话。</p><label>用户 ID<input id="user" autocomplete="username" pattern="[a-zA-Z0-9_-]{1,64}" placeholder="例如 researcher" required maxlength="64"></label><label>个人密码<input id="password" type="password" autocomplete="current-password" placeholder="输入你的个人密码" required maxlength="256"></label><label id="invite-label" hidden>本机邀请码<input id="invite" type="password" autocomplete="off" placeholder=".env.web 中的访问密码"></label><p id="auth-error" class="error" role="alert"></p><button id="login-submit" class="primary" type="submit">登录工作区 ${icon('chevron')}</button><div class="auth-switch"><button type="button" id="show-register">创建账号</button><button type="button" id="show-claim">认领旧会话账号</button><button type="button" id="show-login" hidden>返回登录</button></div><small class="muted">账号在本机保存。邀请码仅用于注册或认领旧 ID；登录使用个人密码。</small></form></div>
</section>
<div id="shell" class="shell" hidden>
  <aside id="sidebar" class="sidebar"><div class="brand">${brand}<span>ResearchClaw<small>个人科研空间</small></span><button id="close-sidebar" class="icon-button mobile-only" aria-label="收起侧边栏">${icon('close')}</button></div><button id="new-session" class="new-chat">${icon('plus')}<span>开启新对话</span><kbd>新</kbd></button><div class="history-label"><span>研究对话</span><span id="session-count"></span></div><input id="session-search" class="session-search" placeholder="搜索对话标题" aria-label="搜索对话"><div id="session-list" class="session-list"></div><div class="sidebar-bottom"><button id="open-research-profile" class="library-button">${icon('chat')}<span>研究背景与画像<small>跨会话 · 私有 · 可追溯</small></span><span>↗</span></button><button id="open-library" class="library-button">${icon('book')}<span>论文知识库<small id="sidebar-count">正在读取…</small></span><span>↗</span></button><div class="profile"><span id="avatar" class="avatar"></span><span><b id="user-label"></b><small>跨会话科研画像 · 共享论文知识</small></span><button id="logout" title="退出登录">退出</button></div></div></aside>
  <main class="chat-main"><header class="chat-header"><div class="header-title"><button id="toggle-sidebar" class="icon-button" aria-label="切换侧边栏">${icon('menu')}</button><div><h1 id="session-title">新对话</h1><span class="header-subtitle"><i></i> 科研 Agent · 基于论文证据</span></div></div><div class="header-actions"><button id="session-settings">会话设置</button><button id="header-library">${icon('book')}<span>论文与进度</span><span id="job-dot" hidden></span></button></div></header>
  <div id="conversation-scroll" class="conversation-scroll"><section id="welcome" class="welcome"><div class="welcome-symbol">${brand}<span class="spark">✦</span></div><span class="eyebrow">THINK DEEPER, WITH EVIDENCE</span><h2>今天，想研究什么？</h2><p>从一个疑问、一个尚不成熟的 idea，<br class="mobile-only">或一篇值得读的论文开始。</p><div class="suggestions"><button data-prompt="我的方向是时间序列数据压缩与误差控制。先判断当前论文库能支持哪些研究问题，列出相关文献与缺口；不要开始下载或实验。"><span>↗</span><b>梳理研究方向</b><small>看看已有文献，找到值得追问的问题</small></button><button data-prompt="我想用自适应分段的分段线性近似压缩时间序列，并保证逐点最大绝对误差。请基于知识库分析已有方法重合之处，区分有依据的结论与待验证创新点。"><span>✧</span><b>推敲一个 idea</b><small>比较已有工作，识别假设与创新空间</small></button><button data-prompt="请解释时间序列压缩中逐点最大绝对误差和均方误差的区别，检索论文证据，用初学者能理解的例子回答，并给出原文位置。"><span>⌕</span><b>问一个文献问题</b><small>自然语言提问，沿着引用回到原文</small></button><button data-prompt="针对具有逐点绝对误差保证的时间序列压缩，帮我拟定硕士可完成的实验方案：基线、数据、误差设置、指标和消融。先给方案供我修改，不执行实验。"><span>⌘</span><b>设计一次实验</b><small>讨论基线、指标与可执行的小规模验证</small></button></div><div class="welcome-foot"><span class="tiny-line"></span>无需固定步骤，随时追问或调整方向<span class="tiny-line"></span></div></section><div id="messages" class="messages" aria-live="polite"></div><div id="run-status" class="run-status" hidden></div><div id="action-cards" class="action-cards"></div></div>
  <div class="composer-zone"><div id="upload-strip" class="upload-strip" hidden></div><div id="active-job" class="active-job" hidden></div><form id="composer" class="composer"><textarea id="message-input" rows="1" maxlength="100000" placeholder="描述你的研究问题，或继续追问…" aria-label="消息输入"></textarea><div class="composer-bottom"><div><button id="attach" type="button" class="icon-button" title="上传论文 PDF">${icon('clip')}</button><select id="research-mode" aria-label="科研任务类型" title="科研任务类型"><option value="conversation">自由对话</option><option value="single_paper_review">单论文深读</option><option value="cross_paper_synthesis">跨论文整合</option><option value="experiment_design">实验设计</option><option value="coding_handoff">Coding Agent 交接</option></select></div><button id="stop-run" type="button" hidden>停止</button><button id="send" class="send-button" aria-label="发送消息" type="submit">${icon('arrow')}</button></div></form><p class="composer-disclaimer">深读、跨论文整合和实验设计采用证据失败即停止；用户观点与论文证据分开处理。</p></div>
  </main>
  <aside id="paper-panel" class="paper-panel" hidden><header><div><span class="eyebrow">YOUR PAPER LIBRARY</span><h2>论文与知识库</h2></div><button id="close-library" class="icon-button" aria-label="关闭论文面板">${icon('close')}</button></header><div class="paper-panel-body"><div id="library-stats" class="library-stats"></div><div id="paper-drop" class="paper-drop" tabindex="0" role="button" aria-label="选择或拖入论文 PDF">${icon('clip')}<b>拖入论文，或点击上传</b><small>PDF · 每篇最多 20 MiB · 支持批量与哈希去重</small></div><p class="panel-note">上传后先暂存。核对文件，再确认增量入库；完成后，同项目新会话也能检索。</p><div class="section-heading"><h3>已上传文件</h3><button id="ingest" class="primary small">确认入库</button></div><div id="documents"></div><div class="section-heading"><h3>构建任务</h3><button id="refresh-library" class="text-button">刷新</button></div><div id="jobs"></div><details><summary>当前可检索论文</summary><input id="paper-filter" placeholder="按标题筛选论文" aria-label="筛选论文"><div id="papers"></div></details></div></aside>
</div><input id="file-input" type="file" multiple accept=".pdf,application/pdf" hidden><div id="notice" class="notice" role="status" hidden></div><dialog id="modal"><div class="modal-header"><h2 id="modal-title"></h2><button id="close-modal" class="icon-button" aria-label="关闭弹窗">${icon('close')}</button></div><div id="modal-body"></div><div id="modal-footer" class="modal-footer"></div></dialog>`;

const researchContextInput = el('input'); researchContextInput.id = 'research-context-input'; researchContextInput.type = 'file'; researchContextInput.accept = '.md,.txt,.docx,.pdf,.json,text/markdown,text/plain,application/pdf,application/json'; researchContextInput.hidden = true; document.body.append(researchContextInput);

function authMode(mode) {
  state.mode = mode; $('invite-label').hidden = true; $('invite').required = false;
  $('show-login').hidden = mode === 'login'; $('show-register').hidden = mode !== 'login';
  $('auth-title').textContent = mode === 'login' ? '欢迎回来' : '创建你的科研空间';
  $('auth-description').textContent = mode === 'login' ? '登录后，继续你的研究对话。' : '仅需用户名和密码，无需邀请码。首个账号为本机管理员。';
  $('login-submit').textContent = mode === 'login' ? '登录工作区 →' : '注册并登录 →';
  $('password').minLength = mode === 'login' ? 1 : 10; $('auth-error').textContent = '';
}
$('user').pattern = '[a-zA-Z0-9_@.\\-]{1,64}';
$('user').placeholder = '例如 demo2@2026';
$('user').title = '1–64 位英文字母、数字、_、-、@ 或点号；不能是单独的 . 或 ..';
$('show-register').onclick = () => authMode('register'); $('show-claim').onclick = () => authMode('claim'); $('show-login').onclick = () => authMode('login');
$('show-claim').remove();
document.querySelector('#login-form small.muted').textContent = '账号与科研数据保存在本机。仅需用户名和密码；新账号不会自动获得其他用户的私有材料。';
// Historical identity claims are an administrator migration operation, not registration.
$('login-form').onsubmit = async event => {
  event.preventDefault(); $('login-submit').disabled = true; $('auth-error').textContent = '';
  try {
    const body = { user_id: $('user').value.trim(), password: $('password').value };
    if (state.mode !== 'login') await post('/auth/register', body);
    await post('/auth/login', body); $('password').value = $('invite').value = ''; await boot(body.user_id);
  } catch (e) { if (state.user) notice(e); else $('auth-error').textContent = e.status === 401 ? '用户 ID 或个人密码不正确。首次使用请创建账号；已有历史 ID 请先认领。' : e.message; }
  finally { $('login-submit').disabled = false; }
};

async function boot(user) {
  state.user = user; $('auth-screen').hidden = true; $('shell').hidden = false;
  $('user-label').textContent = user; $('avatar').textContent = user.slice(0, 1).toUpperCase();
  const identity = await api('/auth/me'); state.role = identity.role || 'user';
  await installLocalWorkbench({ user, role: state.role, project: () => state.project,
    session: () => state.session,
    switchProject: async id => {
      if (state.run) throw new Error('请等待当前对话调用结束再切换项目');
      if (executionWatch) { clearInterval(executionWatch); executionWatch = null; }
      state.project = id; state.session = null; state.activeTask = null;
      localStorage.setItem(`researchclaw-project:${state.user}`, id);
      await loadSessions();
      if (state.sessions.length) await selectSession(state.sessions[0].id); else await newSession();
    }, notice });
  state.project = localStorage.getItem(`researchclaw-project:${user}`) || 'default';
  const profileMeta = document.querySelector('.profile small');
  profileMeta.textContent = state.role === 'admin'
    ? '管理员 · 用户与网关策略管理'
    : '普通用户 · 私有科研空间';
  let adminButton = $('open-admin');
  if (state.role === 'admin' && !adminButton) {
    adminButton = button('用户管理', () => openAdmin().catch(notice), 'text-button');
    adminButton.id = 'open-admin'; $('logout').before(adminButton);
  }
  const serviceStatus = document.querySelector('.header-subtitle');
  try {
    state.health = await api('/health');
    const labels = { cpu_default: 'CPU 默认', api_enhanced: 'API 增强', gpu_optional: 'GPU 可选', offline_degraded: '离线退化' };
    const enabled = Object.values(state.health.model_backends || {}).filter(item => item.enabled_by_profile).length;
    serviceStatus.lastChild.textContent = ` 科研 Agent · ${labels[state.health.inference_profile] || state.health.inference_profile} · ${enabled} 个模型后端`;
  } catch (error) { serviceStatus.classList.add('degraded'); }
  await loadSessions(); const saved = localStorage.getItem(storageKey());
  const first = state.sessions.find(s => s.id === saved && !s.archived) || state.sessions.find(s => !s.archived);
  if (first) await selectSession(first.id); else await newSession();
}
async function loadSessions() { state.sessions = await api('/sessions?' + query()); renderSessions(); }
function renderSessions() {
  const list = $('session-list'); list.replaceChildren(); const term = $('session-search').value.toLowerCase();
  const sessions = state.sessions.filter(s => !s.archived && s.title.toLowerCase().includes(term));
  $('session-count').textContent = state.sessions.filter(s => !s.archived).length;
  for (const s of sessions) {
    const row = button('', () => selectSession(s.id).catch(notice), 'session-item' + (state.session === s.id ? ' selected' : ''));
    row.innerHTML = icon('chat'); const content = el('span'); content.append(el('b', '', s.title || '新对话'), el('small', '', new Date(s.created * 1000).toLocaleDateString('zh-CN', { month: 'short', day: 'numeric' }))); row.append(content); list.append(row);
  }
  if (!sessions.length) list.append(el('p', 'empty-small', term ? '没有匹配的对话' : '你的研究对话会保存在这里'));
}
async function selectSession(id) {
  taskEntry.disabled = true;
  try {state.activeTask=JSON.parse(localStorage.getItem(`researchclaw-active-task:${state.user}:${state.project}:${id}`) || 'null');}
  catch {state.activeTask=null;}
  taskEntry.textContent = state.activeTask ? '任务讨论中 · 点击管理或退出' : '研究任务与决策';
  const epoch = ++state.epoch; state.session = id; state.sources = []; state.run = null; state.actions = [];
  $('action-cards').replaceChildren(); $('run-status').hidden = true; $('ingest').disabled = true;
  busy(); renderSessions(); saveSelection();
  const detail = await api(`/sessions/${id}?` + query()); if (epoch !== state.epoch) return;
  state.messages = detail.messages; state.detail = detail; $('session-title').textContent = detail.title; taskEntry.disabled = !!detail.read_only;
  $('message-input').placeholder=detail.read_only?'历史回放只读，原文保持本地；点击“开启新对话”继续研究。':'描述你的研究问题，或继续追问…';
  busy();
  renderMessages(); $('sidebar').classList.remove('mobile-open'); await refresh();
  const debug = await api('/debug?' + query({ session_id: id })); if (epoch !== state.epoch) return;
  const latest = debug.model_runs[0]; if (latest?.status === 'running') { state.run = latest.id; watchRun(latest.id, id); }
  else if (latest && ['interrupted', 'failed'].includes(latest.status)) showRecovery(latest.id, id);
  else if (latest?.status === 'completed') await loadSources(latest.id, id);
}

// Research task decisions are persisted independently of the chat renderer.
const taskEntry = button('研究任务与决策', () => openResearchTasks().catch(notice), 'text-button');
taskEntry.disabled = true;
$('session-title').after(taskEntry);
let taskViewEpoch = 0;
const taskLabels = {awaiting_confirmation:'待确认',ready:'目标已确认，待后续执行',paused:'已暂停',cancelled:'已终止',partial:'尚未完成交付',insufficient:'证据不足',not_tested:'尚未检验',evidence_review:'证据梳理',experiment_plan:'实验方案',full_experiment:'完整实验',bounded_iteration:'限定迭代',created:'创建',confirm:'确认目标',revise:'修改目标',pause:'暂停',resume:'继续',cancel:'终止'};
const taskLabel = value => taskLabels[value] || value;
Object.assign(taskLabels,{completed:'已完成',verified:'已验证（见实验范围）',invalid:'无效',supported:'假设获支持',not_supported:'假设未获支持',inconclusive:'无法下结论',experiment_evaluated:'独立实验评估完成'});
function setActiveTask(value){
  state.activeTask=value;taskEntry.textContent=value?'任务讨论中 · 点击管理或退出':'研究任务与决策';
  const key=`researchclaw-active-task:${state.user}:${state.project}:${state.session}`;
  if(value)localStorage.setItem(key,JSON.stringify(value));else localStorage.removeItem(key);
}
taskLabels.inputs_changed='修改采用材料与记忆'; taskLabels.memory_invalidated='采用记忆失效，需重新确认';
async function openResearchTasks() {
  const sid = state.session, project = state.project, epoch = ++taskViewEpoch;
  if (!sid) throw new Error('会话尚未就绪，请稍后打开研究任务。');
  const tasks = await api('/research-tasks?' + new URLSearchParams({ project_id: project }));
  if (sid !== state.session || project !== state.project || epoch !== taskViewEpoch) return;
  const body = el('div');
  body.append(el('p', 'panel-note', '本阶段保存目标、决策和时间线。确认不会自动启动实验；普通会话不受任务暂停影响。'));
  body.append(button('为当前会话创建任务', () => taskEditor(null, sid, project)));
  body.append(button('持久科研计划与反思记录',()=>openPersistentPlans(project).catch(notice)));
  if(state.activeTask)body.append(button('退出任务讨论，恢复普通会话',()=>{setActiveTask(null);$('modal').close();}));
  for (const task of tasks) {
    const row = el('div', 'task-summary');
    row.append(el('strong', '', task.title), el('p', '', `${task.session_id === sid ? '当前会话' : task.session_id ? '其他会话' : '原会话已删除，任务记录保留'} · ${taskLabel(task.state)} · v${task.version}`),
      button('查看决策与时间线', () => inspectResearchTask(task.id, project).catch(notice)));
    body.append(row);
  }
  modal('研究任务与决策', body);
}

async function openPersistentPlans(project) {
  const plans=await api('/research-plans?'+new URLSearchParams({project_id:project}));
  const body=el('div');body.append(el('p','panel-note','计划、冻结契约、逐轮结果、代理评审和经验保留在本机项目中。LLM 代理评审不是真实人工标签。停止信号只适用于声明的有界目标。'));
  if(!plans.length)body.append(el('p','','当前项目暂无持久计划。'));
  for(const plan of plans){
    const row=el('div','task-summary');row.append(el('strong','',plan.goal),el('p','',`${plan.status} · v${plan.version}`),button('查看全部迭代与评审',async()=>{
      try{const detail=await api(`/research-plans/${plan.id}?`+new URLSearchParams({project_id:project}));const view=el('div');view.append(el('pre','confirmation-payload',JSON.stringify(detail,null,2)));modal('科研计划完整事件记录',view);}catch(error){notice(error);}
    }));body.append(row);
  }
  modal('持久科研计划',body);
}
function taskEditor(task, sid, project) {
  const body = el('div', 'task-editor'), fields = {};
  const field = (key, label, value = '') => {
    const wrapper = el('label', 'task-field', label), input = el('textarea');
    input.value = value; input.rows = 3; wrapper.append(input); body.append(wrapper); fields[key] = input;
  };
  if (!task) field('title', '任务标题');
  const select = el('select');
  for (const [value, label] of [['evidence_review','证据梳理'],['experiment_plan','实验方案'],['full_experiment','完整实验'],['bounded_iteration','限定迭代']]) {
    const option = el('option', '', label); option.value = value; select.append(option);
  }
  if (!task) { const label = el('label', 'task-field', '交付范围（创建后不可降级）'); label.append(select); body.append(label); }
  field('understanding', 'G1 · 目标、约束与验收边界', task?.card.understanding);
  field('evidence', '背景或证据来源（每行一项，用户填写内容未经核验）', task?.card.evidence.join('\n'));
  field('alternatives', '备选方案与取舍（每行一项）', task?.card.alternatives.join('\n'));
  field('uncertainty', '尚未明确的问题（每行一项）', task?.card.uncertainty.join('\n'));
  field('budget', '预算与资源边界（可填写“不设 token 上限”，请注明其他限制）', task?.card.budget);
  const requestId = crypto.randomUUID();
  const save = button(task ? '保存新版本，重新确认' : '创建待确认任务', async () => {
    save.disabled = true;
    const card = Object.fromEntries(['understanding','evidence','alternatives','uncertainty','budget'].map(key =>
      [key, ['evidence','alternatives','uncertainty'].includes(key) ? fields[key].value.split('\n').map(s => s.trim()).filter(Boolean) : fields[key].value.trim()]));
    try {
      const result = await post(task ? `/research-tasks/${task.id}` : '/research-tasks', task ?
        {project_id:project, request_id:requestId, expected_version:task.version, action:'revise', card} :
        {project_id:project, session_id:sid, request_id:requestId, title:fields.title.value.trim(), requested_scope:select.value, card});
      if (state.session === sid && state.project === project) await inspectResearchTask(result.id, project);
    } catch (error) { notice(error.status === 409 ? '任务已变化，请关闭并重新查看最新版本后决定。' : error); save.disabled = false; }
  }, 'primary');
  modal(task ? '修改目标卡' : '创建研究任务', body, [save]);
}
const gateFields = {
  G2: {nearest_work:'最近工作及来源',atomic_claims:'原子主张',candidate_differences:'候选差异',unknowns:'未知与证据边界'},
  G3: {data_split:'训练/验证/测试划分',baselines:'基线',metrics:'主指标与判定标准',ablations:'消融',resources:'资源',authorization:'执行授权边界'},
  G4: {validity:'有效性分析及证据来源',conclusion:'结论（可为负结果）',next_variables:'下一轮变量',next_budget:'下一轮预算'}
};
async function editDecisionGate(task, gate, project) {
  const current=task.gates?.[gate], body=el('div'), values={};
  let protocol, datasets=[];
  if(gate==='G3'){
    try{datasets=await api('/execution-datasets?'+new URLSearchParams({project_id:project}));}catch(e){notice(e);return;}
    const caption=el('label','','可运行的结构化实验契约'),select=el('select');select.id='cpu-contract';caption.htmlFor=select.id;
    for(const [value,label] of [['','仅保存计划，不接执行器'],['iid','合成整数压缩：独立随机数据'],['runs','合成整数压缩：成段数据（新一轮）']]){const option=el('option','',label);option.value=value;select.append(option);}
    const addDatasetOptions=dataset=>{for(const [prefix,label] of [['dataset:','整数 RLE'],['a14:','A14 常数块 L2 证书 P0']]){const option=el('option','',label+' · '+dataset.name+' · '+dataset.manifest.content_hash.slice(0,12));option.value=prefix+dataset.id;select.append(option);}};
    for(const dataset of datasets)addDatasetOptions(dataset);
    const selected=current?.experiment_spec||task.suggested_experiment_spec;
    select.value=selected?.dataset_id?(selected.protocol==='a14_static_certificate_v1'?'a14:':'dataset:')+selected.dataset_id:selected?.population||'';protocol=select;body.append(caption,select,
      el('p','panel-note','固定 CPU、8×512 整数、分离的训练/验证/测试种子；基线为原始整数 JSON，主指标为平均 UTF-8 字节节省率，目标 ≥20%，必须无损。只检验合成机制，不代表真实数据或延迟结论。确认后仍需单独点击提交作业；不设 token 上限。'));
    const preview=el('pre','task-text');body.append(preview);
    select.onchange=()=>{const data=datasets.find(d=>['dataset:'+d.id,'a14:'+d.id].includes(select.value));preview.textContent=data?(select.value.startsWith('a14:')?'A14 受限 P0：常数块 L2 证书、原始扫描/zlib 完整解码/独立区间/普通差分强基线；仅温缓存、逻辑读取量，不是逐点 epsilon PLA/NeaTS/Plato 正式矩阵。\n':'真实整数数据版本（以清单的切分为准）：\n')+JSON.stringify(data.manifest,null,2):'当前选择为合成契约或仅保存计划';};select.onchange();
    body.append(button('准备内置 UCI digits 真实整数数据',async()=>{try{const data=await post('/execution-datasets/builtin-digits',{project_id:project});if(!datasets.some(d=>d.id===data.id)){datasets.push(data);addDatasetOptions(data);}select.value='dataset:'+data.id;select.onchange();}catch(e){notice(e);}}));
    const upload=el('input');upload.type='file';upload.accept='.json,application/json';upload.setAttribute('aria-label','导入整数数据 JSON');
    upload.onchange=async()=>{const file=upload.files[0];if(!file)return;try{if(file.size>4000000)throw Error('JSON 数据包不能超过 4MB');const data=await post('/execution-datasets',{project_id:project,name:file.name,packet:JSON.parse(await file.text())});if(!datasets.some(d=>d.id===data.id)){datasets.push(data);addDatasetOptions(data);}select.value='dataset:'+data.id;select.onchange();}catch(e){notice(e);}};body.append(upload,el('p','panel-note','真实数据包须包含 provenance（source/license/citation/transformation/declaration）和 splits（train/validation/test，各 2–64 条 {id,values}）。跨切分不得有相同内容；可选择整数 RLE 或 A14 受限 L2 证书 P0，不衡量分类准确率；A14 仅测温缓存查询和逻辑访问。'));
  }
  const add=(key,label,value)=>{const caption=el('label','',label),input=el('textarea');input.id=`gate-${gate}-${key}`;caption.htmlFor=input.id;body.append(caption);input.value=value||'';body.append(input);values[key]=input;};
  for(const [key,label] of Object.entries({understanding:'系统理解',evidence:'来源（每行一项，未经自动核验）',alternatives:'备选与取舍',uncertainty:'不确定性',budget:'继续做什么与预算'}))
    add(key,label,Array.isArray(current?.card[key])?current.card[key].join('\n'):current?.card[key]);
  for(const [key,label] of Object.entries(gateFields[gate])) add(key,label,current?.details[key]);
  body.append(el('p','panel-note',`保存会撤销 ${['G2','G3','G4'].slice(['G2','G3','G4'].indexOf(gate)).join('、')} 的确认；其他上游确认保留。此卡由用户填写，不代表实验已经运行。`));
  modal(`修改 ${gate} 决策卡`,body,[button('保存新版本',async()=>{
    const card=Object.fromEntries(['understanding','budget'].map(k=>[k,values[k].value]));
    for(const k of ['evidence','alternatives','uncertainty']) card[k]=values[k].value.split('\n').filter(s=>s.trim());
    const suggestion=current?.experiment_spec||task.suggested_experiment_spec;
    const data=datasets.find(d=>['dataset:'+d.id,'a14:'+d.id].includes(protocol?.value));
    const experiment_spec=data ? (protocol.value.startsWith('a14:')?{protocol:'a14_static_certificate_v1',dataset_id:data.id,dataset_hash:data.manifest.content_hash}:{protocol:'integer_dataset_rle_v1',dataset_id:data.id,dataset_hash:data.manifest.content_hash,minimum_saving:suggestion?.minimum_saving??0.2}) : protocol?.value ? (suggestion?.population===protocol.value ? suggestion : {population:protocol.value,seed:protocol.value==='iid'?731:732}) : null;
    try{await post(`/research-tasks/${task.id}/gates/${gate}`,{project_id:project,request_id:crypto.randomUUID(),expected_version:task.version,action:'revise',card,details:Object.fromEntries(Object.keys(gateFields[gate]).map(k=>[k,values[k].value])),experiment_spec});await inspectResearchTask(task.id,project);}catch(e){notice(e);}
  }),button('返回',()=>inspectResearchTask(task.id,project).catch(notice))]);
}
async function inspectResearchTask(id, project) {
  executionWatch={id,project};
  const sid = state.session, epoch = ++taskViewEpoch;
  const task = await api(`/research-tasks/${id}?` + new URLSearchParams({project_id:project}));
  const jobs = await api(`/research-tasks/${id}/executions?` + new URLSearchParams({project_id:project}));
  if (state.session !== sid || state.project !== project || epoch !== taskViewEpoch) return;
  const body = el('div');
  body.dataset.executionStatus='true';
  body.append(el('p', '', `${task.gate} · 任务 v${task.version} · 卡片 v${task.card_version} · ${taskLabel(task.state)}`),
    el('p', '', `交付范围：${taskLabel(task.requested_scope)}；交付：${taskLabel(task.delivery_status)}；有效性：${taskLabel(task.validity_status)}；假设：${taskLabel(task.hypothesis_outcome)}`));
  for (const [key,label] of [['understanding','目标与边界'],['evidence','来源（未经核验）'],['alternatives','备选与取舍'],['uncertainty','不确定性'],['budget','预算']]) {
    body.append(el('h3', '', label), el('p', 'task-text', Array.isArray(task.card[key]) ? task.card[key].join('\n') || '尚未填写' : task.card[key]));
  }
  body.append(el('p', 'panel-note', '确认只保存决策，不自动启动检索或实验。运行已确认的 CPU 契约需单独提交作业。'), el('p', 'panel-note', '暂停不撤回已发出的会话请求；如需停止会话，请使用会话的停止按钮。'));
  body.append(el('h3','','后续决策门（仅保存，不派发实验）'));
  for(const gate of ['G2','G3','G4']){
    const card=task.gates?.[gate], section=el('details');
    section.append(el('summary','',`${gate} · ${card ? 'v'+card.version+' · '+(card.stale?'上游已变更，需修订':card.confirmed_version===card.version?'已确认':'待确认'):'尚未填写'}`));
    if(card){
      for(const [key,value] of Object.entries(card.card)) section.append(el('p','task-text',`${key}：${Array.isArray(value)?value.join('\n'):value}`));
      for(const [key,label] of Object.entries(gateFields[gate])) section.append(el('p','task-text',`${label}：${card.details[key]}`));
      if(card.experiment_spec) section.append(el('pre','task-text','实际冻结的执行契约（以此处参数运行）：\n'+JSON.stringify(card.experiment_spec,null,2)));
    }
    if(task.state!=='cancelled'){
      section.append(button(`填写/修订 ${gate}`,()=>editDecisionGate(task,gate,project)));
      if(card&&!card.stale&&card.confirmed_version!==card.version) section.append(button(`确认 ${gate}（仅保存）`,async()=>{
        try{await post(`/research-tasks/${id}/gates/${gate}`,{project_id:project,request_id:crypto.randomUUID(),expected_version:task.version,action:'confirm'});await inspectResearchTask(id,project);}catch(e){notice(e);}
      }));
    }
    body.append(section);
  }
  body.append(el('p','panel-note','G4 为人工分析记录，确认不会把工程测试通过升级为科学有效或假设成立。CPU 作业由独立评估给出限定范围的结论。'));
  body.append(el('h3','','CPU 实验作业'),el('p','panel-note','实验结果仅适用于冻结的数据版本、切分和协议：RLE 检验无损字节节省，A14 受限 P0 检验常数块 L2 证书与温缓存查询。作业完成不代表更广泛的研究范围已完成。'));
  body.append(button('刷新作业状态',()=>inspectResearchTask(id,project).catch(notice)));
  if(task.state==='ready'&&task.execution_basis_hash&&task.gates?.G3?.experiment_spec&&!jobs.some(job=>job.basis_hash===task.execution_basis_hash)){
    body.append(button('提交已确认的 CPU 实验…',()=>{
      modal('确认提交 CPU 实验',el('p','','将调用 .env 配置的 OpenCode 模型生成代码，产生模型接口费用；随后在本机 Docker 的无网络 CPU 环境进行工程验收和冻结数据实验。不设 token 上限。数据版本与契约参数以 G3 为准。'),[
        button('确认提交并开始',async()=>{try{await post(`/research-tasks/${id}/executions`,{project_id:project,request_id:crypto.randomUUID(),expected_version:task.version,basis_hash:task.execution_basis_hash});await inspectResearchTask(id,project);}catch(e){notice(e);}}),
        button('返回任务',()=>inspectResearchTask(id,project).catch(notice))]);
    }));
  }
  for(const job of jobs){
    const section=el('details'),labels={queued:'排队',running:'运行中',blocked:'需要处理',completed:'完成',cancelled:'已终止',stale:'历史结果未应用'};
    section.dataset.executionJob=job.id;
    section.append(el('summary','',`作业 ${job.id.slice(0,8)} · ${labels[job.status]||job.status} · ${job.current_basis?'当前契约':'历史契约'}`));
    section.append(el('p','task-text',`阶段：${job.stage} · 来源任务 v${job.source_task_version}`));
    if(job.error) section.append(el('p','error',job.error));
    if(job.worker_unresponsive) section.append(el('p','error','工作进程可能中断，可恢复核对；不会盲目重发未观察到响应的付费请求。'));
    if(job.result){
      const result=job.result;
      section.append(el('p','task-text',`作业交付：${taskLabel(result.delivery_status)}；科学有效性：${taskLabel(result.validity_status)}；假设：${taskLabel(result.hypothesis_outcome)}\n范围：${job.experiment_spec.dataset_id?'冻结真实整数数据版本 '+job.experiment_spec.dataset_hash:'合成整数压缩机制'}\n`+(job.experiment_spec.protocol==='a14_static_certificate_v1'?'A14 受限静态 P0；温缓存查询/逻辑读取，完整报告见 evaluation-report.json。非逐点 epsilon 正式矩阵。':`平均字节节省率：${result.evaluation.mean_saving===undefined?'不可用':(result.evaluation.mean_saving*100).toFixed(2)+'%'}；目标：${(job.experiment_spec.minimum_saving*100).toFixed(2)}%`)));
      section.append(el('p','panel-note',`下一轮建议（需新契约确认）：${result.next_iteration.reason}`));
      if(result.iteration_decision){
        const decision=result.iteration_decision;
        section.append(el('p','task-text',decision.signal==='stop_eligible'
          ?'本轮冻结目标已满足：可以停止迭代。此信号不代表更广科研目标已完成。'
          :'本轮进入反思：分析 bad case、记录人工评审，再形成新版本计划；不自动重复本次付费执行。'));
        if(decision.bad_case)section.append(el('p','panel-note',`${decision.bad_case.category} · ${decision.bad_case.explanation}`));
      }
      if(job.status==='completed'&&result.next_iteration.proposed_contract) section.append(button('从此结果创建下一轮待确认任务',async()=>{
        try{const next=await post('/research-tasks',{project_id:project,session_id:task.session_id||sid,request_id:crypto.randomUUID(),title:task.title+' · 下一轮机制检验',requested_scope:'bounded_iteration',parent_execution_id:job.id,
          card:{...task.card,understanding:'基于作业 '+job.id+' 的结果，检验新的成段整数分布；使用新种子与独立划分，不能外推真实数据或延迟。'}});await inspectResearchTask(next.id,project);}catch(e){notice(e);}
      }));
      for(const artifact of result.manifest){const link=el('a','',artifact.path);link.href='/api/v1/research-executions/'+job.id+'/artifact?'+new URLSearchParams({project_id:project,path:artifact.path});link.target='_blank';link.rel='noopener';section.append(link,el('br'));}
    }
    for(const [action,label] of [['recover','恢复/核对原作业'],['cancel','终止此作业']]) if(!['completed','cancelled','stale'].includes(job.status)) section.append(button(label,async()=>{try{await post(`/research-executions/${job.id}`,{project_id:project,action});await inspectResearchTask(id,project);}catch(e){notice(e);}}));
    body.append(section);
  }
  body.append(el('h3','','产物接收记录（用户提供，未经独立验证）'));
  for(const artifact of task.artifacts||[]){
    const row=el('details');row.append(el('summary','',`${artifact.title} · ${artifact.basis_hash===task.execution_basis_hash?'当前契约':'历史契约，不能用于当前目标验收'}`));
    row.append(el('p','task-text',`来源任务 v${artifact.source_task_version} · ${artifact.kind}\n内容 SHA256：${artifact.content_hash}\n${artifact.content}`));body.append(row);
  }
  body.append(el('h3','','当前采用的材料与记忆快照'));
  if (task.input_warning) body.append(el('p','error',task.input_warning));
  const inputs=task.inputs || {documents:[],profiles:[],correction:''};
  for(const doc of inputs.documents) body.append(el('p','task-text',`${doc.filename} · ${doc.content_hash.slice(0,12)}`));
  for(const p of inputs.profiles) body.append(el('p','task-text',`${p.profile_key} · v${p.version}\n${p.content}`));
  body.append(el('p','task-text',inputs.correction || '尚无任务纠正说明'));
  body.append(el('h3','','最近实际组装的讨论上下文（最多检查本会话最近 20 次）'));
  for(const snapshot of task.context_snapshots || []){
    const row=el('details');row.append(el('summary','',`任务 v${snapshot.task.version} · ${new Date(snapshot.at).toLocaleString()}`));
    row.append(el('p','task-text','采用画像：\n'+(snapshot.adopted_profiles.map(p=>p.profile_key+' v'+p.version+'：'+p.content).join('\n')||'无')));
    row.append(el('p','task-text','会话记忆 ID：'+(snapshot.memory_ids.join(', ')||'无')));
    row.append(el('p','task-text','采用材料：'+((snapshot.task.inputs.documents || []).map(d=>d.filename+' · '+d.content_hash.slice(0,12)).join('\n')||'无')));
    row.append(el('p','task-text','纠正说明：'+(snapshot.task.inputs.correction||'无')));
    if(snapshot.task.execution_result) row.append(el('p','task-text',`实验上下文：${snapshot.task.execution_result.job_id} · ${snapshot.task.execution_result.scope==='a14_bounded_static_p0_only'?'仅限 A14 常数块 L2 受限 P0':'仅限冻结整数压缩契约'} · ${taskLabel(snapshot.task.execution_result.evaluation.hypothesis_outcome)}`));
    row.append(el('p','panel-note','记录上下文组装，不代表调用成功、文件已阅读全文或科学结论已验证。'));body.append(row);
  }
  body.append(el('h3', '', '完整版本时间线'));
  for (const event of task.timeline) {
    const details = el('details'); details.append(el('summary','',`v${event.version} · ${taskLabel(event.kind)} · ${new Date(event.at).toLocaleString()}`));
    details.append(el('p', 'task-text', `卡片 v${event.snapshot.card_version} · ${taskLabel(event.snapshot.state)}\n目标：${event.snapshot.card.understanding}\n预算：${event.snapshot.card.budget}`));
    for (const [key,label] of [['evidence','来源（未经核验）'],['alternatives','备选与取舍'],['uncertainty','不确定性']])
      details.append(el('p','task-text',`${label}：\n${event.snapshot.card[key].join('\n') || '尚未填写'}`));
    for(const gate of ['G2','G3','G4']) if(event.snapshot.gates?.[gate]) details.append(el('pre','task-text',gate+'：'+JSON.stringify(event.snapshot.gates[gate],null,2)));
    body.append(details);
  }
  const footer = [];
  let changing = false;
  const act = (label, action) => {
    const requestId = crypto.randomUUID();
    return button(label, async () => {
      if (changing) return; changing = true; footer.forEach(b => b.disabled = true);
      try {
        await post(`/research-tasks/${id}`, {project_id:project, request_id:requestId, expected_version:task.version, action});
        if (state.session === sid && state.project === project) await inspectResearchTask(id, project);
      } catch (error) {
        notice(error.status === 409 ? '任务已变化，已加载最新版本，请重新核对。' : error);
        if (error.status === 409) await inspectResearchTask(id, project);
        else { changing = false; footer.forEach(b => b.disabled = false); }
      }
    });
  };
  if (task.state !== 'cancelled') {
    footer.push(button('材料、纠正与采用记忆',()=>editTaskInputs(task,project).catch(notice)));
    if(task.state==='ready') footer.push(button('用此任务讨论',()=>{
      if(task.session_id!==state.session){notice('请先切换到任务所属会话再讨论。');return;}
      setActiveTask({id:task.id,version:task.version});
      $('modal').close();notice('后续消息使用此任务版本；材料检索与科研画像限定为采用快照。');
    }));
    if (task.state === 'awaiting_confirmation') footer.push(act('确认此版目标（仅保存）', 'confirm'));
    footer.push(button('修改目标', () => taskEditor(task, sid, project)), act(task.state === 'paused' ? '继续（不自动执行）' : '暂停任务', task.state === 'paused' ? 'resume' : 'pause'));
    footer.push(button('终止任务…', () => {
      const warning = el('p', '', '终止后不可恢复，历史版本仍可查看。确定终止此研究任务？');
      modal('终止研究任务', warning, [button('返回', () => inspectResearchTask(id, project).catch(notice)), act('确认终止', 'cancel')]);
    }));
  }
  modal(task.title, body, footer);
}

async function editTaskInputs(task,project) {
  const sid=state.session;
  const [documents,profiles]=await Promise.all([api('/research-context/documents?'+new URLSearchParams({project_id:project})),api('/research-profile?'+new URLSearchParams({project_id:project,include_proposed:false}))]);
  if(state.session!==sid || state.project!==project)return;
  const inputs=task.inputs || {documents:[],profiles:[],correction:''},body=el('div'),docChoices=[],profileChoices=[];
  body.append(el('p','panel-note','先选择当前任务要采用的材料和记忆，再预览变化。替换文件时取消旧文件、选择新文件。原始文件保留；纠正仅在此任务讨论中生效。'));
  const addChoice=(parent,item,list,checked,label)=>{const row=el('label','task-choice'),input=el('input');input.type='checkbox';input.checked=checked;row.append(input,document.createTextNode(label));parent.append(row);list.push({id:item.id,input});};
  const docs=el('div');body.append(el('h3','','材料'),docs);
  for(const doc of documents)addChoice(docs,doc,docChoices,inputs.documents.some(d=>d.id===doc.id),doc.filename+' · '+doc.content_hash.slice(0,12));
  const upload=el('input');upload.type='file';upload.accept='.md,.txt,.pdf,.docx';upload.setAttribute('aria-label','上传任务补充材料');body.append(upload);
  upload.onchange=async()=>{const file=upload.files[0];if(!file)return;upload.disabled=true;try{
    const result=await uploadResearchContext(file,{project_id:project,session_id:task.session_id || ''},()=>{});
    if(!docChoices.some(d=>d.id===result.id))addChoice(docs,{id:result.id},docChoices,true,file.name+' · 已暂存，确认采用后生效');
    else docChoices.find(d=>d.id===result.id).input.checked=true;
    notice('材料已暂存；尚未修改任务，请预览后确认采用。');
  }catch(error){notice(error);}finally{upload.disabled=false;upload.value='';}};
  body.append(el('h3','','采用的已确认科研画像'));
  for(const p of profiles)addChoice(body,p,profileChoices,inputs.profiles.some(v=>v.id===p.id),`${p.profile_key} · v${p.version} · ${p.content}`);
  const correction=el('textarea');correction.value=inputs.correction;correction.maxLength=12000;correction.setAttribute('aria-label','任务纠正说明');body.append(el('p','','纠正说明（任务讨论时优先于冲突历史背景）'),correction);
  const preview=button('预览变更与影响',async()=>{preview.disabled=true;try{
    const proposal=await post(`/research-tasks/${task.id}/inputs/preview`,{project_id:project,request_id:crypto.randomUUID(),expected_version:task.version,document_ids:docChoices.filter(d=>d.input.checked).map(d=>d.id),profile_ids:profileChoices.filter(d=>d.input.checked).map(d=>d.id),correction:correction.value});
    if(state.session!==sid || state.project!==project)return;
    const view=el('div');
    for(const [key,label] of [['before','修改前'],['after','确认后将采用']]){
      const value=proposal[key];view.append(el('h3','',label));
      view.append(el('p','task-text',value.documents.map(d=>d.filename+' · '+d.content_hash.slice(0,12)).join('\n')||'无采用材料'));
      view.append(el('p','task-text',value.profiles.map(p=>p.profile_key+' v'+p.version+'：'+p.content).join('\n')||'无采用记忆'));
      view.append(el('p','task-text',value.correction||'无纠正说明'));
    }
    for(const impact of proposal.impact)view.append(el('p','',impact));
    const requestId=crypto.randomUUID(),apply=button(proposal.changed?'确认采用新版本':'保持当前版本',async()=>{apply.disabled=true;try{
      await post(`/research-tasks/${task.id}/inputs/apply`,{project_id:project,request_id:requestId,expected_version:task.version,proposal_id:proposal.id});
      if(state.activeTask?.id===task.id)setActiveTask(null);
      if(state.session===sid && state.project===project)await inspectResearchTask(task.id,project);
    }catch(error){notice(error.status===409?'预览已过期，请重新查看任务和差异。':error);apply.disabled=false;}},'primary');
    modal('核对任务输入变更',view,[button('返回修改',()=>editTaskInputs(task,project).catch(notice)),apply]);
  }catch(error){notice(error);}finally{preview.disabled=false;}});
  modal('材料、纠正与采用记忆',body,[preview]);
}
async function newSession() {
  const result = await post('/sessions', { ...scope(), title: '新对话' }); await loadSessions(); await selectSession(result.id); $('message-input').focus();
}
$('new-session').onclick = () => newSession().catch(notice); $('session-search').oninput = renderSessions;

function renderMessages() {
  $('welcome').hidden = state.messages.some(m => ['user', 'assistant'].includes(m.role) && m.content);
  const list = $('messages'); list.replaceChildren();
  for (const m of state.messages) {
    if (!['user', 'assistant'].includes(m.role) || !m.content) continue;
    const article = el('article', 'message ' + m.role); const avatar = el('div', 'message-avatar');
    if (m.role === 'assistant') avatar.innerHTML = brand; else avatar.textContent = state.user.slice(0, 1).toUpperCase();
    const body = el('div', 'message-body'); body.append(el('span', 'message-author', m.role === 'assistant' ? 'ResearchClaw' : '你'), markdown(String(m.content)));
    if (m.role === 'assistant') body.append(button('复制', () => navigator.clipboard.writeText(m.content).then(() => notice('已复制')).catch(notice), 'copy-button'));
    article.append(avatar, body); list.append(article);
  }
  scrollBottom();
}
function scrollBottom() { requestAnimationFrame(() => { $('conversation-scroll').scrollTop = $('conversation-scroll').scrollHeight; }); }
function busy() { $('send').disabled = !!state.run || state.submitting || !state.session || !!state.detail?.read_only; $('stop-run').hidden = !state.run; }
$('message-input').oninput = () => { $('message-input').style.height = 'auto'; $('message-input').style.height = Math.min(180, $('message-input').scrollHeight) + 'px'; };
$('message-input').onkeydown = event => { if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); $('composer').requestSubmit(); } };
for (const b of document.querySelectorAll('[data-prompt]')) b.onclick = () => { $('message-input').value = b.dataset.prompt; $('message-input').dispatchEvent(new Event('input')); $('message-input').focus(); };
$('research-mode').onchange = event => { state.researchMode = event.target.value; };
$('composer').onsubmit = async event => {
  event.preventDefault(); const text = $('message-input').value.trim(); if (!text || state.run || state.submitting || state.detail?.read_only) return;
  const sid = state.session; state.submitting = true; busy();
  try {
    const result = await post('/chat', { ...scope(), session_id: sid, message: text, mode: state.researchMode,
      ...(state.activeTask ? {task_id:state.activeTask.id,task_version:state.activeTask.version} : {}) });
    if (state.session === sid) { $('message-input').value = ''; $('message-input').dispatchEvent(new Event('input')); state.messages.push({ role: 'user', content: text }); renderMessages(); state.run = result.run_id; watchRun(result.run_id, sid); }
  } catch (e) { notice(e); } finally { state.submitting = false; busy(); }
};
const watchers = new Map();
async function watchRun(rid, sid) {
  if (watchers.has(rid)) return; watchers.set(rid, true); busy();
  let cycles = 0;
  try {
    while (state.user && state.session === sid && state.run === rid) {
      const result = await api(`/runs/${rid}`);
      if (result.status !== 'running') {
        state.run = null; const detail = await api(`/sessions/${sid}?` + query()); if (state.session !== sid) break;
        state.messages = detail.messages; state.detail = detail; renderMessages(); $('run-status').hidden = true;
        await refresh(); await loadSources(rid, sid);
        if (result.status !== 'completed') {
          if (result.error) notice(result.error);
          if (result.error?.startsWith('论文下载失败')) { $('run-status').hidden = false; $('run-status').replaceChildren(el('span', '', '下载没有完成。可更换公开链接重新提出下载，或手动上传 PDF；不会自动重放。')); }
          else showRecovery(rid, sid);
        }
        else if (detail.title === '新对话') suggestTitle(sid, true).catch(() => {});
        break;
      }
      $('run-status').hidden = false; $('run-status').replaceChildren(el('span', 'spinner'), el('span', '', '正在理解问题与检查证据…'));
      if (cycles++ % 3 === 0) {
        try { const graph = await api(`/runs/${rid}/graph?` + query()); if (state.session !== sid) break;
          const nodes = graph.graph.nodes || []; $('run-status').append(el('small', '', `${graph.model_calls} 次推理 · ${graph.tool_calls} 次工具调用${nodes.length ? ' · ' + nodes.filter(n => n.status === 'accepted').length + '/' + nodes.length + ' 项已核验' : ''}`));
        } catch { /* Journal not yet created; the run status remains authoritative. */ }
      }
      await new Promise(resolve => setTimeout(resolve, 1400));
    }
  } catch (e) {
    if (state.session === sid) { notice(e); $('run-status').hidden = false; $('run-status').replaceChildren(el('span', '', '连接中断。已发送的问题仍保存在会话中。'), button('重新连接', () => { watchers.delete(rid); watchRun(rid, sid); }, 'text-button')); }
  } finally { watchers.delete(rid); busy(); }
}
function showRecovery(rid, sid) {
  $('run-status').hidden = false; $('run-status').replaceChildren(el('span', '', '上轮未完成。可以继续追问，或尝试从检查点恢复。'), button('尝试恢复', async () => {
    try { const r = await post(`/runs/${rid}/recover?` + query()); if (state.session === sid) { state.run = r.run_id; watchRun(r.run_id, sid); } } catch (e) { notice(e); }
  }, 'text-button'));
}
$('stop-run').onclick = async () => { try { await post(`/runs/${state.run}/cancel`); notice('已请求停止；正在进行的模型调用结束后生效。'); } catch (e) { notice(e); } };

async function loadSources(rid, sid) {
  try { const sources = await api(`/runs/${rid}/sources?` + query()); if (state.session !== sid || !sources.length) return;
    const last = [...$('messages').querySelectorAll('.assistant .message-body')].at(-1); if (!last) return;
    last.querySelector('.sources')?.remove(); const details = el('details', 'sources'); details.append(el('summary', '', `查看本轮读取的 ${sources.length} 条原文证据`));
    details.append(el('p', 'muted', '这些是实际读取的来源；不代表每条都被最终答案引用或支持全部结论。'));
    for (const source of sources) { const box = el('div', 'source-card'); const link = el('a', '', source.title || source.paper_title || source.paper_id); link.href = '/api/v1/library/paper?' + query({ paper_id: source.paper_id }); link.target = '_blank'; link.rel = 'noopener'; box.append(link, el('small', '', `PDF 第 ${source.page || '?'} 页 · ${source.section || '章节未识别'} · ${source.chunk_id}`)); if (source.source_type === 'bibliography') box.append(el('small', 'muted', '参考文献条目：仅证明名称与引用位置，未验证被引论文的内容。')); box.append(el('p', '', source.text || '')); details.append(box); }
    last.append(details);
  } catch { /* Answers are still visible if original evidence cannot be loaded. */ }
}

async function refresh() {
  if (!state.user || !state.session || state.refreshBusy) return; state.refreshBusy = true; const sid = state.session;
  try {
    const [library, actions] = await Promise.all([api('/library?' + query({ session_id: sid })), api(`/sessions/${sid}/actions?` + query())]);
    if (state.session !== sid) return; state.library = library; state.actions = actions; renderLibrary(); renderActions();
  } catch (e) { if (e.status === 401) { state.user = null; state.run = null; $('shell').hidden = true; $('auth-screen').hidden = false; notice('登录已过期，请重新登录'); } else notice(e); }
  finally { state.refreshBusy = false; }
}
function openLibrary() { $('paper-panel').hidden = false; refresh(); }
$('open-research-profile').onclick = () => openResearchProfile().catch(notice);
async function openResearchProfile() {
  const [documents, profile] = await Promise.all([api('/research-context/documents?' + query()), api('/research-profile?' + query({ history: true }))]);
  const body = el('div', 'settings research-profile-panel');
  body.append(el('p', 'muted', '长观点是你的私有研究背景，不是论文证据。科研画像只在你确认后跨会话生效，旧版本保留以便追溯。'));
  const uploadButton = button('上传长对话／研究背景文件', () => $('research-context-input').click(), 'primary small'); body.append(uploadButton);
  const documentList = el('div', 'profile-list');
  for (const document of documents) documentList.append(el('p', 'profile-entry', `${document.filename} · ${document.characters.toLocaleString()} 字符 · ${document.content_hash.slice(0, 12)}`));
  if (!documents.length) documentList.append(el('p', 'empty-small', '尚未上传研究背景。支持 MD、TXT、DOCX、文本 PDF 和 ChatGPT 对话 JSON；与论文知识库分别维护，历史助手回答不作为论文证据。'));
  body.append(el('h3', '', '研究背景文件'), documentList);
  const active = profile.filter(item => item.status === 'active'); const proposed = profile.filter(item => item.status === 'proposed');
  body.append(el('h3', '', '已确认科研画像'));
  for (const item of active) {
    const row=el('section','profile-entry',`${item.category} · ${item.profile_key} · v${item.version}\n${item.content}`);
    row.append(button('停用此记忆',()=>manageProfile(item,'disable').catch(notice)));
    row.append(button('修改为新版本',()=>manageProfile(item,'revise').catch(notice)));
    body.append(row);
  }
  if (!active.length) body.append(el('p', 'empty-small', '尚无已确认画像。可从下方手工建立初始或当前 Idea。'));
  for (const item of proposed) { const row = el('section', 'profile-entry'); row.append(el('p', '', `${item.category} · ${item.profile_key}\n${item.content}`), button('确认并跨会话使用', async () => { await post(`/research-profile/${item.id}`, { ...scope(), action: 'confirm' }); await openResearchProfile(); }, 'primary small'), button('删除候选', async () => { await post(`/research-profile/${item.id}`, { ...scope(), action: 'delete' }); await openResearchProfile(); }, 'small')); body.append(row); }
  const versioned = profile
    .sort((a,b) => String(b.created_at || '').localeCompare(String(a.created_at || '')));
  const timeline = el('div', 'profile-timeline');
  for (const item of versioned) {
    const row = el('section', `profile-entry profile-version ${item.status}`);
    const parsed = typeof item.created_at === 'number' ? new Date(item.created_at * 1000) : new Date(item.created_at);
    const when = item.created_at && !Number.isNaN(parsed.getTime()) ? parsed.toLocaleString('zh-CN') : '时间未记录';
    row.append(el('b', '', `${item.category} · ${item.profile_key} · v${item.version}`),
      el('small', '', `${({active:'正在使用',proposed:'待确认',superseded:'已被新版替代',deleted:'已停用'})[item.status] || item.status} · ${when} · ${item.method}`), el('p', '', item.content));
    timeline.append(row);
  }
  if (!versioned.length) timeline.append(el('p', 'empty-small', '尚无 Idea 或实验版本。'));
  body.append(el('h3', '', '科研画像版本历史（含停用）'), timeline);
  const category = el('select'); for (const value of ['initial_idea','current_idea','constraint','experiment_design','experiment_result','research_decision','coding_handoff']) { const option=el('option','',value); option.value=value; category.append(option); }
  const key=el('input'); key.placeholder='稳定键，例如 a14-main-idea'; const content=el('textarea'); content.placeholder='只写已确认的 Idea、实验设计或代表性结果；不要把推测写成结果。'; content.maxLength=12000;
  body.append(el('h3','','新增已确认画像'),category,key,content,button('保存为跨会话画像',async()=>{ await post('/research-profile',{...scope(),category:category.value,key:key.value,content:content.value,source_session:state.session,explicit:true}); await openResearchProfile(); },'primary small'));
  modal('研究背景与科研画像',body,[button('关闭',()=>$('modal').close())]);
}
async function manageProfile(item,action){
  const sid=state.session,project=state.project;
  modal('正在加载记忆影响',el('p','','正在检查当前记忆版本与受影响任务…'));
  const impact=await api(`/research-profile/${item.id}/impact?`+new URLSearchParams({project_id:project}));
  if(state.session!==sid || state.project!==project)return;
  const view=el('div');view.append(el('p','task-text',`当前内容（v${item.version}）：\n${item.content}`),el('p','',impact.note));
  view.append(el('h3','','当前受影响任务'));
  for(const task of impact.affected_tasks)view.append(el('p','',`${task.title} · v${task.version}`));
  if(!impact.affected_tasks.length)view.append(el('p','','没有任务采用此记忆；普通会话之后的画像读取也将更新。'));
  const text=el('textarea');text.value=item.content;if(action==='revise')view.append(text);
  const save=button(action==='revise'?'保存新版本':'确认停用记忆',async()=>{save.disabled=true;try{
    if(action==='revise')await post(`/research-profile/${item.id}/revise`,{project_id:project,content:text.value});
    else await post(`/research-profile/${item.id}`,{project_id:project,action:'delete'});
    if(state.session===sid && state.project===project)await openResearchProfile();
  }catch(error){notice(error);save.disabled=false;}},'primary');
  modal(action==='revise'?'修改科研画像':'核对停用记忆的影响',view,[save]);
}
$('research-context-input').onchange = async event => {
  const file=event.target.files[0]; if (!file) return;
  try { const result=await uploadResearchContext(file,{...scope(),session_id:state.session},()=>{}); notice(`研究背景已保存：${result.characters} 字符，${result.chunks} 个可检索片段`); await openResearchProfile(); }
  catch(error){ notice(error); } finally { event.target.value=''; }
};
$('open-library').onclick = $('header-library').onclick = openLibrary; $('close-library').onclick = () => { $('paper-panel').hidden = true; };
$('refresh-library').onclick = () => refresh(); $('attach').onclick = () => $('file-input').click();
$('paper-drop').onclick = () => $('file-input').click(); $('paper-drop').onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file-input').click(); } };
$('paper-drop').ondragover = event => { event.preventDefault(); $('paper-drop').classList.add('dragover'); }; $('paper-drop').ondragleave = () => $('paper-drop').classList.remove('dragover');
$('paper-drop').ondrop = event => { event.preventDefault(); $('paper-drop').classList.remove('dragover'); upload(event.dataTransfer.files); };
$('file-input').onchange = event => upload(event.target.files);
async function upload(files) {
  if (state.versionSwitching) { notice('正在切换测试版本，请完成后再上传。'); return; }
  if (state.uploading || !state.session) return; state.uploading = true; openLibrary(); const sid = state.session;
  try {
    for (const file of [...files]) {
      if (!file.name.toLowerCase().endsWith('.pdf') || !file.size || file.size > 20 * 1024 * 1024) { notice(`${file.name}：仅支持非空 PDF，每篇 ≤20 MiB`); continue; }
      const strip = $('upload-strip'); strip.hidden = false; strip.replaceChildren(el('span', '', `正在上传 ${file.name}`)); const progress = document.createElement('progress'); progress.max = 100; progress.value = 0; strip.append(progress);
      await uploadFile(file, { ...scope(), session_id: sid }, value => { progress.value = value; });
      await refresh();
    }
    notice('文件已暂存。请在论文面板核对后点击“确认入库”。');
  } catch (e) { notice(e); } finally { state.uploading = false; $('upload-strip').hidden = true; $('file-input').value = ''; }
}
function bar(label, value) { const wrap = el('div', 'progress-row'); const line = el('div', 'progress-label'); line.append(el('span', '', label), el('span', '', `${Math.round(value || 0)}%`)); const p = document.createElement('progress'); p.max = 100; p.value = value || 0; wrap.append(line, p); return wrap; }
function duration(seconds) { if (seconds == null) return '估算中'; return seconds < 60 ? `${Math.round(seconds)} 秒` : `${Math.floor(seconds / 60)} 分 ${Math.round(seconds % 60)} 秒`; }
function renderLibrary() {
  const data = state.library; if (!data) return;
  document.querySelector('.paper-panel details').open = true;
  $('sidebar-count').textContent = `${data.paper_count} 篇可检索论文`;
  $('library-stats').replaceChildren();
  let versionBox = $('test-version-controls');
  if (!versionBox) { versionBox = el('div', 'panel-note'); versionBox.id = 'test-version-controls'; $('library-stats').after(versionBox); }
  const testing = data.test_version?.status === 'active';
  versionBox.replaceChildren(el('p', '', testing ? '测试版本已开启：新论文进入独立增量索引，可撤销。' : '试用扩库前可开启测试版本，原库保留。'));
  const toggleVersion = button(testing ? '一键撤销测试新增…' : '开启可撤销测试版本', async () => {
    state.versionSwitching = true; toggleVersion.disabled = true;
    try {
      if (!testing) { await post('/library/test-version/start', { ...scope(), session_id: state.session }); await refresh(); notice('已开启测试版本；后续确认入库进入独立测试索引。'); return; }
      const sid = state.session;
      const preview = await post('/library/test-version/prepare-rollback', { ...scope(), session_id: sid });
      const body = el('div'); body.append(el('p', '', preview.note), el('p', '', `本轮新增 ${preview.files_to_archive.length} 个上传文件将归档。会话和原有论文不会删除。`));
      const yes = button('确认撤销测试版本', async () => { yes.disabled = true; try { await post('/library/test-version/rollback', { ...scope(), session_id: sid, confirmation_token: preview.confirmation_token }); $('modal').close(); await refresh(); notice('测试版本已撤销，新论文退出检索；原库保留。'); } catch (e) { notice(e); yes.disabled = false; } }, 'primary');
      modal('撤销测试新增论文', body, [button('取消', () => $('modal').close()), yes]);
    } catch (e) { notice(e); }
    finally { state.versionSwitching = false; toggleVersion.disabled = false; }
  }, 'text-button');
  toggleVersion.id = 'toggle-test-version'; toggleVersion.disabled = state.uploading || !!state.run || data.jobs.some(j => ['queued', 'running'].includes(j.status)); versionBox.append(toggleVersion);
  for (const [value, label] of [[data.paper_count, '可检索论文'], [data.documents.filter(d => !d.indexed).length, '待核对文件'], [data.capacity, '论文容量上限']]) { const n = el('div'); n.append(el('strong', '', value), el('small', '', label)); $('library-stats').append(n); }
  $('documents').replaceChildren();
  for (const d of data.documents) {
    const n = el('div', 'document-row'); const text = el('div'); text.append(el('b', '', d.name), el('small', '', `${(d.bytes / 1024 / 1024).toFixed(2)} MiB · ${d.indexed ? '同哈希论文已在库中' : d.supported ? '已上传，等待确认' : '此入口仅构建 PDF'}`));
    const a = el('a', 'text-button', '查看'); a.href = '/api/v1/workbench/file?' + query({ document: d.document }); a.target = '_blank'; a.rel = 'noopener'; n.append(text, a); $('documents').append(n);
  }
  if (!data.documents.length) $('documents').append(el('p', 'empty-small', '还没有上传论文。也可以在对话中请求查找开放论文。'));
  const active = data.jobs.find(j => ['queued', 'running'].includes(j.status));
  $('job-dot').hidden = !active; $('ingest').disabled = !!active || state.uploading || !data.documents.some(d => !d.indexed && d.supported);
  $('jobs').replaceChildren();
  for (const job of data.jobs.filter(j => j.kind === 'rag-publication').slice(0, 8)) {
    const box = el('section', 'job-card ' + job.status); box.append(el('b', '', job.publication_active === false ? '测试版本已撤销 · 该批论文已退出当前检索' : job.stage));
    box.append(el('small', '', `${job.completed_files}/${job.total_files} 份文件 · 已用 ${duration(job.elapsed_seconds)}`));
    box.append(bar('论文解析', job.parse_progress), bar('知识库构建与发布', job.build_progress));
    if (['queued', 'running'].includes(job.status)) { const eta = el('small', 'muted', `预计剩余：${duration(job.eta_seconds)}`); eta.title = job.eta_basis; box.append(eta); }
    if (job.document) { const document = data.documents.find(d => d.document.endsWith('/' + job.document)); box.append(el('small', 'muted', '当前文件：' + (document?.name || job.document))); }
    if (job.error) box.append(el('p', 'error', job.error));
    if (job.summary) box.append(el('p', 'job-summary', `本次编码 ${job.summary.papers_encoded} 篇 / ${job.summary.vectors_encoded} 个向量；复用 ${job.summary.papers_reused} 篇 / ${job.summary.vectors_reused} 个向量。`));
    if (job.rejected_papers?.length) box.append(el('p', 'error', `${job.rejected_papers.length} 篇质量不达标，未发布，请修复原文后重试。`));
    $('jobs').append(box);
  }
  if (!$('jobs').children.length) $('jobs').append(el('p', 'empty-small', '确认论文入库后，显示真实解析、向量化与发布进度。'));
  const activeBox = $('active-job'); activeBox.hidden = !active;
  if (active) { activeBox.replaceChildren(el('span', 'spinner'), el('span', '', active.stage + ' · ' + (active.build_progress ?? 0) + '%'), button('查看进度', openLibrary, 'text-button')); }
  renderPapers();
}
function renderPapers() {
  const list = $('papers'); list.replaceChildren(); const term = $('paper-filter').value.toLowerCase();
  const unique = new Map(); for (const p of state.library?.papers || []) if (!unique.has(p.content_hash)) unique.set(p.content_hash, p);
  const visible = [...unique.values()].filter(p => p.title.toLowerCase().includes(term));
  document.querySelector('.paper-panel details summary').textContent = `当前可检索论文（${visible.length}/${unique.size}）`;
  for (const p of visible) { const n = el('div', 'paper-row'); const a = el('a', '', p.title); a.href = '/api/v1/library/paper?' + query({ paper_id: p.paper_id }); a.target = '_blank'; a.rel = 'noopener'; n.append(a, el('small', '', `${p.scope === 'project' ? '本项目新增' : '已有文献库'} · 文本质量 ${p.quality_status}`)); list.append(n); }
  if (!visible.length) list.append(el('p', 'empty-small', term ? '没有匹配该标题的论文。' : '当前项目尚无可检索论文。'));
}
$('paper-filter').oninput = renderPapers;
$('ingest').onclick = async () => { try { const result = await post('/library/propose-ingest', { ...scope(), session_id: state.session }); await refresh(); await inspectAction(result.action_id); } catch (e) { notice(e); } };
function renderActions() {
  const target = $('action-cards'); target.replaceChildren();
  const labels = { download_pdf: '下载论文', ingest_documents: '增量构建知识库', implement_experiment: '提交编码 / 实验实现', prepare_time_series_dataset: '准备公开时间序列' };
  for (const action of state.actions.filter(a => a.status === 'pending')) { const n = el('div', 'action-card'); n.append(el('span', 'action-badge', '需要你确认'), el('b', '', labels[action.action] || action.action), el('p', '', action.reason), button('查看并决定', () => inspectAction(action.id).catch(notice), 'primary small')); target.append(n); }
}
function modal(title, content, footer = []) { $('modal-title').textContent = title; $('modal-body').replaceChildren(content); $('modal-footer').replaceChildren(...footer); if (!$('modal').open) $('modal').showModal(); }
$('close-modal').onclick = () => $('modal').close();
async function inspectAction(id) {
  const preview = await post(`/actions/${id}/prepare?` + query()); const sid = state.session;
  const body = el('div'); body.append(el('p', '', preview.reason));
  const args = el('pre', 'confirmation-payload', JSON.stringify(preview.arguments, null, 2)); body.append(args);
  if (preview.action === 'ingest_documents') { body.append(el('p', '', '本次将检查上传目录中的 PDF，仅处理未编码的论文；相同哈希去重、已有向量复用。入库成功后，同项目其他会话可检索这些论文。')); const ul = el('ul'); for (const d of state.library?.documents.filter(d => !d.indexed && d.supported) || []) ul.append(el('li', '', d.name)); body.append(ul); }
  if (preview.action === 'download_pdf') body.append(el('p', '', '仅下载暂存，不自动入库。下载成功后还需核对并确认构建知识库。'));
  if (preview.action === 'prepare_time_series_dataset') body.append(el('p', '', '从公开目录下载并校验单组时间序列，保留原始单位。仅准备数据，不启动压缩或查询实验。'));
  if (preview.action === 'implement_experiment') body.append(el('p', 'error', '这会调用已有编码实现适配器并消耗资源。工程验证不等于论文实验成功，请核对冻结的实验合同。'));
  body.append(el('small', 'muted', '确认仅对当前参数与当前会话状态有效，5 分钟后过期。取消不会执行。'));
  const confirm = button('确认执行', async () => { confirm.disabled = true; try { const r = await post(`/actions/${id}/confirm`, { ...scope(), confirmation_token: preview.confirmation_token }); $('modal').close(); if (state.session === sid) { state.run = r.run_id; watchRun(r.run_id, sid); } await refresh(); } catch (e) { notice(e); confirm.disabled = false; } }, 'primary');
  modal('核对操作 · 由你决定', body, [button('拒绝此操作', async () => { try { await post(`/actions/${id}/reject?` + query()); $('modal').close(); await refresh(); } catch (e) { notice(e); } }), button('稍后决定', () => $('modal').close()), confirm]);
}

async function suggestTitle(sid, automatic = false) {
  const suggestion = await post(`/sessions/${sid}/suggest-title`, scope());
  const current = state.sessions.find(s => s.id === sid);
  if (automatic && current?.title !== '新对话') return;
  await post(`/sessions/${sid}`, { ...scope(), title: suggestion.title }); await loadSessions();
  if (state.session === sid) $('session-title').textContent = suggestion.title;
  return suggestion.title;
}
$('session-settings').onclick = async () => {
  const sid = state.session; if (!sid) return;
  try {
    const [detail, memories] = await Promise.all([api(`/sessions/${sid}?` + query()), api('/memories?' + query({ session_id: sid }))]);
    const body = el('div', 'settings');
    const label = el('label', '', '会话名称'); const title = el('input'); title.value = detail.title; title.maxLength = 120; title.id = 'rename-input'; label.append(title); body.append(label);
    const controls = el('div', 'settings-actions'); controls.append(button('保存名称', async () => { try { await post(`/sessions/${sid}`, { ...scope(), title: title.value.trim() || '新对话' }); await loadSessions(); if (state.session === sid) $('session-title').textContent = title.value; notice('名称已保存'); } catch (e) { notice(e); } }), button('让 AI 取名', async () => { try { const r = await post(`/sessions/${sid}/suggest-title`, scope()); title.value = r.title; notice('已生成建议名称，点击保存后生效'); } catch (e) { notice(e); } })); body.append(controls);
    const memoLabel = el('label', '', '当前会话约束与笔记'); const memo = el('textarea'); memo.id = 'memory-input'; memo.maxLength = 8000; memo.value = detail.memory || ''; memo.placeholder = '例如：只讨论逐点最大绝对误差；基线先不执行。'; memoLabel.append(memo); body.append(memoLabel, button('保存会话笔记', async () => { try { await post(`/sessions/${sid}`, { ...scope(), memory: memo.value }); notice('笔记已保存，仅本会话使用'); } catch (e) { notice(e); } }));
    const details = el('details'); details.append(el('summary', '', '查看当前研究状态'), el('pre', 'state-preview', JSON.stringify(detail.state, null, 2))); body.append(details);
    for (const m of memories.filter(m => m.status === 'proposed')) { const row = el('div', 'memory-proposal'); row.append(el('p', '', m.content), button('采纳这条记忆', async () => { try { await post(`/memories/${m.id}`, { ...scope(), action: 'confirm' }); row.remove(); notice('已采纳，仅本会话可用'); } catch (e) { notice(e); } })); body.append(row); }
    body.append(el('p', 'muted', '新会话不读取本会话的私有记忆。论文知识库可复用；删除会话会删除其关联记忆，保留论文。项目中的研究任务及其决策历史也会保留。'));
    body.append(button('删除此会话…', () => deleteSession(sid).catch(notice), 'danger'));
    modal('管理当前会话', body, [button('完成', () => $('modal').close())]);
  } catch (e) { notice(e); }
};
async function deleteSession(sid) {
  // Project task history is independent of conversational memory.
  const preview = await post(`/sessions/${sid}/prepare-delete`, scope());
  const body = el('div'); body.append(el('p', '', '确认删除此会话及其关联记忆？删除后其他会话不能再召回这些记忆。论文知识库与项目研究任务、决策历史保留。'), el('pre', 'confirmation-payload', JSON.stringify(preview.impact, null, 2)));
  const confirm = button('确认删除会话与记忆', async () => { confirm.disabled = true; try { await post(`/sessions/${sid}`, { ...scope(), delete: true, confirmation_token: preview.token }); $('modal').close(); await loadSessions(); const next = state.sessions.find(s => !s.archived); if (next) await selectSession(next.id); else await newSession(); } catch (e) { notice(e); confirm.disabled = false; } }, 'danger');
  modal('删除会话 · 二次确认', body, [button('取消', () => $('modal').close()), confirm]);
}
$('toggle-sidebar').onclick = () => { if (innerWidth < 900) $('sidebar').classList.toggle('mobile-open'); else $('shell').classList.toggle('sidebar-collapsed'); }; $('close-sidebar').onclick = () => $('sidebar').classList.remove('mobile-open');
async function openAdmin() {
  const [users, alerts] = await Promise.all([api('/admin/users'), api('/admin/gateway-alerts')]);
  const body = el('div', 'admin-console');
  const pending = alerts.filter(item => item.state === 'pending');
  body.append(el('p', 'muted', `普通用户 ${users.filter(item => item.role === 'user').length} 人；待处理网关告警 ${pending.length} 条。限制由后端执行，修改后立即生效。`));
  const userList = el('div', 'admin-user-list');
  for (const user of users) {
    const row = el('section', 'admin-user');
    const heading = el('div', 'admin-user-heading');
    heading.append(el('b', '', user.user_id), el('small', '', `${user.role === 'admin' ? '管理员' : '普通用户'} · 今日 ${user.requests_today}/${user.daily_request_limit} 次`));
    const status = el('select');
    for (const value of ['active', 'suspended']) { const option = el('option', '', value === 'active' ? '允许使用' : '禁止使用'); option.value = value; option.selected = user.status === value; status.append(option); }
    status.disabled = user.role === 'admin';
    const daily = el('input'); daily.type = 'number'; daily.min = '1'; daily.value = user.daily_request_limit; daily.title = '每日请求额度';
    const capacity = el('input'); capacity.type = 'number'; capacity.min = '1'; capacity.value = user.bucket_capacity; capacity.title = '令牌桶容量';
    const refill = el('input'); refill.type = 'number'; refill.min = '0.1'; refill.step = '0.1'; refill.value = user.refill_per_minute; refill.title = '每分钟补充令牌';
    const save = button('保存', async () => {
      save.disabled = true;
      try { await post(`/admin/users/${encodeURIComponent(user.user_id)}`, { status: status.value, daily_request_limit: Number(daily.value), bucket_capacity: Number(capacity.value), refill_per_minute: Number(refill.value) }); notice('用户策略已生效'); }
      finally { save.disabled = false; }
    }, 'primary small');
    const controls = el('div', 'admin-policy'); controls.append(status, daily, capacity, refill, save);
    row.append(heading, controls); userList.append(row);
  }
  body.append(userList);
  if (pending.length) body.append(el('h3', '', '待批准的高并发限制'));
  for (const alert of pending) {
    const row = el('section', 'admin-alert');
    row.append(el('p', '', `${alert.user_id} 在并发度 ${alert.observed_concurrency} 时触发告警。建议日额度 ${alert.suggested_daily_limit}，桶容量 ${alert.suggested_bucket_capacity}。`));
    const actions = el('div');
    actions.append(button('批准限制', async () => { await post(`/admin/gateway-alerts/${alert.id}/decision`, { approve: true }); await openAdmin(); }, 'primary small'), button('驳回', async () => { await post(`/admin/gateway-alerts/${alert.id}/decision`, { approve: false }); await openAdmin(); }, 'small'));
    row.append(actions); body.append(row);
  }
  modal('用户与流量管理', body, [button('关闭', () => $('modal').close())]);
}
$('logout').onclick = async () => { try { await post('/auth/logout'); state.user = null; state.run = null; state.epoch++; location.reload(); } catch (e) { notice(e); } };
setInterval(() => { if (state.user) refresh(); }, 2500);
// Durable cursor survives client disconnects. Refresh only an open task view,
// never a user's G1–G4 edit form or an expanded artifact preview.
setInterval(async()=>{
  if(!state.user||executionPollBusy)return;
  executionPollBusy=true;
  const key=`researchclaw-execution-events:${state.user}:${state.project}`;
  try{
    const result=await api('/research-execution-events?'+query({after:Number(localStorage.getItem(key)||0)}));
    if(result.events.length){
      const latest=result.events.at(-1);localStorage.setItem(key,String(latest.seq));
      const terminal=result.events.filter(event=>['execution.completed','execution.blocked','execution.interrupted','execution.stale'].includes(event.event));
      if(terminal.length)notice('科研作业状态已更新，可在研究任务中查看结果或中断原因。');
      if(executionWatch&&executionWatch.project===state.project&&$('modal').open&&$('modal-body').querySelector('[data-execution-status]')){
        const open=[...$('modal-body').querySelectorAll('details[open]')].map(node=>node.dataset.executionJob||node.querySelector('summary')?.textContent);
        await inspectResearchTask(executionWatch.id,executionWatch.project);
        for(const node of $('modal-body').querySelectorAll('details'))if(open.includes(node.dataset.executionJob||node.querySelector('summary')?.textContent))node.open=true;
      }
    }
  }catch(error){if(error.status===401)executionWatch=null;}
  finally{executionPollBusy=false;}
},2000);
api('/auth/me').then(r => boot(r.user_id)).catch(e => { state.user = null; $('shell').hidden = true; $('auth-screen').hidden = false; if (e.status !== 401) notice(e); });
