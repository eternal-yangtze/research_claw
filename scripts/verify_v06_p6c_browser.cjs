/* P6-C process and browser release acceptance. Makes exactly one model-backed chat call. */
const { chromium } = require('../frontend/node_modules/playwright');
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

const root = path.resolve(__dirname, '..');
const out = path.join(root, 'self-revisev0.6/artifacts/p6c-release-r1');
const workspace = path.join(root, 'self-revisev0.6/workspace/p6c-release-r1/web');
fs.mkdirSync(out, { recursive: true });
const log = fs.openSync(path.join(out, 'services.log'), 'w');
const envText = fs.readFileSync(path.join(root, 'config/runtime/.env.web'), 'utf8');
const invite = envText.match(/^RESEARCHCLAW_WEB_PASSWORD=(.*)$/m)?.[1]?.trim();
assert.ok(invite, 'RESEARCHCLAW_WEB_PASSWORD is required in .env.web');
const env = { ...process.env, RESEARCHCLAW_INFERENCE_PROFILE: 'api_enhanced', RESEARCHCLAW_NEURAL_BACKEND: 'local_cpu', RESEARCHCLAW_ALLOW_LEGACY_LOGIN: '0', RESEARCHCLAW_FRONTEND_ORIGINS: 'http://127.0.0.1:5173' };
const backend = spawn(path.join(root, '.venv/Scripts/python.exe'), ['-B', 'scripts/serve_backend.py', '--port', '8011', '--workspace', workspace], { cwd: root, env, windowsHide: true, stdio: ['ignore', log, log] });
const frontend = spawn('npm.cmd', ['run', 'dev'], { cwd: path.join(root, 'frontend'), env: { ...env, RESEARCHCLAW_API_TARGET: 'http://127.0.0.1:8011' }, windowsHide: true, stdio: ['ignore', log, log], shell: true });
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function ready(url) { for (let i = 0; i < 160; i++) { try { if ((await fetch(url)).ok) return; } catch {} await sleep(250); } throw Error(`service not ready: ${url}`); }
async function stop(child) { if (!child || child.exitCode !== null) return; child.kill(); await Promise.race([new Promise(r => child.once('exit', r)), sleep(8000)]); if (child.exitCode === null) child.kill('SIGKILL'); }

(async () => {
  let browser;
  const result = { release: 'v0.6-p6c', profile: 'api_enhanced', model_calls_planned: 1, checks: {} };
  try {
    await ready('http://127.0.0.1:8011/api/v1/health');
    await ready('http://127.0.0.1:5173');
    browser = await chromium.launch({ executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: true });
    const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
    page.setDefaultTimeout(90000);
    const pageErrors = []; page.on('pageerror', error => pageErrors.push(error.message));
    await page.goto('http://127.0.0.1:5173');
    const user = `p6c_${Date.now()}`; const password = 'P6cRelease!2026';
    await page.click('#show-register'); await page.fill('#user', user); await page.fill('#password', password); await page.fill('#invite', invite);
    const registration = page.waitForResponse(r => r.url().endsWith('/auth/register'));
    await page.click('#login-submit'); result.registration_status = (await registration).status();
    await page.waitForSelector('#shell:visible');
    await page.waitForFunction(() => !document.querySelector('#send')?.disabled);
    result.health = await page.evaluate(() => fetch('/api/v1/health').then(r => r.json()));
    assert.equal(result.health.inference_profile, 'api_enhanced');
    result.checks.profile_visible = (await page.locator('.header-subtitle').innerText()).length > 0;

    const question = '请基于当前论文知识库，简要比较时间序列压缩中的逐点最大绝对误差与均方误差，并引用实际检索到的原文证据。不要下载论文或执行实验。';
    await page.fill('#message-input', question);
    const dispatched = page.waitForResponse(r => r.url().endsWith('/api/v1/chat') && r.request().method() === 'POST');
    const started = Date.now(); await page.click('#send'); const admission = await (await dispatched).json(); result.run_id = admission.run_id;
    const get = route => page.evaluate(route => fetch('/api/v1' + route, { credentials: 'include' }).then(async r => ({ status: r.status, body: await r.json() })), route);
    let run;
    for (let i = 0; i < 600; i++) { run = (await get(`/runs/${admission.run_id}`)).body; if (run.status !== 'running') break; await sleep(1000); }
    result.run = run; result.elapsed_seconds = (Date.now() - started) / 1000;
    assert.equal(run.status, 'completed');
    const sources = (await get(`/runs/${admission.run_id}/sources?project_id=default`)).body;
    result.source_count = sources.length; assert.ok(sources.length > 0);
    result.checks.rag_answer_and_sources = true;
    await page.evaluate(({ user, sid }) => localStorage.setItem(`researchclaw-chat:${user}:default`, sid), { user, sid: admission.session_id });
    await page.reload(); await page.waitForSelector('#shell:visible'); await page.waitForSelector('.message.assistant'); await page.waitForSelector('.sources');
    result.checks.session_reload = true;

    await page.setViewportSize({ width: 390, height: 844 }); await sleep(300);
    result.mobile = await page.evaluate(() => ({ scrollWidth: document.documentElement.scrollWidth, clientWidth: document.documentElement.clientWidth }));
    assert.ok(result.mobile.scrollWidth <= result.mobile.clientWidth + 1);
    result.checks.mobile_no_horizontal_overflow = true;
    await page.screenshot({ path: path.join(out, 'mobile.png'), fullPage: true });
    await page.setViewportSize({ width: 1440, height: 960 }); await page.screenshot({ path: path.join(out, 'desktop.png'), fullPage: true });
    result.page_errors = pageErrors; assert.deepEqual(pageErrors, []);
    result.checks.browser_console_clean = true;
    result.status = 'passed';
  } catch (error) { result.status = 'failed'; result.error = String(error); throw error; }
  finally {
    fs.writeFileSync(path.join(out, 'browser-results.json'), JSON.stringify(result, null, 2) + '\n');
    if (browser) await browser.close(); await stop(frontend); await stop(backend); fs.closeSync(log);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
