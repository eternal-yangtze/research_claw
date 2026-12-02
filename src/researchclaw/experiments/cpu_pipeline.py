"""Persistent OpenCode -> isolated runner -> independent evaluation, one bounded protocol."""
from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path

from researchclaw.core.artifacts import canonical_hash, file_hash, write_json, workspace_lock
from researchclaw.coding.opencode import environment, executable
from .cpu_contract import CPUContract, DatasetCPUContract, A14Contract, parse_contract, dataset
from .integer_data import IntegerPacket
from .cpu_evaluation import engineering, evaluate


class Stopped(RuntimeError):
    pass


def docker_image():
    try:
        result = subprocess.run(['docker', 'image', 'inspect', '--format', '{{.Id}}', os.getenv('RESEARCHCLAW_CPU_RUNNER_IMAGE','python:3.12-slim')],
                                capture_output=True, text=True, timeout=20, check=True)
    except (OSError,subprocess.SubprocessError):
        raise Stopped('Docker 不可用或缺少 python:3.12-slim 镜像；请启动 Docker 并准备该镜像。本次未调用编码模型。')
    identity = result.stdout.strip()
    if not identity.startswith('sha256:'):
        raise ValueError('CPU runner image unavailable')
    return identity


class CPUPipeline:
    def __init__(self, root, spec, *, notify=lambda stage: None, check=lambda: None):
        self.root = Path(root).resolve()
        self.spec = parse_contract(spec)
        self.notify, self.check = notify, check

    def save(self, stage, **extra):
        self.state.update(stage=stage, **extra)
        write_json(self.root / 'checkpoint.json', self.state)
        self.notify(stage)
        if stage != 'completed':
            self.check()

    def run(self):
        with workspace_lock(self.root):
            return self._run()

    def _run(self):
        checkpoint = self.root / 'checkpoint.json'
        self.state = json.loads(checkpoint.read_text(encoding='utf8')) if checkpoint.exists() else dict(spec_hash=canonical_hash(self.spec.model_dump()), stage='created', calls=[])
        if self.state['spec_hash'] != canonical_hash(self.spec.model_dump()):
            raise ValueError('Frozen execution specification changed')
        self.packet=None
        if isinstance(self.spec,(DatasetCPUContract,A14Contract)):
            self.packet=IntegerPacket.model_validate(json.loads((self.root/'dataset-packet.json').read_text(encoding='utf8')))
            if self.packet.manifest()['content_hash']!=self.spec.dataset_hash:
                raise Stopped('数据版本内容已改变；拒绝运行或复用旧结果')
        if self.state['stage'] == 'completed':
            self.verify_manifest()
            self.notify('completed')
            return self.state['result']
        if self.state['stage'] == 'coding_dispatched':
            info=self.state.get('coding_process')
            if info:
                import psutil
                try:
                    process=psutil.Process(info['pid'])
                    if abs(process.create_time()-info['created'])<.01:
                        raise Stopped('原编码进程仍在运行；请核对原进程，不启动第二次付费调用')
                except psutil.NoSuchProcess:
                    pass
            raise Stopped('编码请求已发出但未持久化响应；用量未知，不自动重复付费调用。请检查原作业日志。')
        if self.state.get('provider_failed'):
            raise Stopped('上一编码请求已失败；保留响应供核对，不自动重新付费调用')
        self.check()
        image = docker_image()  # Fail before spending API credits if runner is unavailable.
        project = self.root / 'project'
        project.mkdir(exist_ok=True)
        write_json(self.root / 'spec.json', self.spec.model_dump())
        for split in ('train', 'validation', 'test'):
            write_json(self.root / (split + '.json'), self.samples(split))
        try:
            env, model = environment(self.root / 'opencode-runtime')
        except ValueError as exc:
            raise Stopped('请填写项目 .env 的模型配置：'+str(exc))
        if not executable().is_file():
            raise Stopped('OpenCode CLI 未安装；请先恢复 S0 安装目录 .cpu-runtime/opencode-v07')
        prompt = ('Implement compression.py only. Use Python standard library only. '
                  'Expose encode(values) and decode(runs) for canonical lossless integer run-length encoding. '
                  'encode accepts only list of integers (reject bool), returns list of [value,count], merging adjacent equal values. '
                  'decode accepts only list of length-2 list/tuple pairs of integers; reject bool values/counts, '
                  'nonpositive and noninteger counts, malformed input, using ValueError or TypeError. Empty input returns []. '
                  'No shell commands, network, file I/O, imports with side effects, or access outside compression.py. '
                  'Do not execute tests yourself. Independent host will test and run the frozen experiment. '
                  'Do not claim scientific success. Frozen contract: '+json.dumps(self.spec.model_dump()))
        if isinstance(self.spec,A14Contract):
            from .a14_evaluation import CODING_PROMPT
            prompt=CODING_PROMPT+'\nFrozen contract: '+json.dumps(self.spec.model_dump())
        if self.state['stage'] in ('coding_observed', 'engineering'):
            source=project/'compression.py'
            if not source.exists() and self.state.get('observed_source_hash') is None and self.state['stage']=='coding_observed':
                self.save('engineering_observed',engineering=dict(passed=False,error='No compression.py delivered. Create it with the edit tool; no directory read is needed. All API requirements are in the prompt.'),source_ready=False)
        if self.state['stage'] in ('coding_observed', 'engineering'):
            source=project/'compression.py'
            if not source.is_file() or source.is_symlink():
                raise Stopped('已观察编码响应但源文件缺失，请核对原作业，不自动重复调用')
            if file_hash(source)!=self.state.get('observed_source_hash'):
                raise Stopped('编码后源文件已改变，拒绝将其当作原作业实现恢复')
            if not (self.root/'source-origin.json').exists():
                write_json(self.root/'source-origin.json',dict(model=model,source_hash=file_hash(source),provider='opencode',token_cap=None,host_wrote_candidate=False))
            checked=self.engineering_check(image)
            write_json(self.root/'engineering.json',checked)
            self.save('engineering_observed',engineering=checked,source_ready=checked['passed'])
        for attempt in range(len(self.state['calls']), 2):
            self.check()
            if self.state.get('source_ready') and (project / 'compression.py').is_file():
                break
            if attempt:
                prompt += '\nIndependent engineering feedback: '+json.dumps(self.state.get('engineering', {}))
            log = self.root / f'opencode-{attempt}.jsonl'
            error = self.root / f'opencode-{attempt}.stderr'
            command = [str(executable()), 'run', '--standalone', '--format', 'json', '--model', 'researchclaw/'+model, '--auto']
            if self.state.get('session_id'):
                command += ['--session', self.state['session_id']]
            # Windows .cmd launchers interpret literal newlines as command
            # boundaries, silently dropping the remaining protocol text.
            command.append(' '.join(prompt.splitlines()) if os.name=='nt' else prompt)
            self.state['calls'].append(dict(attempt=attempt, model=model, usage='unknown_until_observed'))
            self.save('coding_dispatched')
            with log.open('w', encoding='utf8') as out, error.open('w', encoding='utf8') as err:
                process = subprocess.Popen(command, cwd=project, env=env, stdout=out, stderr=err,start_new_session=os.name!='nt')
                try:
                    if hasattr(process,'pid'):
                        import psutil
                        self.state['coding_process']=dict(pid=process.pid,created=psutil.Process(process.pid).create_time())
                        write_json(self.root/'checkpoint.json',self.state)
                    self.wait(process, 900)
                finally:
                    if process.poll() is None:
                        self.kill(process)
            events = []
            for line in log.read_text(encoding='utf8').splitlines():
                try:
                    value = json.loads(line)
                    events.append(value)
                    if value.get('sessionID'):
                        self.state['session_id'] = value['sessionID']
                except (ValueError, AttributeError):
                    continue
            self.state['calls'][-1].update(usage='response_observed', exit_code=process.returncode)
            failed=bool(process.returncode or any(event.get('type') == 'error' for event in events))
            source=project/'compression.py'
            self.save('coding_observed',provider_failed=failed,observed_source_hash=file_hash(source) if source.is_file() and not source.is_symlink() else None)
            if failed:
                raise Stopped('编码服务失败；请检查模型接口、额度或作业日志。没有生成可信科研结果。')
            source = project / 'compression.py'
            if not source.exists():
                self.save('engineering_observed',engineering=dict(passed=False,error='No compression.py delivered. Create it with the edit tool; no directory read is needed. All API requirements are in the prompt.'),source_ready=False)
                continue
            if not source.is_file() or source.is_symlink() or source.stat().st_size > 200000:
                raise Stopped('编码器没有交付允许的 compression.py 文件')
            write_json(self.root / 'source-origin.json', dict(model=model, source_hash=file_hash(source), provider='opencode', token_cap=None, host_wrote_candidate=False))
            self.save('engineering')
            checked = self.engineering_check(image)
            write_json(self.root / 'engineering.json', checked)
            self.save('engineering_observed', engineering=checked, source_ready=checked['passed'])
            if checked['passed']:
                break
        if not self.state.get('source_ready'):
            raise Stopped('工程验收未通过，已保留错误与编码记录；未运行科研评估。')
        source_hash = file_hash(project / 'compression.py')
        if source_hash!=self.state.get('observed_source_hash') or json.loads((self.root/'source-origin.json').read_text(encoding='utf8'))['source_hash']!=source_hash:
            raise Stopped('编码产物已改变；不复用旧执行输出')
        for split in ('validation', 'test'):
            raw_path = self.root / (split + '-runner.json')
            receipt_path=self.root/(split+'-receipt.json')
            receipt=dict(source_hash=source_hash,image_id=image,dataset_hash=canonical_hash(self.samples(split)),
                         runner_hash=file_hash(self.driver()))
            if not raw_path.exists() or not receipt_path.exists():
                self.save('running_'+split)
                raw = self.docker(image, dict(mode='experiment', samples=self.samples(split),spec=self.spec.model_dump()), split)
                write_json(raw_path, raw)
                write_json(receipt_path,dict(**receipt,raw_hash=file_hash(raw_path)))
            else:
                stored=json.loads(receipt_path.read_text(encoding='utf8'))
                if stored!=dict(**receipt,raw_hash=file_hash(raw_path)):
                    raise Stopped('运行输出、实现或环境已改变，不复用旧结果')
                raw = json.loads(raw_path.read_text(encoding='utf8'))
            self.save('evaluating_'+split)
            if isinstance(self.spec,A14Contract):
                from .a14_evaluation import evaluate as evaluate_a14
                report=evaluate_a14(self.spec,split,raw,self.samples(split))
            else:
                report = evaluate(self.spec, split, raw, samples=self.samples(split))
            write_json(self.root / (split + '-evaluation.json'), report)
        if file_hash(project / 'compression.py') != source_hash:
            raise Stopped('运行期间实现发生变化，拒绝合并不一致结果')
        self.check()
        evaluator='a14_evaluation.py' if isinstance(self.spec,A14Contract) else 'cpu_evaluation.py'
        report.update(source_hash=source_hash, image_id=image, evaluator_hash=file_hash(Path(__file__).with_name(evaluator)),
                      runner_hash=file_hash(self.driver()),
                      raw_output_hash=file_hash(self.root / 'test-runner.json'),
                      contract_hash=file_hash(self.root / 'spec.json'))
        write_json(self.root / 'evaluation-report.json', report)
        files = ['spec.json', 'source-origin.json', 'project/compression.py', 'train.json', 'validation.json', 'test.json',
                 'engineering.json', 'validation-runner.json', 'test-runner.json',
                 'validation-receipt.json', 'test-receipt.json',
                 'validation-evaluation.json', 'test-evaluation.json', 'evaluation-report.json']
        if self.packet:
            write_json(self.root/'dataset-manifest.json',self.packet.manifest())
            report['dataset_manifest']=self.packet.manifest()
            write_json(self.root/'evaluation-report.json',report)
            files+=['dataset-packet.json','dataset-manifest.json']
        manifest = [dict(path=name, sha256=file_hash(self.root/name), bytes=(self.root/name).stat().st_size) for name in files]
        write_json(self.root / 'manifest.json', manifest)
        result = dict(delivery_status='completed', validity_status=report['validity_status'], hypothesis_outcome=report['hypothesis_outcome'],
                      evaluation=report, engineering=self.state['engineering'], manifest=manifest,
                      manifest_hash=file_hash(self.root/'manifest.json'), coding_invocations=len(self.state['calls']),
                      provider_requests=None, usage_note='CLI invocations are not HTTP request counts; token/cost totals are not inferred',
                      scope=self.spec.scope, next_iteration=self.next_iteration(report))
        self.save('completed', result=result)
        return result

    def next_iteration(self, report):
        if isinstance(self.spec,A14Contract):
            return dict(requires_new_confirmation=True,reason='A14 静态 P0 仅检验常数块 L2 证书；Joint 与普通差分证书在此模型中等价。真实压缩档案、物理 I/O、NeaTS/Plato 和冷缓存仍未覆盖，不能声称论文主贡献成立。')
        if isinstance(self.spec,(DatasetCPUContract,A14Contract)):
            return dict(requires_new_confirmation=True,reason='结果仅适用于当前冻结数据/切分和字节指标；新方法或新数据须另建契约，不能对同一测试集无限调参')
        return dict(requires_new_confirmation=True, reason='不能用当前测试集无限调参；下一轮是新分布、新划分的独立机制检验',
                    proposed_contract=CPUContract(population='runs', seed=self.spec.seed%1000000+1, minimum_saving=self.spec.minimum_saving).model_dump()) if self.spec.population == 'iid' else dict(requires_new_confirmation=True, reason='机制检验完成；真实数据与延迟指标需另立契约，不能外推此结论')

    def samples(self,split):
        return self.packet.samples(split) if self.packet else dataset(self.spec,split)

    def engineering_check(self,image):
        try:
            if isinstance(self.spec,A14Contract):
                from .a14_evaluation import engineering as check_a14
                return check_a14(self.docker(image,dict(mode='engineering',spec=self.spec.model_dump()),'engineering'))
            return engineering(self.docker(image,dict(mode='engineering'),'engineering'))
        except Stopped as exc:
            self.check()  # User cancellation/staleness must not turn into another paid repair.
            path=self.root/'engineering.stderr'
            diagnostic=path.read_text(encoding='utf8')[-2000:] if path.exists() else ''
            return dict(passed=False,error=str(exc),sandbox_diagnostic=diagnostic)

    def verify_manifest(self):
        result = self.state['result']
        if file_hash(self.root/'manifest.json') != result['manifest_hash']:
            raise Stopped('产物清单改变，拒绝使用缓存结果')
        for row in result['manifest']:
            path = self.root / row['path']
            if path.is_symlink() or file_hash(path) != row['sha256']:
                raise Stopped('产物内容改变，拒绝使用缓存结果')

    def wait(self, process, timeout, *, max_output=None):
        started = time.monotonic()
        while process.poll() is None:
            self.check()
            if time.monotonic()-started > timeout:
                raise Stopped('执行超时；原始产物保留，未认定成功')
            if max_output and max_output.exists() and max_output.stat().st_size > 2000000:
                raise Stopped('执行输出超过协议大小，拒绝接收')
            time.sleep(.25)

    @staticmethod
    def kill(process):
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, timeout=20)
        else:
            import signal
            if os.getpgid(process.pid)==process.pid:
                os.killpg(process.pid,signal.SIGKILL)
            else:
                process.kill()
        process.wait(timeout=20)

    def docker(self, image, request, stage):
        name = 'researchclaw-s3-'+uuid.uuid4().hex[:16]
        command = ['docker', 'run', '--rm', '-i', '--name', name, '--network', 'none', '--read-only',
                   '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--pids-limit', '64',
                   '--cpus', '1', '--memory', '256m', '--user', '65534:65534',
                   '--tmpfs', '/tmp:rw,noexec,nosuid,size=32m',
                   '--mount', f'type=bind,source={self.root / "project"},target=/work,readonly',
                   '--mount', f'type=bind,source={self.driver()},target=/driver.py,readonly',
                   image, 'python', '-I', '-B', '/driver.py']
        output, error = self.root/(stage+'.stdout'), self.root/(stage+'.stderr')
        with output.open('w', encoding='utf8') as out, error.open('w', encoding='utf8') as err:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out, stderr=err)
            try:
                process.stdin.write(json.dumps(request).encode())
                process.stdin.close()
                self.wait(process, 45, max_output=output)
            finally:
                if process.poll() is None:
                    subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=20)
                    self.kill(process)
        if process.returncode:
            raise Stopped('隔离执行失败（详见作业 stderr）；未产生有效科研结论')
        try:
            return json.loads(output.read_text(encoding='utf8'))
        except ValueError:
            raise Stopped('实现输出不是有效协议 JSON，未采信其自报结论')

    def driver(self):
        return Path(__file__).with_name('a14_driver.py' if isinstance(self.spec,A14Contract) else 'cpu_driver.py')
