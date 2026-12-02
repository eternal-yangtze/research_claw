"""Run the S0 OpenCode spike with .env credentials; never print secrets."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.cpu-runtime' / 'opencode-v07'


def environment() -> tuple[dict, str]:
    values = dotenv_values(ROOT / '.env')
    required = ('RESEARCHCLAW_MODEL_BASE_URL', 'RESEARCHCLAW_MODEL_NAME', 'RESEARCHCLAW_MODEL_API_KEY')
    missing = [name for name in required if not values.get(name)]
    if missing:
        raise ValueError('Missing .env fields: ' + ', '.join(missing))
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ('API_KEY', 'TOKEN', 'SECRET', 'PASSWORD'))}
    for name in required:
        env[name] = values[name]
    for name, folder in (('XDG_CONFIG_HOME', 'config'), ('XDG_DATA_HOME', 'data'), ('XDG_CACHE_HOME', 'cache'), ('XDG_STATE_HOME', 'state')):
        env[name] = str(RUNTIME / folder)
    model = values[required[1]]
    config = {
        '$schema': 'https://opencode.ai/config.json',
        'model': 'researchclaw/' + model,
        'providers': {'researchclaw': {
            'name': 'ResearchClaw .env',
            'env': [required[2]],
            'package': '@opencode/ai/providers/openai-compatible',
            'settings': {'baseURL': '{env:RESEARCHCLAW_MODEL_BASE_URL}', 'apiKey': '{env:RESEARCHCLAW_MODEL_API_KEY}'},
            'models': {model: {'name': model}},
        }},
        'policies': [
            {'action': 'provider.use', 'resource': '*', 'effect': 'deny'},
            {'action': 'provider.use', 'resource': 'researchclaw', 'effect': 'allow'},
            {'action': 'tool.use', 'resource': 'shell:*', 'effect': 'deny'},
            {'action': 'tool.use', 'resource': 'subagent:*', 'effect': 'deny'},
            {'action': 'tool.use', 'resource': 'external_directory:*', 'effect': 'deny'},
        ],
        'permissions': [
            {'action': '*', 'resource': '*', 'effect': 'deny'},
            {'action': 'read', 'resource': 'compression.py', 'effect': 'allow'},
            {'action': 'edit', 'resource': 'compression.py', 'effect': 'allow'},
        ],
    }
    env['OPENCODE_CONFIG_CONTENT'] = json.dumps(config)
    return env, model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--prompt', default='Create compression.py with encode(values) and decode(runs) implementing lossless run-length encoding of integers. Empty input returns empty lists. Use pairs [value,count]. Validate decode count is a positive integer and reject bool. Do not run shell commands. Only write compression.py. Explain briefly when done.')
    parser.add_argument('--session')
    parser.add_argument('--scenario', choices=['coding', 'auth-failure', 'cancel'], default='coding')
    args = parser.parse_args()
    try:
        env, model = environment()
    except ValueError as exc:
        print(str(exc))
        return 2
    cli = RUNTIME / 'node_modules' / '.bin' / 'opencode.cmd'
    if args.check:
        print(json.dumps({'dotenv_ready': True, 'model': model, 'cli_installed': cli.exists(), 'token_cap': None, 'budget_cap': None}))
        return 0
    job = RUNTIME / 'job'
    job.mkdir(parents=True, exist_ok=True)
    server = None
    received = threading.Event()
    if args.scenario != 'coding':
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', '0')))
                received.set()
                if args.scenario == 'cancel':
                    time.sleep(30)
                self.send_response(401)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                try:
                    self.wfile.write(b'{"error":{"message":"S0 simulated unauthorized","type":"authentication_error"}}')
                except OSError:
                    pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env['RESEARCHCLAW_MODEL_BASE_URL'] = f'http://127.0.0.1:{server.server_port}/v1'
        env['RESEARCHCLAW_MODEL_API_KEY'] = 's0-local-fake-key'
    command = [str(cli), 'run', '--standalone', '--format', 'json', '--model', 'researchclaw/' + model, '--auto']
    if args.session:
        command += ['--session', args.session]
    command.append(args.prompt)
    stamp = str(time.time_ns())
    # Raw transcripts remain in the ignored runtime, never sent to terminal.
    with (RUNTIME / (stamp + '.jsonl')).open('w', encoding='utf-8') as out, (RUNTIME / (stamp + '.stderr')).open('w', encoding='utf-8') as err:
        process = subprocess.Popen(command, cwd=job, env=env, stdout=out, stderr=err)
        try:
            if args.scenario == 'cancel':
                if not received.wait(timeout=60):
                    raise subprocess.TimeoutExpired(command, 60)
                cancellation = subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
                process.wait(timeout=15)
                print(json.dumps({'status': 'cancelled', 'request_received': True, 'process_exited': process.poll() is not None, 'tree_kill_exit': cancellation.returncode, 'log_id': stamp}))
                return 0 if cancellation.returncode == 0 else 3
            code = process.wait(timeout=900)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
            print(json.dumps({'status': 'cancelled', 'log_id': stamp}))
            return 3
    events = []
    for line in (RUNTIME / (stamp + '.jsonl')).read_text(encoding='utf-8').splitlines():
        try:
            event = json.loads(line)
            events.append({'type': event.get('type'), 'sessionID': event.get('sessionID')})
        except (ValueError, AttributeError):
            pass
    if server:
        server.shutdown()
    status = 'failed' if code or any(e['type'] == 'error' for e in events) else 'agent_returned'
    summary = {'scenario': args.scenario, 'status': status, 'exit_code': code, 'request_received': received.is_set(), 'log_id': stamp, 'events': events, 'artifact_exists': (job / 'compression.py').exists(), 'independently_verified': False}
    (RUNTIME / (stamp + '.summary.json')).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary))
    return code or (1 if status == 'failed' else 0)


if __name__ == '__main__':
    sys.exit(main())
