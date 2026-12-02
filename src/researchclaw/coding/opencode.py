"""OpenCode adapter with .env-only credentials and no token budget admission."""
from __future__ import annotations

import json
import os
from pathlib import Path
from dotenv import dotenv_values

from researchclaw.core.config import PROJECT_ROOT


def environment(runtime: Path, *, allowed_files=('compression.py',)):
    # Explicit workspace-relative files, never arbitrary directories or globs.
    if not allowed_files or any(not isinstance(name,str) or Path(name).name!=name
            or name in ('.','..') or any(c in name for c in ('*','?','/', '\\', ':')) for name in allowed_files):
        raise ValueError('OpenCode requires explicit local filenames')
    values = dotenv_values(PROJECT_ROOT / '.env')
    names = ('RESEARCHCLAW_MODEL_BASE_URL', 'RESEARCHCLAW_MODEL_NAME', 'RESEARCHCLAW_MODEL_API_KEY')
    values.update({name:os.environ[name] for name in names if os.environ.get(name)})
    missing = [name for name in names if not values.get(name)]
    if missing:
        raise ValueError('Missing .env fields: ' + ', '.join(missing))
    env = {key: value for key, value in os.environ.items()
           if not any(word in key.upper() for word in ('TOKEN', 'SECRET', 'PASSWORD', 'API_KEY'))}
    for name in names:
        env[name] = values[name]
    for name, directory in [('XDG_CONFIG_HOME', 'config'), ('XDG_DATA_HOME', 'data'),
                            ('XDG_CACHE_HOME', 'cache'), ('XDG_STATE_HOME', 'state')]:
        env[name] = str(runtime / directory)
    model = values[names[1]]
    env['OPENCODE_CONFIG_CONTENT'] = json.dumps({
        '$schema': 'https://opencode.ai/config.json', 'model': 'researchclaw/' + model,
        'providers': {'researchclaw': {'name': 'ResearchClaw .env', 'env': [names[2]],
            'package': '@opencode/ai/providers/openai-compatible',
            'settings': {'baseURL': '{env:RESEARCHCLAW_MODEL_BASE_URL}', 'apiKey': '{env:RESEARCHCLAW_MODEL_API_KEY}'},
            'models': {model: {'name': model}}}},
        'policies': [
            {'action': 'provider.use', 'resource': '*', 'effect': 'deny'},
            {'action': 'provider.use', 'resource': 'researchclaw', 'effect': 'allow'},
            *[{'action': 'tool.use', 'resource': name + ':*', 'effect': 'deny'}
              for name in ('shell', 'subagent', 'external_directory')]],
        'permissions': [{'action': '*', 'resource': '*', 'effect': 'deny'},
                        *[{'action': action, 'resource': name, 'effect': 'allow'}
                          for name in allowed_files for action in ('read','edit')]]})
    return env, model


def executable():
    if os.getenv('RESEARCHCLAW_OPENCODE_EXECUTABLE'):
        return Path(os.environ['RESEARCHCLAW_OPENCODE_EXECUTABLE'])
    return PROJECT_ROOT / '.cpu-runtime' / 'opencode-v07' / 'node_modules' / '.bin' / ('opencode.cmd' if os.name == 'nt' else 'opencode')
