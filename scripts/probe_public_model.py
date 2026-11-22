"""Probe the configured provider without printing credentials or response content."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for raw in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
    if raw and not raw.lstrip().startswith("#") and "=" in raw:
        key, value = raw.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())

from researchclaw.harness.runtime import OpenAICompatibleModel

rows = []
for stream in (False, True):
    started = time.monotonic()
    try:
        model = OpenAICompatibleModel(timeout=30, max_attempts=1, stream=stream)
        turn = model.complete([{"role": "user", "content": "Reply with exactly: OK"}], [], 8)
        rows.append({"stream": stream, "passed": bool(turn.text.strip()),
                     "seconds": round(time.monotonic() - started, 3), "error": None})
    except Exception as error:
        rows.append({"stream": stream, "passed": False,
                     "seconds": round(time.monotonic() - started, 3),
                     "error": f"{type(error).__name__}: {error}"})
print(json.dumps(rows, ensure_ascii=False))
