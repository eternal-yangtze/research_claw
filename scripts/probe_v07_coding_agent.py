"""Offline S0 preflight only: never launches an agent or reads credential values."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from dotenv import dotenv_values


def inspect(config: dict) -> dict:
    missing = []
    root = Path(__file__).resolve().parents[1]
    values = dotenv_values(root / '.env')
    for field in ('RESEARCHCLAW_MODEL_BASE_URL', 'RESEARCHCLAW_MODEL_NAME', 'RESEARCHCLAW_MODEL_API_KEY'):
        if not values.get(field):
            missing.append('.env:' + field)
    executable = config.get("executable", "opencode")
    found = isinstance(executable, str) and bool(shutil.which(executable) or (root / executable).is_file())
    if config.get("agent") != "opencode":
        missing.append("agent=opencode")
    return {
        "stage": "S0",
        "status": "needs_input" if missing else "pending_live_spike",
        "cli_found": found,
        "installation_required": not found,
        "missing_fields": missing,
        "credentials_checked": False,
        "paid_call_executed": False,
        "agent_ready": False,
        "s0_complete": False,
        "note": "Preflight only. Live S0 results are recorded separately; no token or cost cap requested.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config/coding-agent.v07.example.json")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("expected object")
        result = inspect(config)
    except (OSError, ValueError, TypeError):
        print(json.dumps({"status": "invalid_config", "s0_complete": False}))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
