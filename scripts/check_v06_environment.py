"""Fail fast unless the v0.6 Web runtime is ready in the project virtualenv."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = (ROOT / ".venv").resolve()
ACTIVE = Path(sys.prefix).resolve()

if ACTIVE != EXPECTED:
    raise SystemExit(f"Wrong Python environment: {sys.executable}\nExpected virtualenv: {EXPECTED}")

sys.path[:0] = [str(ROOT / "src"), str(ROOT / "backend" / "src")]
os.chdir(ROOT)

from dotenv import load_dotenv
from researchclaw.core.config import load_project_env

load_dotenv(ROOT / "config/runtime/.env.web", override=False)
load_project_env()

try:
    import fastapi
    import psycopg
    import qdrant_client
    import sentence_transformers
except ImportError as error:
    raise SystemExit(
        f"Missing runtime dependency: {error.name}. Run: python -m pip install -r requirements.txt"
    ) from error

from researchclaw.core.postgres import preflight

preflight()
print(f"Python: {sys.executable}")
print("Dependencies: qdrant-client, psycopg, FastAPI, sentence-transformers OK")
print("Services: PostgreSQL and Qdrant preflight OK")
print("ResearchClaw v0.6 backend environment is ready")
