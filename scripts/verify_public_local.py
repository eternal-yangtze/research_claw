"""Verify that the Quick Tunnel target is ready and only bound to loopback."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / "deploy" / ".env.public.local"
COMPOSE_FILE = ROOT / "deploy" / "compose.public-local.yaml"


def env_values(path: Path) -> dict[str, str]:
    values = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        if raw and not raw.lstrip().startswith("#") and "=" in raw:
            key, value = raw.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def compose_json(values: dict[str, str]) -> dict:
    environment = os.environ.copy()
    environment.update(values)
    result = subprocess.run(
        ["docker", "compose", "--env-file", str(ENV_FILE), "-f", str(COMPOSE_FILE), "config", "--format", "json"],
        cwd=ROOT, env=environment, check=True, capture_output=True, text=True,
    )
    return json.loads(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=int, default=0, help="seconds to wait for HTTP readiness")
    parser.add_argument("--mode", choices=("compose", "hybrid"), default="compose")
    args = parser.parse_args()
    if not ENV_FILE.is_file():
        raise SystemExit("Missing deploy/.env.public.local")
    values = env_values(ENV_FILE)
    global COMPOSE_FILE
    if args.mode == "hybrid":
        COMPOSE_FILE = ROOT / "deploy" / "compose.public-local.dependencies.yaml"
    config = compose_json(values)
    issues = []
    services = config.get("services", {})
    expected = {"frontend", "backend", "postgres", "qdrant", "redis"} if args.mode == "compose" else {"postgres", "qdrant", "redis"}
    if set(services) != expected:
        issues.append(f"unexpected services: {sorted(services)}")
    for name, service in services.items():
        ports = service.get("ports") or []
        if any(port.get("host_ip") != "127.0.0.1" for port in ports):
            issues.append(f"{name} has a non-loopback port")
    if args.mode == "compose":
        frontend_ports = services.get("frontend", {}).get("ports") or []
        if len(frontend_ports) != 1:
            issues.append("frontend must publish exactly one loopback-only port")
    project_name = config.get("name")
    if project_name != "researchclaw-public-local":
        issues.append(f"unexpected Compose project name: {project_name}")
    for key in ("POSTGRES_PASSWORD", "RESEARCHCLAW_WEB_PASSWORD", "RESEARCHCLAW_JWT_SECRET", "RESEARCHCLAW_ADMIN_USER_ID"):
        value = values.get(key, "")
        if not value or "choose-" in value or "generated-" in value:
            issues.append(f"{key} is missing or placeholder")
    port = int(values.get("RESEARCHCLAW_PUBLIC_PORT", "8080"))
    deadline = time.monotonic() + args.wait
    health = None
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/ready", timeout=5) as response:
                health = json.load(response)
            break
        except Exception as exc:
            if time.monotonic() >= deadline:
                if args.wait:
                    issues.append(f"HTTP readiness failed: {exc}")
                break
            time.sleep(2)
    if health and health.get("status") != "ready":
        issues.append(f"unexpected readiness response: {health}")
    report = {
        "passed": not issues,
        "compose_project": project_name,
        "loopback_url": f"http://127.0.0.1:{port}",
        "services": sorted(services),
        "http_ready": bool(health),
        "issues": issues,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
