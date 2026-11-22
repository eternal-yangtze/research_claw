"""Copy only the frozen A14 shared corpus into the isolated public-local services."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import requests
from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[1]
SOURCE_POSTGRES = "researchclaw-infra-postgres-1"
TARGET_POSTGRES = "researchclaw-public-local-postgres-1"
SCHEMA = "rc_research_806330290e2cf26f2ac93c41"
COLLECTIONS = (
    "researchclaw_knowledge_30af4b57635b02c8",
    "researchclaw_806330290e2c_ead7df669cfc",
    "researchclaw_bm25_0071923cf0a3b6a10f318f4b",
)
SOURCE_QDRANT = "http://127.0.0.1:6333"
TARGET_QDRANT = "http://127.0.0.1:56333"


def run(*args: str, capture: bool = False) -> str:
    result = subprocess.run(args, cwd=ROOT, check=True, text=True,
                            capture_output=capture)
    return result.stdout.strip() if capture else ""


def sql(container: str, statement: str) -> str:
    return run("docker", "exec", container, "psql", "-U", "researchclaw",
               "-d", "researchclaw", "-At", "-c", statement, capture=True)


def migrate_postgres(temp: Path) -> dict:
    source_counts = sql(SOURCE_POSTGRES,
        f"SELECT count(*) FROM {SCHEMA}.papers; SELECT count(*) FROM {SCHEMA}.chunks;").splitlines()
    exists = sql(TARGET_POSTGRES,
        f"SELECT count(*) FROM information_schema.schemata WHERE schema_name='{SCHEMA}';") == "1"
    if not exists:
        remote = "/tmp/researchclaw-a14-shared.dump"
        local = temp / "researchclaw-a14-shared.dump"
        run("docker", "exec", SOURCE_POSTGRES, "pg_dump", "-U", "researchclaw",
            "-d", "researchclaw", "-Fc", f"--schema={SCHEMA}", "-f", remote)
        run("docker", "cp", f"{SOURCE_POSTGRES}:{remote}", str(local))
        run("docker", "cp", str(local), f"{TARGET_POSTGRES}:{remote}")
        run("docker", "exec", TARGET_POSTGRES, "pg_restore", "-U", "researchclaw",
            "-d", "researchclaw", "--no-owner", "--no-privileges", remote)
    target_counts = sql(TARGET_POSTGRES,
        f"SELECT count(*) FROM {SCHEMA}.papers; SELECT count(*) FROM {SCHEMA}.chunks;").splitlines()
    if target_counts != source_counts:
        raise RuntimeError(f"PostgreSQL count mismatch: {source_counts} != {target_counts}")
    return {"schema": SCHEMA, "papers": int(target_counts[0]), "chunks": int(target_counts[1]),
            "restored": not exists}


def migrate_qdrant(temp: Path) -> list[dict]:
    source = QdrantClient(url=SOURCE_QDRANT, timeout=60)
    target = QdrantClient(url=TARGET_QDRANT, timeout=60)
    target_names = {row.name for row in target.get_collections().collections}
    rows = []
    for name in COLLECTIONS:
        expected = source.get_collection(name).points_count or 0
        restored = name not in target_names
        if restored:
            snapshot = source.create_snapshot(name)
            response = requests.get(f"{SOURCE_QDRANT}/collections/{name}/snapshots/{snapshot.name}", timeout=300)
            response.raise_for_status()
            path = temp / snapshot.name
            path.write_bytes(response.content)
            with path.open("rb") as stream:
                upload = requests.post(
                    f"{TARGET_QDRANT}/collections/{name}/snapshots/upload?priority=snapshot",
                    files={"snapshot": (path.name, stream, "application/octet-stream")}, timeout=600)
            upload.raise_for_status()
        actual = target.get_collection(name).points_count or 0
        if actual != expected:
            raise RuntimeError(f"Qdrant count mismatch for {name}: {expected} != {actual}")
        rows.append({"collection": name, "points": actual, "restored": restored})
    return rows


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="researchclaw-a14-migrate-") as directory:
        temp = Path(directory)
        report = {"postgres": migrate_postgres(temp), "qdrant": migrate_qdrant(temp)}
    output = ROOT / "self-revisev0.6/artifacts/public-quick-tunnel-r1/corpus-migration.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
