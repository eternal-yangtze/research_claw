"""Verify the admin identity and the exact library snapshot consumed by the UI."""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt


ROOT = Path(__file__).resolve().parents[1]
BASE = os.getenv("RESEARCHCLAW_VERIFY_BASE", "http://127.0.0.1:8080/api/v1").rstrip("/")
OWNER = "demo1@2026"
SESSION_ID = "8e1767b3f9e44db784d2e6b4db0ebd73"
OUT = ROOT / "self-revisev0.6/artifacts/public-quick-tunnel-r1/ui-state-verification.json"


def environment() -> dict[str, str]:
    values = {}
    for raw in (ROOT / "deploy/.env.public.local").read_text(encoding="utf-8-sig").splitlines():
        if raw and not raw.lstrip().startswith("#") and "=" in raw:
            key, value = raw.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def request(token: str, path: str, method: str = "GET", body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def main() -> None:
    secret = environment()["RESEARCHCLAW_JWT_SECRET"]
    token = jwt.encode(
        {
            "sub": OWNER,
            "iss": "researchclaw",
            "exp": datetime.now(timezone.utc) + timedelta(minutes=10),
        },
        secret,
        algorithm="HS256",
    )
    identity = request(token, "/auth/me")
    library = request(token, f"/library?project_id=default&session_id={SESSION_ID}")
    attempted_downgrade = request(
        token,
        f"/admin/users/{OWNER}",
        "POST",
        {"daily_request_limit": 1, "bucket_capacity": 1, "refill_per_minute": 0.1},
    )
    users = request(token, "/admin/users")
    administrator = next(item for item in users if item["user_id"] == OWNER)
    papers = library.get("papers", [])
    titles = sorted({str(item.get("title", "")).strip() for item in papers if item.get("title")})
    hashes = {item.get("content_hash") for item in papers if item.get("content_hash")}
    title_counts = {}
    for item in papers:
        title = str(item.get("title", "")).strip()
        if title:
            title_counts[title] = title_counts.get(title, 0) + 1
    plato = [title for title in titles if "plato" in title.lower()]
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "base_url": BASE,
        "owner": OWNER,
        "identity": identity,
        "administrator_quota": {
            "daily_request_limit": administrator["daily_request_limit"],
            "bucket_capacity": administrator["bucket_capacity"],
            "refill_per_minute": administrator["refill_per_minute"],
            "downgrade_was_rejected_by_policy": attempted_downgrade["daily_request_limit"] == 1000,
        },
        "session_id": SESSION_ID,
        "reported_paper_count": library.get("paper_count"),
        "paper_records": len(papers),
        "unique_content_hashes": len(hashes),
        "unique_visible_titles": len(titles),
        "duplicate_title_counts": {
            title: count for title, count in title_counts.items() if count > 1
        },
        "plato_titles": plato,
        "sample_titles": titles[:10],
    }
    report["passed"] = (
        identity.get("role") == "admin"
        and identity.get("status") == "active"
        and administrator["daily_request_limit"] == 1000
        and administrator["bucket_capacity"] == 100
        and float(administrator["refill_per_minute"]) == 20.0
        and attempted_downgrade["daily_request_limit"] == 1000
        and library.get("paper_count") == 204
        and len(papers) == 204
        and len(hashes) == 204
        and bool(plato)
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
