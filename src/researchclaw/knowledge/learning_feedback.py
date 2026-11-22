"""Append-only feedback records for gated, offline model iteration."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Literal

LabelSource = Literal["user", "teacher", "human_review", "gold"]
ReviewState = Literal["pending", "accepted", "rejected"]


@dataclass(frozen=True)
class LabelObservation:
    event_id: str
    request_id: str
    question_hash: str
    candidate_id: str
    label: str
    source: LabelSource
    source_identity: str
    model_version: str | None
    confidence: float | None
    review_state: ReviewState
    created_at: str

    @classmethod
    def create(cls, *, request_id: str, question: str, candidate_id: str, label: str,
               source: LabelSource, source_identity: str, model_version: str | None = None,
               confidence: float | None = None, review_state: ReviewState = "pending") -> "LabelObservation":
        if confidence is not None and not 0 <= confidence <= 1:
            raise ValueError("confidence must be within [0, 1]")
        question_hash = hashlib.sha256(question.encode("utf-8")).hexdigest()
        identity = "|".join((request_id, question_hash, candidate_id, label, source, source_identity))
        return cls(hashlib.sha256(identity.encode("utf-8")).hexdigest(), request_id, question_hash,
                   candidate_id, label, source, source_identity, model_version, confidence,
                   review_state, datetime.now(timezone.utc).isoformat())


class FeedbackLedger:
    """Store immutable events; accepted snapshots are built separately from serving."""
    def __init__(self, path: Path): self.path = path

    def append(self, observation: LabelObservation) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing = {row["event_id"] for row in self.read()}
        if observation.event_id in existing:
            return
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(asdict(observation), ensure_ascii=False, sort_keys=True) + "\n")

    def read(self) -> list[dict]:
        if not self.path.exists(): return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]

    def accepted_snapshot(self, output: Path) -> dict:
        rows = [row for row in self.read() if row["review_state"] == "accepted"]
        payload = {"schema_version": 1, "records": rows,
                   "source_ledger_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return payload
