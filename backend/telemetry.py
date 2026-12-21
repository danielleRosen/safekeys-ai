"""PHASE 1 TELEMETRY AGENT OWNS THIS FILE.

Anonymous in-memory dashboard facts only. Do not import memory or agents.
Do not accept message text, conversation ids, or raw payloads in any method.
Do not write to disk or a database.

Required class: TelemetryStore

- record_event(self, *, severity, threat_category, escalation, emergency, redaction_tokens, now=None) -> None
  severity: Severity
  threat_category: ThreatCategory
  escalation: bool
  emergency: bool
  redaction_tokens: list[str] token names only, for example ["PHONE", "LOCATION"]
  now: timezone-aware UTC datetime or None for the current time
  There must be no parameter that can carry message text.

- snapshot(self) -> TelemetryResponse
  timeline is chronological.
  threat_counts maps category value strings to counts.
  redaction_proof lists one RedactionProof per recorded event that observed at least one token.
  message_text_stored is always false.
"""

from __future__ import annotations

import re
import threading
from datetime import datetime, timedelta, timezone

from schemas import (
    ALLOWED_REDACTION_TOKENS,
    RedactionProof,
    Severity,
    TelemetryResponse,
    ThreatCategory,
    TimelinePoint,
)

_TOKEN_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _resolve_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if not isinstance(now, datetime):
        raise ValueError("now must be a timezone-aware UTC datetime")
    offset = now.utcoffset()
    if offset is None or offset != timedelta(0):
        raise ValueError("now must be a timezone-aware UTC datetime")
    return now.astimezone(timezone.utc)


def _normalize_tokens(redaction_tokens: list[str]) -> list[str]:
    if isinstance(redaction_tokens, str) or not isinstance(redaction_tokens, list):
        raise ValueError("redaction_tokens must be a list of token names")
    seen: list[str] = []
    for token in redaction_tokens:
        if not isinstance(token, str) or _TOKEN_NAME.fullmatch(token) is None:
            raise ValueError("redaction token must match ^[A-Z][A-Z0-9_]*$")
        if token not in ALLOWED_REDACTION_TOKENS or token in seen:
            continue
        seen.append(token)
    return seen


class TelemetryStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[TimelinePoint] = []

    def record_event(
        self,
        *,
        severity: Severity,
        threat_category: ThreatCategory,
        escalation: bool,
        emergency: bool,
        redaction_tokens: list[str],
        now: datetime | None = None,
    ) -> None:
        when = _resolve_now(now)
        tokens = _normalize_tokens(redaction_tokens)
        point = TimelinePoint(
            timestamp=when,
            severity=severity,
            threat_category=threat_category,
            escalation=escalation,
            emergency=emergency,
            redaction_tokens=tokens,
        )
        with self._lock:
            self._events.append(point)

    def snapshot(self) -> TelemetryResponse:
        with self._lock:
            recorded = list(self._events)
        timeline = [
            TimelinePoint(
                timestamp=point.timestamp,
                severity=point.severity,
                threat_category=point.threat_category,
                escalation=point.escalation,
                emergency=point.emergency,
                redaction_tokens=list(point.redaction_tokens),
            )
            for point in sorted(recorded, key=lambda point: point.timestamp)
        ]
        threat_counts: dict[str, int] = {}
        redaction_proof: list[RedactionProof] = []
        for point in timeline:
            category = point.threat_category.value
            threat_counts[category] = threat_counts.get(category, 0) + 1
            if point.redaction_tokens:
                redaction_proof.append(
                    RedactionProof(
                        timestamp=point.timestamp,
                        tokens_observed=list(point.redaction_tokens),
                        message_text_stored=False,
                    )
                )
        return TelemetryResponse(
            timeline=timeline,
            threat_counts=threat_counts,
            redaction_proof=redaction_proof,
        )
