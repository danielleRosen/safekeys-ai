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

from datetime import datetime

from schemas import Severity, TelemetryResponse, ThreatCategory


class TelemetryStore:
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
        raise NotImplementedError

    def snapshot(self) -> TelemetryResponse:
        raise NotImplementedError
