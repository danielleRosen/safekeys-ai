"""PHASE 1 MEMORY AGENT OWNS THIS FILE.

Volatile conversation windows only. Do not import telemetry or agents.
Do not write message text to disk, logs, or telemetry.

Required class: MemoryStore

Methods, and these signatures must stay stable:

- purge_expired(self, now: datetime | None = None) -> None
  Drop every conversation whose last activity is 15 minutes or older (WINDOW_TTL_SECONDS).

- append_message(self, conversation_id: str, text: str, now: datetime | None = None) -> list[WindowMessage]
  Store the anonymized text in RAM, refresh last activity, keep at most MAX_MESSAGES (oldest dropped),
  and return the chronological window. Call purge_expired first.

- low_outcomes_within(self, conversation_id: str, now: datetime | None = None) -> int
  Count Pattern-level LOW assessments already recorded for this conversation in the last
  ESCALATION_WINDOW_SECONDS. Do not count the assessment that has not been recorded yet.
  Call purge_expired first. Missing conversations return 0.

- record_assessment(self, conversation_id: str, severity: Severity, risk_score: float, now: datetime | None = None) -> None
  Remember this Pattern outcome for escalation counting. Persist the severity and timestamp, not a copy of the message
  beyond the text already stored by append_message. LOW timestamps survive the 10-message cap until TTL or reset.
  Call purge_expired first.

- reset(self, conversation_id: str | None = None) -> int
  None clears every conversation. Otherwise clear one id. Return how many conversations were removed.

All datetimes are timezone-aware UTC. A missing `now` means the current UTC time.
The store is safe for concurrent calls. Message text lives only inside this process.
"""

from __future__ import annotations

from datetime import datetime

from schemas import Severity, WindowMessage


class MemoryStore:
    def purge_expired(self, now: datetime | None = None) -> None:
        raise NotImplementedError

    def append_message(
        self, conversation_id: str, text: str, now: datetime | None = None
    ) -> list[WindowMessage]:
        raise NotImplementedError

    def low_outcomes_within(self, conversation_id: str, now: datetime | None = None) -> int:
        raise NotImplementedError

    def record_assessment(
        self,
        conversation_id: str,
        severity: Severity,
        risk_score: float,
        now: datetime | None = None,
    ) -> None:
        raise NotImplementedError

    def reset(self, conversation_id: str | None = None) -> int:
        raise NotImplementedError
