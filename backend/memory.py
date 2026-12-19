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

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from threading import Lock

from schemas import (
    ESCALATION_WINDOW_SECONDS,
    MAX_MESSAGES,
    WINDOW_TTL_SECONDS,
    Severity,
    WindowMessage,
)

_WINDOW_TTL = timedelta(seconds=WINDOW_TTL_SECONDS)
_ESCALATION_WINDOW = timedelta(seconds=ESCALATION_WINDOW_SECONDS)


@dataclass
class _Assessment:
    """Pattern outcome kept for escalation counting. No message text."""

    severity: Severity
    risk_score: float
    recorded_at: datetime


@dataclass
class _Conversation:
    last_activity: datetime
    messages: list[WindowMessage] = field(default_factory=list)
    assessments: list[_Assessment] = field(default_factory=list)


class MemoryStore:
    def __init__(self) -> None:
        self._lock = Lock()
        self._conversations: dict[str, _Conversation] = {}

    def purge_expired(self, now: datetime | None = None) -> None:
        moment = self._require_utc(now)
        with self._lock:
            self._purge_expired(moment)

    def append_message(
        self, conversation_id: str, text: str, now: datetime | None = None
    ) -> list[WindowMessage]:
        moment = self._require_utc(now)
        with self._lock:
            self._purge_expired(moment)
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                conversation = _Conversation(last_activity=moment)
                self._conversations[conversation_id] = conversation
            conversation.messages.append(WindowMessage(text=text, recorded_at=moment))
            if len(conversation.messages) > MAX_MESSAGES:
                del conversation.messages[: len(conversation.messages) - MAX_MESSAGES]
            conversation.last_activity = moment
            return [message.model_copy() for message in conversation.messages]

    def low_outcomes_within(self, conversation_id: str, now: datetime | None = None) -> int:
        moment = self._require_utc(now)
        with self._lock:
            self._purge_expired(moment)
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                return 0
            return sum(
                1
                for assessment in conversation.assessments
                if assessment.severity == Severity.LOW
                and moment - assessment.recorded_at < _ESCALATION_WINDOW
            )

    def record_assessment(
        self,
        conversation_id: str,
        severity: Severity,
        risk_score: float,
        now: datetime | None = None,
    ) -> None:
        moment = self._require_utc(now)
        with self._lock:
            self._purge_expired(moment)
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                conversation = _Conversation(last_activity=moment)
                self._conversations[conversation_id] = conversation
            conversation.assessments.append(
                _Assessment(severity=severity, risk_score=risk_score, recorded_at=moment)
            )
            conversation.last_activity = moment

    def reset(self, conversation_id: str | None = None) -> int:
        with self._lock:
            if conversation_id is None:
                removed = len(self._conversations)
                self._conversations.clear()
                return removed
            if conversation_id not in self._conversations:
                return 0
            del self._conversations[conversation_id]
            return 1

    def _require_utc(self, now: datetime | None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
            raise ValueError("now must be timezone-aware UTC")
        return now.astimezone(timezone.utc)

    def _purge_expired(self, now: datetime) -> None:
        expired = [
            conversation_id
            for conversation_id, conversation in self._conversations.items()
            if now - conversation.last_activity >= _WINDOW_TTL
        ]
        for conversation_id in expired:
            del self._conversations[conversation_id]
