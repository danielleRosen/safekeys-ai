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

- message_texts(self, conversation_id: str, now: datetime | None = None) -> list[str]
  Purge, then return a copy of the stored texts. Does not append.

- append_and_assess(...) -> tuple[int, WindowMessage | None]
  Under one lock: purge, append, count prior LOWs, record the assessment.
  Returns that prior count and the message dropped by the 10-message cap, if any.

- rollback_turn(...) -> None
  Remove one appended message and its matching assessment. Restore a trimmed message when provided.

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
            return self._count_lows(conversation, moment)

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

    def message_texts(self, conversation_id: str, now: datetime | None = None) -> list[str]:
        moment = self._require_utc(now)
        with self._lock:
            self._purge_expired(moment)
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                return []
            return [message.text for message in conversation.messages]

    def append_and_assess(
        self,
        conversation_id: str,
        text: str,
        severity: Severity,
        risk_score: float,
        now: datetime | None = None,
    ) -> tuple[int, WindowMessage | None]:
        """Append, count prior LOWs, and record the assessment without releasing the lock."""
        moment = self._require_utc(now)
        with self._lock:
            self._purge_expired(moment)
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                conversation = _Conversation(last_activity=moment)
                self._conversations[conversation_id] = conversation
            conversation.messages.append(WindowMessage(text=text, recorded_at=moment))
            trimmed: WindowMessage | None = None
            if len(conversation.messages) > MAX_MESSAGES:
                trimmed = conversation.messages.pop(0)
            prior_lows = self._count_lows(conversation, moment)
            conversation.assessments.append(
                _Assessment(severity=severity, risk_score=risk_score, recorded_at=moment)
            )
            conversation.last_activity = moment
            return prior_lows, trimmed

    def rollback_turn(
        self,
        conversation_id: str,
        text: str,
        severity: Severity,
        now: datetime,
        trimmed: WindowMessage | None = None,
    ) -> None:
        """Undo one append_and_assess call. Safe to call after a later step fails."""
        moment = self._require_utc(now)
        with self._lock:
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                if trimmed is None:
                    return
                restored = _Conversation(last_activity=trimmed.recorded_at, messages=[trimmed])
                self._conversations[conversation_id] = restored
                return
            self._remove_last_message(conversation, text, moment)
            self._remove_last_assessment(conversation, severity, moment)
            if trimmed is not None:
                conversation.messages.insert(0, trimmed)
            if not conversation.messages and not conversation.assessments:
                del self._conversations[conversation_id]
                return
            activity = [message.recorded_at for message in conversation.messages]
            activity.extend(item.recorded_at for item in conversation.assessments)
            conversation.last_activity = max(activity)

    def _require_utc(self, now: datetime | None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
            raise ValueError("now must be timezone-aware UTC")
        return now.astimezone(timezone.utc)

    def _count_lows(self, conversation: _Conversation, now: datetime) -> int:
        return sum(
            1
            for assessment in conversation.assessments
            if assessment.severity == Severity.LOW and now - assessment.recorded_at < _ESCALATION_WINDOW
        )

    def _remove_last_message(self, conversation: _Conversation, text: str, moment: datetime) -> None:
        for index in range(len(conversation.messages) - 1, -1, -1):
            message = conversation.messages[index]
            if message.text == text and message.recorded_at == moment:
                del conversation.messages[index]
                return

    def _remove_last_assessment(
        self, conversation: _Conversation, severity: Severity, moment: datetime
    ) -> None:
        for index in range(len(conversation.assessments) - 1, -1, -1):
            assessment = conversation.assessments[index]
            if assessment.severity == severity and assessment.recorded_at == moment:
                del conversation.assessments[index]
                return

    def _purge_expired(self, now: datetime) -> None:
        expired = [
            conversation_id
            for conversation_id, conversation in self._conversations.items()
            if now - conversation.last_activity >= _WINDOW_TTL
        ]
        for conversation_id in expired:
            del self._conversations[conversation_id]
