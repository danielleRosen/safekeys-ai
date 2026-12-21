"""Frozen HTTP and agent contracts. Phase agents must import these models and constants and must not redefine them."""

from __future__ import annotations

import re
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

MAX_MESSAGES = 10
WINDOW_TTL_SECONDS = 15 * 60
ESCALATION_WINDOW_SECONDS = 10 * 60
ESCALATION_LOW_COUNT = 3
LOW_THRESHOLD = 0.4
HIGH_THRESHOLD = 0.8
HOTLINES = ["105", "1201", "100", "101"]
MODEL_NAME = "gpt-4o-mini"
ALLOWED_REDACTION_TOKENS = frozenset(
    {
        "PHONE",
        "EMAIL",
        "NAME",
        "PERSON",
        "LOCATION",
        "ADDRESS",
        "URL",
        "ID",
        "SCHOOL",
        "AGE",
        "DATE",
    }
)

_REDACTION_TOKEN = re.compile(r"\[([A-Z][A-Z0-9_]*)\]")


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ThreatCategory(str, Enum):
    NONE = "none"
    HUMOR = "humor"
    BULLYING = "bullying"
    SHAMING = "shaming"
    GROOMING = "grooming"
    SELF_HARM = "self_harm"
    THREAT = "threat"
    EXTORTION = "extortion"
    SEXUAL_HARASSMENT = "sexual_harassment"
    PHOTO_REQUEST = "photo_request"
    OTHER = "other"


def severity_from_score(score: float) -> Severity:
    """Routing key is the numeric score. Below 0.4 is LOW, 0.8 and above is HIGH, everything between is MEDIUM."""
    if score < LOW_THRESHOLD:
        return Severity.LOW
    if score >= HIGH_THRESHOLD:
        return Severity.HIGH
    return Severity.MEDIUM


def extract_redaction_tokens(text: str) -> list[str]:
    """Return unique allow-listed redaction-token names in order, such as PHONE.

    Bracketed words outside the allow-list are ignored, so chat text cannot be copied into telemetry.
    """
    found: list[str] = []
    for name in _REDACTION_TOKEN.findall(text):
        if name in ALLOWED_REDACTION_TOKENS and name not in found:
            found.append(name)
    return found


class AnalyzeRequest(BaseModel):
    conversation_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class AnalyzeResponse(BaseModel):
    conversation_id: str
    severity: Severity
    risk_score: float = Field(ge=0.0, le=1.0)
    escalation: bool
    threat_category: ThreatCategory
    suggested_responses: list[str] = Field(default_factory=list)
    emergency: bool = False
    hotlines: list[str] = Field(default_factory=list)


class ResetRequest(BaseModel):
    conversation_id: str | None = None


class ResetResponse(BaseModel):
    cleared: int = Field(ge=0)


class TimelinePoint(BaseModel):
    timestamp: datetime
    severity: Severity
    threat_category: ThreatCategory
    escalation: bool
    emergency: bool
    redaction_tokens: list[str] = Field(default_factory=list)


class RedactionProof(BaseModel):
    timestamp: datetime
    tokens_observed: list[str] = Field(default_factory=list)
    message_text_stored: bool = False

    def model_post_init(self, __context: object) -> None:
        if self.message_text_stored:
            raise ValueError("telemetry must not store message text")


class TelemetryResponse(BaseModel):
    timeline: list[TimelinePoint] = Field(default_factory=list)
    threat_counts: dict[str, int] = Field(default_factory=dict)
    redaction_proof: list[RedactionProof] = Field(default_factory=list)


class WindowMessage(BaseModel):
    text: str
    recorded_at: datetime


class PatternAssessment(BaseModel):
    severity: Severity
    risk_score: float = Field(ge=0.0, le=1.0)
    threat_category: ThreatCategory


class GuardianAlert(BaseModel):
    emergency: bool
    hotlines: list[str] = Field(default_factory=list)


class GraphOutput(BaseModel):
    severity: Severity
    risk_score: float = Field(ge=0.0, le=1.0)
    threat_category: ThreatCategory
    suggested_responses: list[str] = Field(default_factory=list)
    emergency: bool = False
    hotlines: list[str] = Field(default_factory=list)
    agents_invoked: list[str] = Field(default_factory=list)
