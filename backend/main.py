"""PHASE 2 HTTP AGENT OWNS THIS FILE.

FastAPI entrypoint. `uvicorn main:app --reload --port 8000` from this directory.
Swagger remains the default FastAPI `/docs`.

Required:
- create_app(memory=None, telemetry=None) -> FastAPI
  Default constructs MemoryStore and TelemetryStore.
  Module-level `app = create_app()`.
- POST /analyze accepts AnalyzeRequest and returns AnalyzeResponse.
  Purge expired windows, append the anonymized text, run analyze_messages on the window texts,
  then record_assessment with the Pattern severity and score.
  If the graph severity is LOW and low_outcomes_within counted at least
  ESCALATION_LOW_COUNT - 1 prior LOWs before this assessment was recorded,
  set escalation true, promote the response severity to MEDIUM, keep the original risk_score,
  leave emergency false, and fill suggested_responses from suggest_alternatives.
  The prior-LOW count must be taken before record_assessment.
  MEDIUM and HIGH keep the graph severity. Escalation is false unless the promotion above fires.
  HIGH keeps emergency true and the graph hotlines.
  After a successful analysis, record an anonymous telemetry event.
  Pass extract_redaction_tokens(text) as token names only.
  Logs may include conversation id and severity, never message text.
- GET /telemetry returns TelemetryStore.snapshot().
- POST /reset accepts ResetRequest. conversation_id null clears every window.
  Returns ResetResponse. Does not clear telemetry.
- Load OPENAI_API_KEY from the environment and from `.env` in this directory.
  Production runners are installed at app startup when a key is present.
  Missing key must not crash import; tests call configure_runners themselves.
"""

from __future__ import annotations

from fastapi import FastAPI


def create_app(memory=None, telemetry=None) -> FastAPI:
    raise NotImplementedError


app = FastAPI(title="SafeKeys AI", docs_url="/docs")
