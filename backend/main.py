"""PHASE 2 HTTP AGENT OWNS THIS FILE.

FastAPI entrypoint. `uvicorn main:app --reload --port 8000` from this directory.
Swagger remains the default FastAPI `/docs`.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from fastapi import FastAPI

from agents import (
    analyze_messages,
    build_production_runners,
    configure_runners,
    suggest_alternatives,
)
from memory import MemoryStore
from schemas import (
    ESCALATION_LOW_COUNT,
    AnalyzeRequest,
    AnalyzeResponse,
    PatternAssessment,
    ResetRequest,
    ResetResponse,
    Severity,
    TelemetryResponse,
    extract_redaction_tokens,
    severity_from_score,
)
from telemetry import TelemetryStore

load_dotenv(Path(__file__).with_name(".env"))

logger = logging.getLogger("safekeys")

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def create_app(
    memory: MemoryStore | None = None,
    telemetry: TelemetryStore | None = None,
    clock: Clock | None = None,
) -> FastAPI:
    store = memory or MemoryStore()
    events = telemetry or TelemetryStore()
    now = clock or _utc_now

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if os.environ.get("OPENAI_API_KEY"):
            configure_runners(*build_production_runners())
        yield

    app = FastAPI(title="SafeKeys AI", docs_url="/docs", lifespan=lifespan)
    app.state.memory = store
    app.state.telemetry = events

    @app.post("/analyze", response_model=AnalyzeResponse)
    def analyze(payload: AnalyzeRequest) -> AnalyzeResponse:
        moment = now()
        store.purge_expired(moment)
        window = store.append_message(payload.conversation_id, payload.text, moment)
        texts = [message.text for message in window]
        result = analyze_messages(texts)
        pattern_severity = severity_from_score(result.risk_score)
        prior_lows = store.low_outcomes_within(payload.conversation_id, moment)
        store.record_assessment(
            payload.conversation_id, pattern_severity, result.risk_score, moment
        )

        severity = result.severity
        escalation = False
        suggestions = list(result.suggested_responses)
        emergency = result.emergency
        hotlines = list(result.hotlines)
        if pattern_severity is Severity.LOW and prior_lows >= ESCALATION_LOW_COUNT - 1:
            escalation = True
            severity = Severity.MEDIUM
            emergency = False
            hotlines = []
            suggestions = suggest_alternatives(
                texts,
                PatternAssessment(
                    severity=pattern_severity,
                    risk_score=result.risk_score,
                    threat_category=result.threat_category,
                ),
            )

        events.record_event(
            severity=severity,
            threat_category=result.threat_category,
            escalation=escalation,
            emergency=emergency,
            redaction_tokens=extract_redaction_tokens(payload.text),
            now=moment,
        )
        logger.info(
            "analyze conversation_id=%s severity=%s escalation=%s",
            payload.conversation_id,
            severity.value,
            escalation,
        )
        return AnalyzeResponse(
            conversation_id=payload.conversation_id,
            severity=severity,
            risk_score=result.risk_score,
            escalation=escalation,
            threat_category=result.threat_category,
            suggested_responses=suggestions,
            emergency=emergency,
            hotlines=hotlines,
        )

    @app.get("/telemetry", response_model=TelemetryResponse)
    def telemetry_snapshot() -> TelemetryResponse:
        store.purge_expired(now())
        return events.snapshot()

    @app.post("/reset", response_model=ResetResponse)
    def reset(payload: ResetRequest | None = None) -> ResetResponse:
        request = payload or ResetRequest()
        store.purge_expired(now())
        cleared = store.reset(request.conversation_id)
        logger.info("reset conversation_id=%s cleared=%s", request.conversation_id, cleared)
        return ResetResponse(cleared=cleared)

    return app


app = create_app()
