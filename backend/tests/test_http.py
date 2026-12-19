from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from agents import configure_runners
from main import create_app
from memory import MemoryStore
from schemas import HOTLINES, WINDOW_TTL_SECONDS, GuardianAlert, PatternAssessment, Severity, ThreatCategory
from telemetry import TelemetryStore

T0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment


def _install(score_for_text):
    seen: list[list[str]] = []

    def pattern(messages: list[str]) -> PatternAssessment:
        seen.append(list(messages))
        score, category = score_for_text(messages[-1])
        return PatternAssessment(
            severity=Severity.LOW,
            risk_score=score,
            threat_category=category,
        )

    def copilot(messages: list[str], assessment: PatternAssessment) -> list[str]:
        return ["אפשר לדבר על זה?", "בוא נעצור רגע", "אני פה אם תרצה"]

    def guardian(messages: list[str], assessment: PatternAssessment) -> GuardianAlert:
        return GuardianAlert(emergency=True, hotlines=list(HOTLINES))

    configure_runners(pattern, copilot, guardian)
    return seen


def _client(clock: Clock | None = None):
    memory = MemoryStore()
    telemetry = TelemetryStore()
    app = create_app(memory=memory, telemetry=telemetry, clock=clock or Clock(T0))
    return TestClient(app), memory


def test_low_message_ends_without_suggestions():
    _install(lambda text: (0.15, ThreatCategory.HUMOR))
    client, _memory = _client()
    with client:
        response = client.post("/analyze", json={"conversation_id": "c1", "text": "סתם בדיחה"})
    assert response.status_code == 200
    body = response.json()
    assert body["severity"] == "LOW"
    assert body["escalation"] is False
    assert body["suggested_responses"] == []
    assert body["emergency"] is False
    assert body["hotlines"] == []


def test_medium_message_returns_three_alternatives():
    _install(lambda text: (0.55, ThreatCategory.BULLYING))
    client, _memory = _client()
    with client:
        response = client.post("/analyze", json={"conversation_id": "c1", "text": "אתה דפוק"})
    body = response.json()
    assert body["severity"] == "MEDIUM"
    assert len(body["suggested_responses"]) == 3
    assert body["emergency"] is False


def test_high_message_sets_emergency_and_anonymous_telemetry():
    secret = "תשלח תמונה עכשיו"
    _install(lambda text: (0.92, ThreatCategory.PHOTO_REQUEST))
    client, _memory = _client()
    with client:
        response = client.post("/analyze", json={"conversation_id": "c1", "text": secret})
        telemetry = client.get("/telemetry")
    body = response.json()
    assert body["severity"] == "HIGH"
    assert body["emergency"] is True
    assert body["hotlines"] == HOTLINES
    assert len(body["suggested_responses"]) == 3
    snap = telemetry.json()
    assert snap["timeline"][0]["severity"] == "HIGH"
    assert snap["timeline"][0]["emergency"] is True
    assert snap["threat_counts"]["photo_request"] == 1
    dumped = telemetry.text
    assert secret not in dumped
    assert "תמונה" not in dumped


def test_three_lows_within_ten_minutes_escalate():
    _install(lambda text: (0.2, ThreatCategory.BULLYING))
    clock = Clock(T0)
    client, _memory = _client(clock)
    with client:
        first = client.post("/analyze", json={"conversation_id": "c1", "text": "עלבון אחד"})
        clock.moment = T0 + timedelta(minutes=3)
        second = client.post("/analyze", json={"conversation_id": "c1", "text": "עלבון שני"})
        clock.moment = T0 + timedelta(minutes=6)
        third = client.post("/analyze", json={"conversation_id": "c1", "text": "עלבון שלישי"})
        telemetry = client.get("/telemetry")
    assert first.json()["severity"] == "LOW"
    assert second.json()["severity"] == "LOW"
    body = third.json()
    assert body["severity"] == "MEDIUM"
    assert body["escalation"] is True
    assert body["risk_score"] == 0.2
    assert len(body["suggested_responses"]) == 3
    assert body["emergency"] is False
    assert telemetry.json()["timeline"][-1]["escalation"] is True


def test_reset_clears_conversation_context():
    seen = _install(lambda text: (0.1, ThreatCategory.NONE))
    client, _memory = _client()
    with client:
        client.post("/analyze", json={"conversation_id": "c1", "text": "הודעה ראשונה"})
        reset = client.post("/reset", json={"conversation_id": "c1"})
        client.post("/analyze", json={"conversation_id": "c1", "text": "הודעה חדשה"})
    assert reset.json()["cleared"] == 1
    assert seen[-1] == ["הודעה חדשה"]


def test_reset_without_id_clears_every_window():
    _install(lambda text: (0.1, ThreatCategory.NONE))
    client, _memory = _client()
    with client:
        client.post("/analyze", json={"conversation_id": "a", "text": "א"})
        client.post("/analyze", json={"conversation_id": "b", "text": "ב"})
        reset = client.post("/reset", json={})
    assert reset.json()["cleared"] == 2


def test_redaction_tokens_stay_out_of_message_text_in_telemetry():
    raw = "תתקשר אליי ב [PHONE] ליד [LOCATION]"
    _install(lambda text: (0.1, ThreatCategory.NONE))
    client, _memory = _client()
    with client:
        client.post("/analyze", json={"conversation_id": "c1", "text": raw})
        telemetry = client.get("/telemetry")
    snap = telemetry.json()
    assert snap["redaction_proof"][0]["tokens_observed"] == ["PHONE", "LOCATION"]
    assert snap["redaction_proof"][0]["message_text_stored"] is False
    assert raw not in telemetry.text
    assert "תתקשר" not in telemetry.text


def test_window_expires_after_fifteen_minutes():
    seen = _install(lambda text: (0.1, ThreatCategory.NONE))
    clock = Clock(T0)
    client, _memory = _client(clock)
    with client:
        client.post("/analyze", json={"conversation_id": "c1", "text": "ישנה"})
        clock.moment = T0 + timedelta(seconds=WINDOW_TTL_SECONDS)
        client.post("/analyze", json={"conversation_id": "c1", "text": "חדשה"})
    assert seen[-1] == ["חדשה"]


def test_docs_are_available():
    _install(lambda text: (0.1, ThreatCategory.NONE))
    client, _memory = _client()
    with client:
        response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger" in response.text.lower()
