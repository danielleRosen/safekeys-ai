from datetime import datetime, timedelta, timezone
from threading import Barrier, Thread

import pytest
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
    copilot_calls = {"n": 0}

    def pattern(messages: list[str]) -> PatternAssessment:
        return PatternAssessment(
            severity=Severity.LOW, risk_score=0.2, threat_category=ThreatCategory.BULLYING
        )

    def copilot(messages: list[str], assessment: PatternAssessment) -> list[str]:
        copilot_calls["n"] += 1
        return ["אפשר לדבר על זה?", "בוא נעצור רגע", "אני פה אם תרצה"]

    def guardian(messages: list[str], assessment: PatternAssessment) -> GuardianAlert:
        return GuardianAlert(emergency=True, hotlines=list(HOTLINES))

    configure_runners(pattern, copilot, guardian)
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
    assert copilot_calls["n"] == 1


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


def _runners(pattern):
    def copilot(messages: list[str], assessment: PatternAssessment) -> list[str]:
        return ["אפשר לדבר על זה?", "בוא נעצור רגע", "אני פה אם תרצה"]

    def guardian(messages: list[str], assessment: PatternAssessment) -> GuardianAlert:
        return GuardianAlert(emergency=True, hotlines=list(HOTLINES))

    configure_runners(pattern, copilot, guardian)


def test_failed_analysis_does_not_keep_the_message():
    seen: list[list[str]] = []
    attempts = {"n": 0}

    def pattern(messages: list[str]) -> PatternAssessment:
        seen.append(list(messages))
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("pattern failed")
        return PatternAssessment(
            severity=Severity.LOW, risk_score=0.1, threat_category=ThreatCategory.NONE
        )

    _runners(pattern)
    client, _memory = _client()
    with client:
        with pytest.raises(RuntimeError, match="pattern failed"):
            client.post("/analyze", json={"conversation_id": "c1", "text": "נכשלה"})
        response = client.post("/analyze", json={"conversation_id": "c1", "text": "הבאה"})
    assert response.status_code == 200
    assert seen[-1] == ["הבאה"]


def test_escalation_copilot_failure_does_not_keep_the_message():
    seen: list[list[str]] = []

    def pattern(messages: list[str]) -> PatternAssessment:
        seen.append(list(messages))
        return PatternAssessment(
            severity=Severity.LOW, risk_score=0.2, threat_category=ThreatCategory.BULLYING
        )

    def copilot(messages: list[str], assessment: PatternAssessment) -> list[str]:
        if "שלישית" in messages:
            raise RuntimeError("copilot failed")
        return ["אפשר לדבר על זה?", "בוא נעצור רגע", "אני פה אם תרצה"]

    def guardian(messages: list[str], assessment: PatternAssessment) -> GuardianAlert:
        return GuardianAlert(emergency=False, hotlines=[])

    configure_runners(pattern, copilot, guardian)
    clock = Clock(T0)
    client, _memory = _client(clock)
    with client:
        client.post("/analyze", json={"conversation_id": "c1", "text": "אחת"})
        clock.moment = T0 + timedelta(minutes=1)
        client.post("/analyze", json={"conversation_id": "c1", "text": "שתיים"})
        clock.moment = T0 + timedelta(minutes=2)
        with pytest.raises(RuntimeError, match="copilot failed"):
            client.post("/analyze", json={"conversation_id": "c1", "text": "שלישית"})
        clock.moment = T0 + timedelta(minutes=3)
        client.post("/analyze", json={"conversation_id": "c1", "text": "רביעית"})
    assert seen[-1] == ["אחת", "שתיים", "רביעית"]


def test_high_copilot_error_still_returns_hotlines():
    seen: list[list[str]] = []

    def pattern(messages: list[str]) -> PatternAssessment:
        seen.append(list(messages))
        return PatternAssessment(
            severity=Severity.HIGH, risk_score=0.93, threat_category=ThreatCategory.THREAT
        )

    def copilot(messages: list[str], assessment: PatternAssessment) -> list[str]:
        raise RuntimeError("copilot failed")

    def guardian(messages: list[str], assessment: PatternAssessment) -> GuardianAlert:
        return GuardianAlert(emergency=True, hotlines=list(HOTLINES))

    configure_runners(pattern, copilot, guardian)
    client, _memory = _client()
    with client:
        response = client.post("/analyze", json={"conversation_id": "c1", "text": "דחוף"})
        client.post("/analyze", json={"conversation_id": "c1", "text": "המשך"})
    body = response.json()
    assert response.status_code == 200
    assert body["emergency"] is True
    assert body["hotlines"] == HOTLINES
    assert body["suggested_responses"] == []
    assert seen[-1] == ["דחוף", "המשך"]


def test_overlapping_lows_escalate_one_of_the_pair():
    barrier = Barrier(2)
    armed = {"on": False}

    def pattern(messages: list[str]) -> PatternAssessment:
        if armed["on"]:
            barrier.wait(timeout=5)
        return PatternAssessment(
            severity=Severity.LOW, risk_score=0.2, threat_category=ThreatCategory.BULLYING
        )

    _runners(pattern)
    client, _memory = _client()
    results: list[bool] = []
    failures: list[BaseException] = []

    def hit(text: str) -> None:
        try:
            response = client.post("/analyze", json={"conversation_id": "c1", "text": text})
            results.append(response.json()["escalation"])
        except BaseException as exc:  # noqa: BLE001 - report any thread failure
            failures.append(exc)

    with client:
        client.post("/analyze", json={"conversation_id": "c1", "text": "ראשון"})
        armed["on"] = True
        threads = [Thread(target=hit, args=("שני",)), Thread(target=hit, args=("שלישי",))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
    assert failures == []
    assert sorted(results) == [False, True]


def test_configured_runners_stay_when_api_key_is_present(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def forbid_production_runners(api_key=None):
        raise AssertionError("production runners replaced the test doubles")

    monkeypatch.setattr("main.build_production_runners", forbid_production_runners)
    seen = _install(lambda text: (0.1, ThreatCategory.NONE))
    client, _memory = _client()
    with client:
        response = client.post("/analyze", json={"conversation_id": "c1", "text": "שלום"})
    assert response.status_code == 200
    assert seen == [["שלום"]]


def test_unknown_redaction_phrase_is_not_in_telemetry():
    _install(lambda text: (0.1, ThreatCategory.NONE))
    client, _memory = _client()
    with client:
        client.post(
            "/analyze",
            json={"conversation_id": "c1", "text": "ניפגש [MEET_AFTER_SCHOOL] ב [PHONE]"},
        )
        telemetry = client.get("/telemetry")
    snap = telemetry.json()
    assert snap["redaction_proof"][0]["tokens_observed"] == ["PHONE"]
    assert "MEET_AFTER_SCHOOL" not in telemetry.text


def test_docs_are_available():
    _install(lambda text: (0.1, ThreatCategory.NONE))
    client, _memory = _client()
    with client:
        response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger" in response.text.lower()
