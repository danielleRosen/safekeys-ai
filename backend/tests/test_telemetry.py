import inspect
import threading
from datetime import datetime, timedelta, timezone

import pytest

from schemas import Severity, ThreatCategory
from telemetry import TelemetryStore


def _record(store: TelemetryStore, **overrides: object) -> None:
    payload = {
        "severity": Severity.LOW,
        "threat_category": ThreatCategory.NONE,
        "escalation": False,
        "emergency": False,
        "redaction_tokens": [],
        "now": datetime(2026, 1, 1, tzinfo=timezone.utc),
    }
    payload.update(overrides)
    store.record_event(**payload)


def test_empty_snapshot():
    snap = TelemetryStore().snapshot()
    assert snap.timeline == []
    assert snap.threat_counts == {}
    assert snap.redaction_proof == []


def test_timeline_order_counts_and_flags():
    store = TelemetryStore()
    later = datetime(2026, 6, 2, 12, 0, tzinfo=timezone.utc)
    earlier = datetime(2026, 6, 1, 8, 0, tzinfo=timezone.utc)
    _record(
        store,
        severity=Severity.MEDIUM,
        threat_category=ThreatCategory.BULLYING,
        escalation=True,
        emergency=False,
        now=later,
    )
    _record(
        store,
        severity=Severity.HIGH,
        threat_category=ThreatCategory.NONE,
        escalation=False,
        emergency=True,
        now=earlier,
    )
    snap = store.snapshot()
    assert [point.timestamp for point in snap.timeline] == [earlier, later]
    assert snap.timeline[0].severity is Severity.HIGH
    assert snap.timeline[0].threat_category is ThreatCategory.NONE
    assert snap.timeline[0].escalation is False
    assert snap.timeline[0].emergency is True
    assert snap.timeline[1].severity is Severity.MEDIUM
    assert snap.timeline[1].threat_category is ThreatCategory.BULLYING
    assert snap.timeline[1].escalation is True
    assert snap.timeline[1].emergency is False
    assert snap.threat_counts["bullying"] == 1
    assert snap.threat_counts["none"] == 1


def test_redaction_proof_only_when_tokens_present():
    store = TelemetryStore()
    with_tokens = datetime(2026, 3, 1, tzinfo=timezone.utc)
    without_tokens = datetime(2026, 3, 2, tzinfo=timezone.utc)
    _record(
        store,
        redaction_tokens=["PHONE", "LOCATION", "PHONE"],
        now=with_tokens,
        threat_category=ThreatCategory.GROOMING,
    )
    _record(store, redaction_tokens=[], now=without_tokens)
    snap = store.snapshot()
    assert len(snap.timeline) == 2
    assert snap.timeline[0].redaction_tokens == ["PHONE", "LOCATION"]
    assert len(snap.redaction_proof) == 1
    proof = snap.redaction_proof[0]
    assert proof.timestamp == with_tokens
    assert proof.tokens_observed == ["PHONE", "LOCATION"]
    assert proof.message_text_stored is False


def test_record_event_has_no_text_or_conversation_parameter():
    signature = inspect.signature(TelemetryStore.record_event)
    names = list(signature.parameters)
    assert names == [
        "self",
        "severity",
        "threat_category",
        "escalation",
        "emergency",
        "redaction_tokens",
        "now",
    ]
    for name, param in signature.parameters.items():
        if name == "self":
            continue
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
    lowered = " ".join(names).lower()
    for forbidden in ("text", "message", "conversation", "payload", "content"):
        assert forbidden not in lowered


def test_naive_now_raises():
    store = TelemetryStore()
    with pytest.raises(ValueError):
        _record(store, now=datetime(2026, 1, 1))
    assert store.snapshot().timeline == []


def test_unknown_token_names_are_dropped():
    store = TelemetryStore()
    _record(store, redaction_tokens=["PHONE", "MEET_AFTER_SCHOOL"])
    snap = store.snapshot()
    assert snap.timeline[0].redaction_tokens == ["PHONE"]
    assert snap.redaction_proof[0].tokens_observed == ["PHONE"]
    assert "MEET_AFTER_SCHOOL" not in snap.model_dump_json()


def test_sentence_like_tokens_raise():
    store = TelemetryStore()
    for token in ("hello there", "call me", 12):
        with pytest.raises(ValueError):
            _record(store, redaction_tokens=[token])
    assert store.snapshot().timeline == []
    assert store.snapshot().redaction_proof == []


def test_concurrent_record_event_does_not_lose_events():
    store = TelemetryStore()
    count = 40
    start = datetime(2026, 4, 1, tzinfo=timezone.utc)
    barrier = threading.Barrier(count)

    def worker(index: int) -> None:
        barrier.wait()
        _record(
            store,
            threat_category=ThreatCategory.OTHER,
            now=start + timedelta(seconds=index),
            redaction_tokens=["PHONE"] if index % 2 == 0 else [],
        )

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    snap = store.snapshot()
    assert len(snap.timeline) == count
    assert snap.threat_counts["other"] == count
    assert len(snap.redaction_proof) == count // 2
    assert [point.timestamp for point in snap.timeline] == [
        start + timedelta(seconds=index) for index in range(count)
    ]
