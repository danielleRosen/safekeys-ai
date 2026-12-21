from schemas import (
    HIGH_THRESHOLD,
    LOW_THRESHOLD,
    RedactionProof,
    Severity,
    extract_redaction_tokens,
    severity_from_score,
)


def test_severity_bands():
    assert severity_from_score(0.0) is Severity.LOW
    assert severity_from_score(LOW_THRESHOLD - 0.01) is Severity.LOW
    assert severity_from_score(LOW_THRESHOLD) is Severity.MEDIUM
    assert severity_from_score(0.79) is Severity.MEDIUM
    assert severity_from_score(HIGH_THRESHOLD) is Severity.HIGH
    assert severity_from_score(1.0) is Severity.HIGH


def test_redaction_tokens_are_names_only():
    assert extract_redaction_tokens("call [PHONE] near [LOCATION] and [PHONE]") == [
        "PHONE",
        "LOCATION",
    ]
    assert extract_redaction_tokens("no tokens here") == []
    assert extract_redaction_tokens("see you [MEET_AFTER_SCHOOL] at [PHONE]") == ["PHONE"]


def test_redaction_proof_rejects_stored_text():
    try:
        RedactionProof(timestamp=__import__("datetime").datetime.now(__import__("datetime").timezone.utc), message_text_stored=True)
    except ValueError:
        return
    raise AssertionError("message text must not be storable in telemetry proof")
