from datetime import datetime, timedelta, timezone
from threading import Barrier, Thread

import pytest

from memory import MemoryStore
from schemas import (
    ESCALATION_WINDOW_SECONDS,
    MAX_MESSAGES,
    WINDOW_TTL_SECONDS,
    Severity,
)

T0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


def test_eleventh_message_drops_oldest_and_keeps_chronological_order():
    store = MemoryStore()
    window = []
    for index in range(MAX_MESSAGES + 1):
        window = store.append_message("c", f"m{index}", T0 + timedelta(seconds=index))

    assert [message.text for message in window] == [f"m{index}" for index in range(1, MAX_MESSAGES + 1)]
    assert [message.recorded_at for message in window] == [
        T0 + timedelta(seconds=index) for index in range(1, MAX_MESSAGES + 1)
    ]


def test_append_refreshes_last_activity():
    store = MemoryStore()
    store.append_message("c", "first", T0)
    later = T0 + timedelta(minutes=10)
    store.append_message("c", "second", later)

    # Fifteen minutes after the first message, five after the second.
    window = store.append_message("c", "third", T0 + timedelta(seconds=WINDOW_TTL_SECONDS))
    assert [message.text for message in window] == ["first", "second", "third"]


def test_window_expires_at_ttl_and_remains_one_second_before():
    store = MemoryStore()
    store.append_message("stale", "old", T0)
    store.append_message("fresh", "keep", T0)

    almost = T0 + timedelta(seconds=WINDOW_TTL_SECONDS - 1)
    assert [message.text for message in store.append_message("fresh", "still", almost)] == [
        "keep",
        "still",
    ]

    expired_at = T0 + timedelta(seconds=WINDOW_TTL_SECONDS)
    assert store.low_outcomes_within("stale", expired_at) == 0
    restarted = store.append_message("stale", "new", expired_at)
    assert [message.text for message in restarted] == ["new"]

    # fresh was touched one second before the TTL boundary, so it is still here.
    fresh = store.append_message("fresh", "next", expired_at)
    assert [message.text for message in fresh] == ["keep", "still", "next"]


def test_low_outcomes_count_only_recorded_lows_inside_the_window():
    store = MemoryStore()
    store.append_message("c", "hello", T0)
    assert store.low_outcomes_within("c", T0) == 0

    store.record_assessment("c", Severity.LOW, 0.1, T0)
    store.record_assessment("c", Severity.LOW, 0.2, T0 + timedelta(minutes=3))
    assert store.low_outcomes_within("c", T0 + timedelta(minutes=4)) == 2

    third_at = T0 + timedelta(minutes=4)
    assert store.low_outcomes_within("c", third_at) == 2
    store.record_assessment("c", Severity.LOW, 0.3, third_at)
    assert store.low_outcomes_within("c", third_at) == 3

    store.record_assessment("c", Severity.MEDIUM, 0.5, third_at)
    store.record_assessment("c", Severity.HIGH, 0.9, third_at)
    assert store.low_outcomes_within("c", third_at) == 3

    exactly = T0 + timedelta(seconds=ESCALATION_WINDOW_SECONDS)
    assert store.low_outcomes_within("c", exactly) == 2
    just_inside = exactly - timedelta(seconds=1)
    assert store.low_outcomes_within("c", just_inside) == 3


def test_low_timestamps_survive_the_message_cap_and_a_missing_conversation_is_zero():
    store = MemoryStore()
    assert store.low_outcomes_within("missing", T0) == 0

    for index in range(3):
        store.record_assessment("c", Severity.LOW, 0.2, T0 + timedelta(seconds=index))

    for index in range(MAX_MESSAGES + 2):
        window = store.append_message("c", f"m{index}", T0 + timedelta(seconds=index))

    assert len(window) == MAX_MESSAGES
    assert window[0].text == "m2"
    assert store.low_outcomes_within("c", T0 + timedelta(seconds=30)) == 3


def test_record_assessment_without_messages_keeps_a_low_timestamp_and_no_invented_text():
    store = MemoryStore()
    store.record_assessment("shell", Severity.LOW, 0.2, T0)
    window = store.append_message("shell", "first real text", T0 + timedelta(seconds=5))
    assert [message.text for message in window] == ["first real text"]
    assert store.low_outcomes_within("shell", T0 + timedelta(seconds=5)) == 1

    store.record_assessment("other", Severity.MEDIUM, 0.6, T0)
    assert store.low_outcomes_within("other", T0) == 0


def test_reset_one_id_leaves_the_other_and_reset_none_clears_all():
    store = MemoryStore()
    store.append_message("a", "alpha", T0)
    store.append_message("b", "beta", T0)
    store.record_assessment("a", Severity.LOW, 0.1, T0)
    store.record_assessment("b", Severity.LOW, 0.1, T0)

    assert store.reset("a") == 1
    assert store.reset("a") == 0
    assert store.low_outcomes_within("a", T0) == 0
    assert [message.text for message in store.append_message("b", "beta-2", T0)] == ["beta", "beta-2"]
    assert store.low_outcomes_within("b", T0) == 1

    assert store.reset(None) == 1
    assert store.append_message("b", "fresh", T0)[0].text == "fresh"
    assert store.low_outcomes_within("b", T0) == 0
    assert store.reset("b") == 1

    store.append_message("x", "1", T0)
    store.append_message("y", "2", T0)
    assert store.reset(None) == 2
    assert store.reset(None) == 0


def test_naive_datetime_raises_value_error():
    store = MemoryStore()
    naive = datetime(2026, 6, 1, 12, 0)
    with pytest.raises(ValueError):
        store.purge_expired(naive)
    with pytest.raises(ValueError):
        store.append_message("c", "text", naive)
    with pytest.raises(ValueError):
        store.low_outcomes_within("c", naive)
    with pytest.raises(ValueError):
        store.record_assessment("c", Severity.LOW, 0.1, naive)
    assert store.reset(None) == 0


def test_two_threads_appending_different_conversations_keep_every_message():
    store = MemoryStore()
    barrier = Barrier(2)
    failures: list[BaseException] = []

    def append_many(conversation_id: str) -> None:
        try:
            barrier.wait(timeout=5)
            for index in range(30):
                store.append_message(
                    conversation_id,
                    f"{conversation_id}-{index}",
                    T0 + timedelta(milliseconds=index),
                )
        except BaseException as exc:  # noqa: BLE001 - report any thread failure
            failures.append(exc)

    threads = [
        Thread(target=append_many, args=("left",)),
        Thread(target=append_many, args=("right",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert failures == []
    assert all(not thread.is_alive() for thread in threads)

    left = store.append_message("left", "left-tail", T0 + timedelta(seconds=1))
    right = store.append_message("right", "right-tail", T0 + timedelta(seconds=1))
    assert [message.text for message in left] == [f"left-{index}" for index in range(21, 30)] + ["left-tail"]
    assert [message.text for message in right] == [f"right-{index}" for index in range(21, 30)] + ["right-tail"]


def test_append_and_assess_returns_distinct_prior_counts_under_contention():
    store = MemoryStore()
    store.record_assessment("c", Severity.LOW, 0.1, T0)
    barrier = Barrier(2)
    priors: list[int] = []
    failures: list[BaseException] = []

    def commit(text: str) -> None:
        try:
            barrier.wait(timeout=5)
            prior, _trimmed = store.append_and_assess(
                "c", text, Severity.LOW, 0.2, T0 + timedelta(seconds=1)
            )
            priors.append(prior)
        except BaseException as exc:  # noqa: BLE001 - report any thread failure
            failures.append(exc)

    threads = [Thread(target=commit, args=("one",)), Thread(target=commit, args=("two",))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert failures == []
    assert sorted(priors) == [1, 2]


def test_rollback_removes_the_turn_and_restores_a_trimmed_message():
    store = MemoryStore()
    for index in range(MAX_MESSAGES):
        store.append_message("c", f"m{index}", T0 + timedelta(seconds=index))
    moment = T0 + timedelta(seconds=MAX_MESSAGES)
    prior, trimmed = store.append_and_assess("c", "newest", Severity.LOW, 0.2, moment)
    assert prior == 0
    assert trimmed is not None
    assert trimmed.text == "m0"
    assert store.low_outcomes_within("c", moment) == 1

    store.rollback_turn("c", "newest", Severity.LOW, moment, trimmed)
    assert store.message_texts("c", moment) == [f"m{index}" for index in range(MAX_MESSAGES)]
    assert store.low_outcomes_within("c", moment) == 0


def test_empty_text_is_stored_when_the_caller_sends_it():
    store = MemoryStore()
    window = store.append_message("c", "", T0)
    assert len(window) == 1
    assert window[0].text == ""
    assert window[0].recorded_at == T0
