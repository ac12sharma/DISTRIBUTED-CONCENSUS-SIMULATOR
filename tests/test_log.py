"""Unit tests for the replicated log and its matching/conflict rules."""

from __future__ import annotations

import pytest

from raft.log import Log, LogEntry


def test_empty_log_has_sentinel_semantics() -> None:
    log = Log()
    assert len(log) == 0
    assert log.last_index == 0
    assert log.last_term == 0
    # The index-0 sentinel makes prev_log checks for the first entry trivially true.
    assert log.has_entry(0, 0) is True


def test_append_command_assigns_sequential_indices_and_term() -> None:
    log = Log()
    e1 = log.append_command(term=1, command="SET a 1")
    e2 = log.append_command(term=1, command="SET b 2")
    e3 = log.append_command(term=2, command="SET c 3")
    assert (e1.index, e2.index, e3.index) == (1, 2, 3)
    assert log.last_index == 3
    assert log.last_term == 2
    assert log.term_at(1) == 1 and log.term_at(3) == 2


def test_has_entry_matches_index_and_term() -> None:
    log = Log()
    log.append_command(term=1, command="x")
    log.append_command(term=2, command="y")
    assert log.has_entry(1, 1) is True
    assert log.has_entry(2, 2) is True
    assert log.has_entry(2, 1) is False  # right index, wrong term
    assert log.has_entry(5, 2) is False  # out of range


def test_term_at_out_of_range_raises() -> None:
    log = Log()
    log.append_command(term=1, command="x")
    with pytest.raises(IndexError):
        log.term_at(2)


def test_entries_from_returns_tail() -> None:
    log = Log()
    for i in range(1, 4):
        log.append_command(term=1, command=f"c{i}")
    tail = log.entries_from(2)
    assert [e.index for e in tail] == [2, 3]
    assert log.entries_from(99) == []


def test_append_entries_appends_new_entries() -> None:
    log = Log()
    incoming = [LogEntry(term=1, index=1, command="a"), LogEntry(term=1, index=2, command="b")]
    log.append_entries(prev_index=0, entries=incoming)
    assert log.last_index == 2
    assert log.get(1).command == "a" and log.get(2).command == "b"


def test_append_entries_is_idempotent_for_matching_entries() -> None:
    """Re-delivering entries that already agree must not truncate the log."""
    log = Log()
    log.append_command(term=1, command="a")
    log.append_command(term=1, command="b")
    log.append_command(term=1, command="c")
    # A heartbeat / duplicate carrying entries the follower already has.
    log.append_entries(
        prev_index=0,
        entries=[LogEntry(1, 1, "a"), LogEntry(1, 2, "b")],
    )
    assert log.last_index == 3  # nothing dropped
    assert [log.get(i).command for i in (1, 2, 3)] == ["a", "b", "c"]


def test_append_entries_truncates_on_term_conflict() -> None:
    """A conflicting entry deletes it and everything after, then appends."""
    log = Log()
    log.append_command(term=1, command="a")
    log.append_command(term=1, command="b")
    log.append_command(term=1, command="c")  # this one will be overwritten
    log.append_entries(
        prev_index=1,
        entries=[LogEntry(2, 2, "b2"), LogEntry(2, 3, "c2"), LogEntry(2, 4, "d")],
    )
    assert log.last_index == 4
    assert log.term_at(2) == 2 and log.get(2).command == "b2"
    assert log.get(3).command == "c2"
    assert log.get(4).command == "d"


def test_log_serialization_round_trip() -> None:
    log = Log()
    log.append_command(term=1, command="SET a 1")
    log.append_command(term=3, command="DEL a")
    restored = Log.from_list(log.to_list())
    assert restored.last_index == log.last_index
    assert restored.last_term == log.last_term
    assert restored.to_list() == log.to_list()


def test_log_entry_dict_round_trip() -> None:
    entry = LogEntry(term=7, index=4, command="APPEND k v")
    assert LogEntry.from_dict(entry.to_dict()) == entry
