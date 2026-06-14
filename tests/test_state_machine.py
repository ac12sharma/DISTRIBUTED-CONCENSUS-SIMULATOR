"""Unit tests for the deterministic key/value state machine."""

from __future__ import annotations

import pytest

from raft.state_machine import KeyValueStateMachine, StateMachineError


def test_set_get_del() -> None:
    sm = KeyValueStateMachine()
    assert sm.apply("SET x 1") == "OK"
    assert sm.apply("GET x") == "1"
    assert sm.apply("DEL x") == "OK"
    assert sm.apply("GET x") == ""  # missing key reads as empty


def test_append_concatenates() -> None:
    sm = KeyValueStateMachine()
    sm.apply("SET x ab")
    assert sm.apply("APPEND x cd") == "abcd"
    assert sm.snapshot()["x"] == "abcd"


def test_value_with_spaces_is_preserved() -> None:
    sm = KeyValueStateMachine()
    assert sm.apply("SET greeting hello world") == "OK"
    assert sm.apply("GET greeting") == "hello world"


def test_unknown_verb_raises() -> None:
    sm = KeyValueStateMachine()
    with pytest.raises(StateMachineError):
        sm.apply("FROBNICATE x")


def test_malformed_command_raises() -> None:
    sm = KeyValueStateMachine()
    with pytest.raises(StateMachineError):
        sm.apply("SET onlykey")


def test_determinism_same_sequence_same_state() -> None:
    commands = ["SET a 1", "APPEND a 2", "SET b 9", "DEL a", "SET c 3"]
    a = KeyValueStateMachine()
    b = KeyValueStateMachine()
    for cmd in commands:
        a.apply(cmd)
    for cmd in commands:
        b.apply(cmd)
    assert a.snapshot() == b.snapshot()
