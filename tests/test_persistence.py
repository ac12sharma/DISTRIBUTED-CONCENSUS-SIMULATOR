"""Unit tests for durable storage of the Raft persistent state."""

from __future__ import annotations

from raft.persistence import PersistentState, Storage


def test_load_returns_fresh_state_when_no_file(tmp_path) -> None:
    storage = Storage(str(tmp_path / "node-0.state.json"))
    state = storage.load()
    assert state.current_term == 0
    assert state.voted_for is None
    assert len(state.log) == 0


def test_save_then_load_round_trip(tmp_path) -> None:
    path = str(tmp_path / "node-0.state.json")
    state = PersistentState(current_term=4, voted_for=2)
    state.log.append_command(term=3, command="SET a 1")
    state.log.append_command(term=4, command="DEL a")
    Storage(path).save(state)

    reloaded = Storage(path).load()
    assert reloaded.current_term == 4
    assert reloaded.voted_for == 2
    assert reloaded.log.to_list() == state.log.to_list()


def test_save_is_atomic_overwrite(tmp_path) -> None:
    path = str(tmp_path / "node-0.state.json")
    storage = Storage(path)
    storage.save(PersistentState(current_term=1, voted_for=None))
    storage.save(PersistentState(current_term=2, voted_for=1))
    reloaded = storage.load()
    assert reloaded.current_term == 2
    assert reloaded.voted_for == 1
