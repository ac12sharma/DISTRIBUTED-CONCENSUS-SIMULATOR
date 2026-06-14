"""End-to-end integration test: kill the leader of a live 5-node cluster.

This boots five real node *processes* over TCP, drives them with a client, and
asserts Raft's headline guarantees survive a leader crash mid-run.  It is marked
``integration`` so it can be skipped during fast unit runs with
``pytest -m "not integration"``.
"""

from __future__ import annotations

import pytest

from raft.simulator import run_kill_leader_scenario

pytestmark = pytest.mark.integration


def test_kill_the_leader_recovers_cleanly() -> None:
    """A 5-node cluster re-elects, loses nothing committed, and converges."""
    result = run_kill_leader_scenario(
        num_nodes=5,
        commands_before=5,
        commands_after=5,
        base_port=7400,
        seed=42,
    )

    # (a) a new, different leader is elected after the crash
    assert result.new_leader != result.initial_leader

    # (b) every entry committed before the crash is still present, in order
    assert result.no_committed_entries_lost
    assert result.committed_final[: len(result.committed_before_kill)] == result.committed_before_kill

    # (c) all logs converge to a single committed history
    assert result.converged
    assert result.nodes_converged == 5

    # the new history strictly extends the old one with the post-crash commands
    assert len(result.committed_final) >= len(result.committed_before_kill) + 5

    # recovery is bounded by a few election timeouts, not unbounded
    assert result.reelection_seconds < 5.0


def test_kill_the_leader_under_packet_loss() -> None:
    """Same guarantees hold on a lossy, high-latency link (recovery is slower)."""
    result = run_kill_leader_scenario(
        num_nodes=5,
        commands_before=5,
        commands_after=5,
        loss=0.10,
        latency_min_ms=5,
        latency_max_ms=25,
        base_port=7500,
        seed=7,
        leader_timeout=20.0,
        converge_timeout=20.0,
    )
    assert result.new_leader != result.initial_leader
    assert result.no_committed_entries_lost
    assert result.converged
