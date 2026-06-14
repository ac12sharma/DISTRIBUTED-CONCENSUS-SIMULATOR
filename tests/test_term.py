"""Unit tests for term handling, the RequestVote/AppendEntries handlers and the
leader commit rule.

These tests exercise :class:`raft.node.RaftNode` *without* starting its threads
or sockets: the RPC handlers are pure state transitions over the node's
in-memory state guarded by its lock, so we can call them directly and assert on
the resulting term/vote/log/commit state.
"""

from __future__ import annotations

import pytest

from raft.config import PeerInfo
from raft.node import RaftNode, Role
from raft.rpc import AppendEntriesRequest, RequestVoteRequest


def make_node(tmp_path, node_id: int = 0, num_peers: int = 5) -> RaftNode:
    """Build an unstarted node with ``num_peers`` members for handler testing."""
    peers = {
        i: PeerInfo(node_id=i, host="127.0.0.1", port=9000 + i) for i in range(num_peers)
    }
    return RaftNode(node_id=node_id, peers=peers, data_dir=str(tmp_path))


# --- RequestVote -----------------------------------------------------------


def test_grants_vote_to_qualified_candidate(tmp_path) -> None:
    node = make_node(tmp_path)
    reply = node.handle_request_vote(
        RequestVoteRequest(term=1, candidate_id=2, last_log_index=0, last_log_term=0)
    )
    assert reply.vote_granted is True
    assert reply.term == 1
    assert node.voted_for == 2
    assert node.current_term == 1


def test_denies_second_vote_in_same_term(tmp_path) -> None:
    node = make_node(tmp_path)
    node.handle_request_vote(RequestVoteRequest(1, 2, 0, 0))  # vote for 2
    reply = node.handle_request_vote(RequestVoteRequest(1, 3, 0, 0))  # 3 asks too
    assert reply.vote_granted is False
    assert node.voted_for == 2  # unchanged


def test_idempotent_vote_for_same_candidate(tmp_path) -> None:
    node = make_node(tmp_path)
    node.handle_request_vote(RequestVoteRequest(1, 2, 0, 0))
    reply = node.handle_request_vote(RequestVoteRequest(1, 2, 0, 0))  # retry from 2
    assert reply.vote_granted is True


def test_denies_vote_for_stale_term(tmp_path) -> None:
    node = make_node(tmp_path)
    node.current_term = 5
    reply = node.handle_request_vote(RequestVoteRequest(3, 2, 0, 0))
    assert reply.vote_granted is False
    assert reply.term == 5


def test_denies_vote_when_candidate_log_is_behind(tmp_path) -> None:
    node = make_node(tmp_path)
    # Give the voter a longer log at term 2.
    node.current_term = 2
    node.log.append_command(term=2, command="a")
    node.log.append_command(term=2, command="b")
    # Candidate's last log term (1) is older -> not up to date.
    reply = node.handle_request_vote(
        RequestVoteRequest(term=3, candidate_id=1, last_log_index=5, last_log_term=1)
    )
    assert reply.vote_granted is False


def test_higher_term_in_request_vote_steps_node_down(tmp_path) -> None:
    node = make_node(tmp_path)
    node.role = Role.LEADER
    node.current_term = 1
    node.handle_request_vote(RequestVoteRequest(term=4, candidate_id=2, last_log_index=0, last_log_term=0))
    assert node.current_term == 4
    assert node.role == Role.FOLLOWER


# --- AppendEntries ---------------------------------------------------------


def test_append_entries_rejected_for_stale_term(tmp_path) -> None:
    node = make_node(tmp_path)
    node.current_term = 5
    reply = node.handle_append_entries(
        AppendEntriesRequest(term=3, leader_id=1, prev_log_index=0, prev_log_term=0, entries=[], leader_commit=0)
    )
    assert reply.success is False
    assert reply.term == 5


def test_append_entries_recognizes_leader_and_resets_role(tmp_path) -> None:
    node = make_node(tmp_path)
    node.role = Role.CANDIDATE
    node.current_term = 2
    reply = node.handle_append_entries(
        AppendEntriesRequest(term=2, leader_id=3, prev_log_index=0, prev_log_term=0, entries=[], leader_commit=0)
    )
    assert reply.success is True
    assert node.role == Role.FOLLOWER
    assert node.leader_id == 3


def test_append_entries_consistency_check_fails_with_conflict_hint(tmp_path) -> None:
    node = make_node(tmp_path)
    node.current_term = 1
    # Follower log has one entry at index 1, term 1.
    node.log.append_command(term=1, command="a")
    # Leader claims prev_log_index=3 which the follower does not have.
    reply = node.handle_append_entries(
        AppendEntriesRequest(term=2, leader_id=1, prev_log_index=3, prev_log_term=1, entries=[], leader_commit=0)
    )
    assert reply.success is False
    # Log is too short -> hint points just past the end of the follower's log.
    assert reply.conflict_index == node.log.last_index + 1


def test_append_entries_appends_and_advances_commit(tmp_path) -> None:
    from raft.log import LogEntry

    node = make_node(tmp_path)
    node.current_term = 1
    entries = [LogEntry(1, 1, "SET x 1"), LogEntry(1, 2, "SET y 2")]
    reply = node.handle_append_entries(
        AppendEntriesRequest(
            term=1, leader_id=1, prev_log_index=0, prev_log_term=0, entries=entries, leader_commit=2
        )
    )
    assert reply.success is True
    assert reply.match_index == 2
    assert node.log.last_index == 2
    assert node.commit_index == 2


# --- leader commit rule ----------------------------------------------------


def test_leader_only_commits_current_term_entries(tmp_path) -> None:
    """A leader must not commit an older-term entry on majority match alone."""
    node = make_node(tmp_path, num_peers=5)
    node.role = Role.LEADER
    node.current_term = 2
    # Index 1 is from an older term (1); index 2 is from the current term (2).
    node.log.append_command(term=1, command="old")
    node.log.append_command(term=2, command="new")
    # A quorum (this node + 2 peers) has replicated only up to index 1.
    node.match_index = {1: 1, 2: 1, 3: 0, 4: 0}
    with node._lock:
        node._advance_commit_index()
    # Index 1 is from a previous term, so it must NOT be committed directly.
    assert node.commit_index == 0

    # Once a quorum also has the current-term entry at index 2, both commit.
    node.match_index = {1: 2, 2: 2, 3: 0, 4: 0}
    with node._lock:
        node._advance_commit_index()
    assert node.commit_index == 2


def test_update_term_clears_vote_and_demotes(tmp_path) -> None:
    node = make_node(tmp_path)
    node.role = Role.LEADER
    node.current_term = 3
    node.voted_for = 0
    with node._lock:
        node._update_term(7)
    assert node.current_term == 7
    assert node.voted_for is None
    assert node.role == Role.FOLLOWER


@pytest.mark.parametrize(
    "cand_term, cand_index, expected",
    [
        (2, 0, True),  # higher last-log term always wins
        (1, 5, True),  # same term, longer/equal index
        (1, 3, True),  # same term, equal index
        (1, 2, False),  # same term, shorter index
        (0, 9, False),  # lower term loses regardless of index
    ],
)
def test_log_up_to_date_rule(tmp_path, cand_term, cand_index, expected) -> None:
    node = make_node(tmp_path)
    # Voter's own log: last index 3, last term 1.
    node.log.append_command(term=1, command="a")
    node.log.append_command(term=1, command="b")
    node.log.append_command(term=1, command="c")
    with node._lock:
        assert node._log_is_up_to_date(cand_index, cand_term) is expected
