"""The Raft node: terms, roles, leader election and heartbeats.

This module implements the part of Raft that decides *who is in charge*.  Log
replication (the leader pushing client commands out to followers and committing
them) is layered on top in a later step; the follower-side plumbing it relies on
already lives here in :meth:`RaftNode.handle_append_entries`.

Concurrency model
-----------------
Each node runs a handful of threads:

* the :class:`~raft.rpc.RpcServer` accept loop plus one thread per inbound RPC,
* a single **ticker** thread that drives election timeouts and leader heartbeats.

All mutable Raft state is guarded by one re-entrant lock (``self._lock``).  The
golden rule, observed everywhere below, is: *hold the lock while reading or
mutating state, but never hold it while making a network call.*  Senders snapshot
what they need under the lock, release it, do the blocking RPC, then re-acquire
the lock to fold the reply back in.  This "big lock + snapshot" approach mirrors
the reference Raft implementations and keeps the reasoning about races simple.
"""

from __future__ import annotations

import argparse
import logging
import random
import signal
import threading
import time
from enum import Enum
from typing import Optional

from . import config
from .config import PeerInfo
from .logging_setup import configure_logging, get_logger, log_fields
from .persistence import PersistentState, Storage
from .rpc import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    ClientCommandRequest,
    ClientCommandResponse,
    Message,
    NetworkConfig,
    RequestVoteRequest,
    RequestVoteResponse,
    RpcServer,
    StatusRequest,
    StatusResponse,
    send_message,
)
from .state_machine import KeyValueStateMachine, StateMachineError

#: How often the ticker wakes up to check timers.  Small enough to be responsive,
#: large enough not to busy-spin.
_TICK_SECONDS = 0.01


class Role(str, Enum):
    """The three roles a Raft server can be in at any moment."""

    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


class RaftNode:
    """A single Raft server.

    The node owns its persistent state (term, vote, log), its volatile role and
    timers, an :class:`RpcServer` to receive RPCs, and a ticker thread to drive
    elections and heartbeats.
    """

    def __init__(
        self,
        node_id: int,
        peers: dict[int, PeerInfo],
        data_dir: str = "raft-data",
        network: Optional[NetworkConfig] = None,
        *,
        election_timeout_min_ms: int = config.ELECTION_TIMEOUT_MIN_MS,
        election_timeout_max_ms: int = config.ELECTION_TIMEOUT_MAX_MS,
        heartbeat_interval_ms: int = config.HEARTBEAT_INTERVAL_MS,
        rpc_timeout_ms: int = config.RPC_TIMEOUT_MS,
        client_timeout_ms: int = 2000,
        rng_seed: Optional[int] = None,
    ) -> None:
        """Create (but do not start) a node.

        Args:
            node_id: This node's id; must be a key in ``peers``.
            peers: Full cluster membership, including this node.
            data_dir: Directory for the node's persistent state file.
            network: Simulated network conditions applied to outbound RPCs.
            election_timeout_min_ms: Lower bound of the randomized election timeout.
            election_timeout_max_ms: Upper bound of the randomized election timeout.
            heartbeat_interval_ms: Interval at which a leader sends heartbeats.
            rpc_timeout_ms: Per-RPC reply timeout.
            client_timeout_ms: How long a client command blocks for commit.
            rng_seed: Optional seed for reproducible election-timeout jitter.
        """
        if node_id not in peers:
            raise ValueError(f"node_id {node_id} not present in peer map")
        self.id = node_id
        self.peers = peers
        self.network = network
        self._address = peers[node_id].address

        self._election_min = election_timeout_min_ms / 1000.0
        self._election_max = election_timeout_max_ms / 1000.0
        self._heartbeat_interval = heartbeat_interval_ms / 1000.0
        self._rpc_timeout = rpc_timeout_ms / 1000.0
        self._rng = random.Random(rng_seed)

        # --- persistent state (durable across restarts) -------------------
        self._storage = Storage(f"{data_dir}/node-{node_id}.state.json")
        persistent = self._storage.load()
        self.current_term: int = persistent.current_term
        self.voted_for: Optional[int] = persistent.voted_for
        self.log = persistent.log

        # --- volatile state ----------------------------------------------
        self.role: Role = Role.FOLLOWER
        self.leader_id: Optional[int] = None
        self.commit_index: int = 0
        self.last_applied: int = 0
        # Leader-only bookkeeping (populated on election win, used by replication).
        self.next_index: dict[int, int] = {}
        self.match_index: dict[int, int] = {}

        self.state_machine = KeyValueStateMachine()

        # --- concurrency primitives --------------------------------------
        self._lock = threading.RLock()
        # One condition variable, layered on the same lock, wakes both the
        # applier thread (when commit_index advances) and any client request
        # blocked waiting for its entry to commit.
        self._commit_cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._election_deadline = 0.0
        self._next_heartbeat = 0.0
        self._client_timeout = client_timeout_ms / 1000.0
        # Results of applied commands, keyed by log index, so a blocked client
        # request can return what its command actually produced.
        self._applied_results: dict[int, str] = {}
        self._ticker_thread: Optional[threading.Thread] = None
        self._applier_thread: Optional[threading.Thread] = None
        self._server = RpcServer(self._address, self._dispatch, name=f"node{node_id}")

        self._log = get_logger(f"raft.node.{node_id}")

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Start the RPC server and the ticker; the node is live afterwards."""
        with self._lock:
            self._reset_election_deadline()
        self._server.start()
        self._ticker_thread = threading.Thread(
            target=self._ticker_loop, name=f"node{self.id}-ticker", daemon=True
        )
        self._ticker_thread.start()
        self._applier_thread = threading.Thread(
            target=self._applier_loop, name=f"node{self.id}-applier", daemon=True
        )
        self._applier_thread.start()
        log_fields(
            self._log,
            logging.INFO,
            "node started",
            node=self.id,
            term=self.current_term,
            log_len=self.log.last_index,
        )

    def stop(self) -> None:
        """Stop the ticker, applier and RPC server (graceful shutdown)."""
        self._stop.set()
        with self._commit_cond:
            self._commit_cond.notify_all()  # wake the applier so it can exit
        self._server.stop()
        if self._ticker_thread is not None:
            self._ticker_thread.join(timeout=1.0)
        if self._applier_thread is not None:
            self._applier_thread.join(timeout=1.0)
        log_fields(self._log, logging.INFO, "node stopped", node=self.id)

    # ------------------------------------------------------------------ #
    # RPC dispatch
    # ------------------------------------------------------------------ #

    def _dispatch(self, message: Message) -> Message:
        """Route an inbound message to its handler and return the response."""
        if isinstance(message, RequestVoteRequest):
            return self.handle_request_vote(message)
        if isinstance(message, AppendEntriesRequest):
            return self.handle_append_entries(message)
        if isinstance(message, ClientCommandRequest):
            return self.handle_client_command(message)
        if isinstance(message, StatusRequest):
            return self.handle_status(message)
        raise ValueError(f"node {self.id} received unhandled message {type(message).__name__}")

    # ------------------------------------------------------------------ #
    # Helpers (must be called with self._lock held)
    # ------------------------------------------------------------------ #

    def _majority(self) -> int:
        """Number of votes/replicas needed to form a quorum."""
        return len(self.peers) // 2 + 1

    def _other_ids(self) -> list[int]:
        """Ids of every peer except this node."""
        return [pid for pid in self.peers if pid != self.id]

    def _persist(self) -> None:
        """Flush the durable subset of state to disk (term, vote, log)."""
        self._storage.save(
            PersistentState(
                current_term=self.current_term,
                voted_for=self.voted_for,
                log=self.log,
            )
        )

    def _reset_election_deadline(self) -> None:
        """Arm a fresh, randomized election timeout from *now*."""
        timeout = self._rng.uniform(self._election_min, self._election_max)
        self._election_deadline = time.monotonic() + timeout

    def _update_term(self, term: int) -> None:
        """Adopt a newer ``term`` seen on the wire and revert to follower.

        This is the single rule from the paper "if a server sees a term greater
        than its own, it updates its term and becomes a follower" -- applied
        uniformly to every RPC and every RPC reply.
        """
        if term > self.current_term:
            self.current_term = term
            self.voted_for = None
            self.role = Role.FOLLOWER
            self.leader_id = None
            self._persist()

    def _log_is_up_to_date(self, last_index: int, last_term: int) -> bool:
        """Whether a candidate's log is at least as up-to-date as ours.

        Raft's election restriction: a voter only grants its vote if the
        candidate's last log entry has a higher term, or the same term and an
        index that is at least as large.  This is what guarantees a new leader
        already holds every committed entry.
        """
        my_term = self.log.last_term
        my_index = self.log.last_index
        if last_term != my_term:
            return last_term > my_term
        return last_index >= my_index

    def _become_leader(self) -> None:
        """Transition to leader after winning an election (lock held)."""
        self.role = Role.LEADER
        self.leader_id = self.id
        next_idx = self.log.last_index + 1
        self.next_index = {pid: next_idx for pid in self._other_ids()}
        self.match_index = {pid: 0 for pid in self._other_ids()}
        self._next_heartbeat = time.monotonic()  # send the first heartbeat at once
        log_fields(
            self._log,
            logging.INFO,
            "became leader",
            node=self.id,
            term=self.current_term,
            last_log_index=self.log.last_index,
        )

    # ------------------------------------------------------------------ #
    # Election
    # ------------------------------------------------------------------ #

    def _ticker_loop(self) -> None:
        """Background loop driving election timeouts and leader heartbeats."""
        while not self._stop.is_set():
            time.sleep(_TICK_SECONDS)
            start_election = False
            send_heartbeat = False
            with self._lock:
                now = time.monotonic()
                if self.role == Role.LEADER:
                    if now >= self._next_heartbeat:
                        self._next_heartbeat = now + self._heartbeat_interval
                        send_heartbeat = True
                elif now >= self._election_deadline:
                    start_election = True
            if start_election:
                self._start_election()
            if send_heartbeat:
                self._broadcast_append_entries()

    def _applier_loop(self) -> None:
        """Apply committed-but-not-yet-applied entries to the state machine.

        Sleeps on the commit condition until ``commit_index`` outpaces
        ``last_applied``, then applies entries strictly in order.  Each result is
        cached by index so a blocked client request can retrieve exactly what its
        command produced, and waiters are woken once the batch is applied.
        """
        while not self._stop.is_set():
            with self._commit_cond:
                while not self._stop.is_set() and self.last_applied >= self.commit_index:
                    self._commit_cond.wait(timeout=0.2)
                if self._stop.is_set():
                    return
                while self.last_applied < self.commit_index:
                    self.last_applied += 1
                    entry = self.log.get(self.last_applied)
                    try:
                        result = self.state_machine.apply(entry.command)
                    except StateMachineError as exc:
                        result = f"ERROR: {exc}"
                    self._applied_results[entry.index] = result
                self._commit_cond.notify_all()

    def _start_election(self) -> None:
        """Begin a new election: bump the term, vote for self, solicit votes."""
        with self._lock:
            self.role = Role.CANDIDATE
            self.current_term += 1
            self.voted_for = self.id
            self.leader_id = None
            self._persist()
            self._reset_election_deadline()
            term = self.current_term
            args = RequestVoteRequest(
                term=term,
                candidate_id=self.id,
                last_log_index=self.log.last_index,
                last_log_term=self.log.last_term,
            )
        log_fields(self._log, logging.INFO, "starting election", node=self.id, term=term)

        granted: set[int] = {self.id}  # mutated only under self._lock
        for peer_id in self._other_ids():
            threading.Thread(
                target=self._solicit_vote,
                args=(peer_id, args, term, granted),
                name=f"node{self.id}-vote-{peer_id}",
                daemon=True,
            ).start()

    def _solicit_vote(
        self,
        peer_id: int,
        args: RequestVoteRequest,
        term: int,
        granted: set[int],
    ) -> None:
        """Request one peer's vote and, if quorum is reached, become leader."""
        reply = send_message(self.peers[peer_id].address, args, self._rpc_timeout, self.network)
        if reply is None or not isinstance(reply, RequestVoteResponse):
            return
        with self._lock:
            # Ignore stale replies if we already moved on (new term / role).
            if self.role != Role.CANDIDATE or self.current_term != term:
                return
            if reply.term > self.current_term:
                self._update_term(reply.term)
                return
            if reply.vote_granted:
                granted.add(peer_id)
                if len(granted) >= self._majority() and self.role == Role.CANDIDATE:
                    self._become_leader()

    def _broadcast_append_entries(self) -> None:
        """Fan out an AppendEntries round to every peer in parallel.

        Each peer is sent whatever entries it is missing (starting at its
        ``next_index``); a fully caught-up peer simply receives an empty
        heartbeat.  The same fan-out drives both periodic heartbeats and the
        immediate replication kicked off by a new client command.
        """
        with self._lock:
            if self.role != Role.LEADER:
                return
            term = self.current_term
        for peer_id in self._other_ids():
            threading.Thread(
                target=self._replicate_to,
                args=(peer_id, term),
                name=f"node{self.id}-rep-{peer_id}",
                daemon=True,
            ).start()

    def _replicate_to(self, peer_id: int, term: int) -> None:
        """Run one AppendEntries round against a single follower.

        On success the leader advances that follower's ``match_index`` and
        re-checks whether a new commit point is reachable.  On a consistency
        failure it rewinds ``next_index`` using the follower's conflict hint so
        the next round resends the right slice of the log.
        """
        with self._lock:
            if self.role != Role.LEADER or self.current_term != term:
                return
            next_index = self.next_index.get(peer_id, self.log.last_index + 1)
            prev_index = next_index - 1
            args = AppendEntriesRequest(
                term=term,
                leader_id=self.id,
                prev_log_index=prev_index,
                prev_log_term=self.log.term_at(prev_index),
                entries=self.log.entries_from(next_index),
                leader_commit=self.commit_index,
            )
        reply = send_message(self.peers[peer_id].address, args, self._rpc_timeout, self.network)
        if reply is None or not isinstance(reply, AppendEntriesResponse):
            return
        with self._lock:
            if reply.term > self.current_term:
                self._update_term(reply.term)
                return
            if self.role != Role.LEADER or self.current_term != term:
                return  # stale reply; we are no longer the leader of this term
            if reply.success:
                self.match_index[peer_id] = max(self.match_index.get(peer_id, 0), reply.match_index)
                self.next_index[peer_id] = self.match_index[peer_id] + 1
                self._advance_commit_index()
            else:
                # Consistency check failed: back off and retry on the next round.
                if reply.conflict_index > 0:
                    self.next_index[peer_id] = max(1, reply.conflict_index)
                else:
                    self.next_index[peer_id] = max(1, next_index - 1)

    def _advance_commit_index(self) -> None:
        """Advance ``commit_index`` to the highest index a quorum has stored.

        Implements the leader commit rule from §5.3/§5.4.2: find the largest
        ``N > commit_index`` such that a majority of ``match_index`` values reach
        ``N`` **and** ``log[N].term == current_term``.  The term restriction is
        the subtle safety rule -- a leader may only *directly* commit entries
        from its own term; earlier-term entries get committed transitively once a
        current-term entry on top of them is committed.
        """
        for index in range(self.log.last_index, self.commit_index, -1):
            if self.log.term_at(index) != self.current_term:
                continue
            replicas = 1 + sum(
                1 for pid in self._other_ids() if self.match_index.get(pid, 0) >= index
            )
            if replicas >= self._majority():
                self.commit_index = index
                self._commit_cond.notify_all()
                log_fields(
                    self._log,
                    logging.DEBUG,
                    "advanced commit index",
                    node=self.id,
                    term=self.current_term,
                    commit_index=index,
                )
                break

    # ------------------------------------------------------------------ #
    # RPC handlers
    # ------------------------------------------------------------------ #

    def handle_request_vote(self, req: RequestVoteRequest) -> RequestVoteResponse:
        """Decide whether to grant a candidate our vote (RequestVote RPC)."""
        with self._lock:
            if req.term > self.current_term:
                self._update_term(req.term)

            grant = False
            if req.term == self.current_term and (
                self.voted_for is None or self.voted_for == req.candidate_id
            ):
                if self._log_is_up_to_date(req.last_log_index, req.last_log_term):
                    grant = True
                    self.voted_for = req.candidate_id
                    self._persist()
                    self._reset_election_deadline()  # don't time out a node we just backed

            log_fields(
                self._log,
                logging.DEBUG,
                "handled RequestVote",
                node=self.id,
                term=self.current_term,
                candidate=req.candidate_id,
                granted=grant,
            )
            return RequestVoteResponse(term=self.current_term, vote_granted=grant)

    def handle_append_entries(self, req: AppendEntriesRequest) -> AppendEntriesResponse:
        """Handle replication/heartbeat from a leader (AppendEntries RPC).

        Performs term validation, recognizes the leader for the current term,
        runs the log-consistency check on ``prev_log_index``/``prev_log_term``
        and (on success) splices the leader's entries into the local log.
        Commit advancement and applying entries to the state machine are added
        with the replication step.
        """
        with self._lock:
            # 1. Reject leaders from an older term.
            if req.term < self.current_term:
                return AppendEntriesResponse(
                    term=self.current_term, success=False, match_index=0, conflict_index=0
                )

            # 2. A valid leader exists for >= our term: adopt it and stand down.
            if req.term > self.current_term:
                self._update_term(req.term)
            self.role = Role.FOLLOWER
            self.leader_id = req.leader_id
            self._reset_election_deadline()

            # 3. Log-consistency check: do we have prev_log_index @ prev_log_term?
            if not self.log.has_entry(req.prev_log_index, req.prev_log_term):
                conflict_index = self._conflict_hint(req.prev_log_index)
                return AppendEntriesResponse(
                    term=self.current_term,
                    success=False,
                    match_index=0,
                    conflict_index=conflict_index,
                )

            # 4. Merge the entries in (idempotent; truncates only on conflict).
            if req.entries:
                self.log.append_entries(req.prev_log_index, req.entries)
                self._persist()

            match_index = req.prev_log_index + len(req.entries)

            # 5. Adopt the leader's commit point and wake the applier.
            if req.leader_commit > self.commit_index:
                self.commit_index = min(req.leader_commit, self.log.last_index)
                self._commit_cond.notify_all()

            return AppendEntriesResponse(
                term=self.current_term, success=True, match_index=match_index, conflict_index=0
            )

    def _conflict_hint(self, prev_log_index: int) -> int:
        """Compute a back-up index so the leader can retry efficiently.

        If our log is simply too short, point the leader at our end.  Otherwise
        the term at ``prev_log_index`` disagrees, so rewind to the first index of
        that conflicting term -- the leader will overwrite the whole run at once
        instead of probing back one entry per round-trip.
        """
        if prev_log_index > self.log.last_index:
            return self.log.last_index + 1
        conflict_term = self.log.term_at(prev_log_index)
        index = prev_log_index
        while index > 1 and self.log.term_at(index - 1) == conflict_term:
            index -= 1
        return index

    def handle_client_command(self, req: ClientCommandRequest) -> ClientCommandResponse:
        """Append a client command, replicate it and block until it commits.

        Only a leader can serve this.  The command is appended locally, an
        immediate replication round is kicked off, and the call then waits on the
        commit condition until either the entry is applied (returning its result)
        or leadership/term changes or the timeout elapses.  A non-leader replies
        with a ``leader_hint`` so the client retries against the right node.
        """
        with self._lock:
            if self.role != Role.LEADER:
                return ClientCommandResponse(
                    ok=False, leader_hint=self.leader_id, error="not leader"
                )
            entry = self.log.append_command(self.current_term, req.command)
            self._persist()
            index = entry.index
            term = self.current_term
            log_fields(
                self._log,
                logging.INFO,
                "accepted client command",
                node=self.id,
                term=term,
                index=index,
                command=req.command,
            )

        # Push the new entry out immediately rather than waiting for the next tick.
        self._broadcast_append_entries()

        with self._commit_cond:
            deadline = time.monotonic() + self._client_timeout
            while True:
                if self.role != Role.LEADER or self.current_term != term:
                    return ClientCommandResponse(
                        ok=False, leader_hint=self.leader_id, error="lost leadership"
                    )
                if self.last_applied >= index:
                    return ClientCommandResponse(
                        ok=True, result=self._applied_results.get(index), index=index
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return ClientCommandResponse(
                        ok=False, leader_hint=self.id, error="commit timeout"
                    )
                self._commit_cond.wait(remaining)

    def handle_status(self, _req: StatusRequest) -> StatusResponse:
        """Return a read-only snapshot of this node (used by the harness)."""
        with self._lock:
            return StatusResponse(
                node_id=self.id,
                role=self.role.value,
                term=self.current_term,
                leader_id=self.leader_id,
                commit_index=self.commit_index,
                last_applied=self.last_applied,
                log=self.log.entries_from(1),
                kv=self.state_machine.snapshot(),
            )


# ---------------------------------------------------------------------------
# Runnable entry point: ``python -m raft.node ...``
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for launching a single node as a process."""
    parser = argparse.ArgumentParser(description="Run a single Raft node.")
    parser.add_argument("--id", type=int, required=True, help="this node's id")
    parser.add_argument(
        "--peers",
        required=True,
        help="cluster spec 'id:host:port,...' including this node",
    )
    parser.add_argument("--data-dir", default="raft-data", help="persistent state directory")
    parser.add_argument("--loss", type=float, default=0.0, help="message loss probability [0,1]")
    parser.add_argument("--latency-min-ms", type=float, default=0.0, help="min one-way latency")
    parser.add_argument("--latency-max-ms", type=float, default=0.0, help="max one-way latency")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed (network + timeouts)")
    parser.add_argument("--log-level", default="INFO", help="logging level")
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    """Entry point: parse args, build and run a node until terminated."""
    args = _build_arg_parser().parse_args(argv)
    configure_logging(level=args.log_level)
    peers = config.parse_peers(args.peers)

    network = None
    if args.loss > 0.0 or args.latency_max_ms > 0.0:
        network = NetworkConfig(
            loss=args.loss,
            latency_min_ms=args.latency_min_ms,
            latency_max_ms=args.latency_max_ms,
            seed=args.seed,
        )

    node = RaftNode(
        node_id=args.id,
        peers=peers,
        data_dir=args.data_dir,
        network=network,
        rng_seed=args.seed,
    )

    stopping = threading.Event()

    def _handle_signal(_signum: int, _frame: object) -> None:
        stopping.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    node.start()
    try:
        while not stopping.is_set():
            time.sleep(0.1)
    finally:
        node.stop()


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()
