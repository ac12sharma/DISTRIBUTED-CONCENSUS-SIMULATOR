"""Cluster orchestration and the test harness.

The :class:`Cluster` launches each Raft node as its *own OS process* (so a
"crash" is a real ``kill`` and a "restart" is a real relaunch that reloads state
from disk) and offers convenience methods the harness and tests build on:
starting/stopping nodes, querying their status, waiting for a stable leader,
injecting crashes/restarts, and checking for log convergence.

The module also contains :func:`run_kill_leader_scenario` -- the end-to-end
"kill the current leader mid-run and prove the cluster recovers" experiment --
and a CLI (``python -m raft.simulator``) that runs it and prints a report.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Optional

from .client import RaftClient
from .config import PeerInfo, format_peers
from .logging_setup import configure_logging
from .rpc import StatusRequest, StatusResponse, send_message


class Cluster:
    """A locally-launched cluster of Raft node subprocesses."""

    def __init__(
        self,
        num_nodes: int = 5,
        *,
        base_port: int = 6000,
        host: str = "127.0.0.1",
        data_dir: Optional[str] = None,
        loss: float = 0.0,
        latency_min_ms: float = 0.0,
        latency_max_ms: float = 0.0,
        seed: Optional[int] = None,
        log_level: str = "WARNING",
    ) -> None:
        """Configure (but do not start) a cluster.

        Args:
            num_nodes: Number of nodes in the cluster.
            base_port: TCP port of node 0; node ``i`` listens on ``base_port+i``.
            host: Interface every node binds to.
            data_dir: Directory for per-node persistent state.  A throwaway temp
                directory is created when omitted.
            loss: Simulated per-RPC message-loss probability for every node.
            latency_min_ms: Simulated minimum one-way latency.
            latency_max_ms: Simulated maximum one-way latency.
            seed: Optional base RNG seed (node ``i`` uses ``seed+i``).
            log_level: Log level passed to each node process.
        """
        self.host = host
        self.peers: dict[int, PeerInfo] = {
            i: PeerInfo(node_id=i, host=host, port=base_port + i) for i in range(num_nodes)
        }
        self._peer_spec = format_peers(self.peers)
        self._owns_data_dir = data_dir is None
        self.data_dir = data_dir or tempfile.mkdtemp(prefix="raft-sim-")
        self.loss = loss
        self.latency_min_ms = latency_min_ms
        self.latency_max_ms = latency_max_ms
        self.seed = seed
        self.log_level = log_level
        self._procs: dict[int, subprocess.Popen] = {}

    # ------------------------------------------------------------------ #
    # Process lifecycle
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Start every node in the cluster."""
        for node_id in self.peers:
            self.start_node(node_id)

    def start_node(self, node_id: int) -> None:
        """Start (or restart) a single node as a subprocess."""
        if node_id in self._procs and self._procs[node_id].poll() is None:
            return  # already running
        cmd = [
            sys.executable,
            "-m",
            "raft.node",
            "--id",
            str(node_id),
            "--peers",
            self._peer_spec,
            "--data-dir",
            self.data_dir,
            "--log-level",
            self.log_level,
        ]
        if self.loss > 0.0:
            cmd += ["--loss", str(self.loss)]
        if self.latency_max_ms > 0.0:
            cmd += ["--latency-min-ms", str(self.latency_min_ms)]
            cmd += ["--latency-max-ms", str(self.latency_max_ms)]
        if self.seed is not None:
            cmd += ["--seed", str(self.seed + node_id)]
        # Run from the repository root so ``-m raft.node`` resolves the package.
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self._procs[node_id] = subprocess.Popen(cmd, cwd=repo_root)

    def stop(self) -> None:
        """Stop all nodes and clean up any temp data directory we created."""
        for node_id in list(self._procs):
            self.stop_node(node_id)
        if self._owns_data_dir:
            import shutil

            shutil.rmtree(self.data_dir, ignore_errors=True)

    def stop_node(self, node_id: int, *, timeout: float = 3.0) -> None:
        """Gracefully stop a node (SIGTERM, then SIGKILL if it lingers)."""
        proc = self._procs.get(node_id)
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=timeout)

    # ------------------------------------------------------------------ #
    # Failure injection
    # ------------------------------------------------------------------ #

    def crash_node(self, node_id: int, *, timeout: float = 3.0) -> None:
        """Hard-kill a node (SIGKILL) to simulate a sudden crash.

        Unlike :meth:`stop_node` this gives the process no chance to shut down
        cleanly, exactly like pulling the power.  Because Raft persists its
        durable state on every change, the node can still be brought back with
        :meth:`restart_node` and will recover its term, vote and log from disk.
        """
        proc = self._procs.get(node_id)
        if proc is None or proc.poll() is not None:
            return
        proc.kill()
        proc.wait(timeout=timeout)

    def restart_node(self, node_id: int) -> None:
        """Bring a previously crashed/stopped node back up.

        The node re-reads its persisted state from ``data_dir`` and rejoins the
        cluster, catching up its log from the current leader.
        """
        self.start_node(node_id)

    def is_running(self, node_id: int) -> bool:
        """Whether the given node's process is currently alive."""
        proc = self._procs.get(node_id)
        return proc is not None and proc.poll() is None

    def client(self, *, rpc_timeout_ms: int = 1000) -> RaftClient:
        """Return a :class:`RaftClient` wired to this cluster's membership."""
        return RaftClient(self.peers, rpc_timeout_ms=rpc_timeout_ms)

    # ------------------------------------------------------------------ #
    # Observation
    # ------------------------------------------------------------------ #

    def status(self, node_id: int, *, timeout: float = 0.5) -> Optional[StatusResponse]:
        """Query one node for its status snapshot, or ``None`` if unreachable."""
        reply = send_message(self.peers[node_id].address, StatusRequest(), timeout)
        if isinstance(reply, StatusResponse):
            return reply
        return None

    def statuses(self, *, timeout: float = 0.5) -> dict[int, Optional[StatusResponse]]:
        """Query every node for its status (``None`` for unreachable nodes)."""
        return {node_id: self.status(node_id, timeout=timeout) for node_id in self.peers}

    def wait_for_leader(self, *, timeout: float = 5.0, poll: float = 0.05) -> Optional[int]:
        """Block until a single, quorum-agreed leader emerges.

        A leader is considered "stable" when some node reports ``role==leader``
        and a majority of reachable nodes agree on that same ``leader_id`` for
        the same term.  This avoids latching onto a transient candidate.

        Args:
            timeout: Maximum time to wait, in seconds.
            poll: Delay between polling rounds, in seconds.

        Returns:
            The elected leader's id, or ``None`` if the timeout elapsed.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            leader = self._current_stable_leader()
            if leader is not None:
                return leader
            time.sleep(poll)
        return None

    def _current_stable_leader(self) -> Optional[int]:
        """Return a quorum-agreed leader id from a single status sweep, if any."""
        snapshot = self.statuses()
        for node_id, status in snapshot.items():
            if status is None or status.role != "leader":
                continue
            agree = sum(
                1
                for other in snapshot.values()
                if other is not None
                and other.term == status.term
                and other.leader_id == node_id
            )
            if agree >= self._majority():
                return node_id
        return None

    def wait_for_convergence(
        self, *, timeout: float = 10.0, poll: float = 0.1
    ) -> bool:
        """Block until every running node agrees on the same committed log.

        Convergence here means all *reachable* nodes report the same
        ``commit_index`` and an identical sequence of committed entries.  This is
        the observable form of Raft's Log Matching + State Machine Safety
        properties.

        Args:
            timeout: Maximum time to wait, in seconds.
            poll: Delay between checks, in seconds.

        Returns:
            ``True`` once all reachable nodes converge, ``False`` on timeout.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            committed = [
                committed_log(status)
                for status in self.statuses().values()
                if status is not None
            ]
            if committed and all(c == committed[0] for c in committed):
                return True
            time.sleep(poll)
        return False

    def _majority(self) -> int:
        """Quorum size for this cluster."""
        return len(self.peers) // 2 + 1


def committed_log(status: StatusResponse) -> list[tuple[int, int, str]]:
    """Return a node's committed entries as ``(index, term, command)`` tuples."""
    return [
        (e.index, e.term, e.command) for e in status.log if e.index <= status.commit_index
    ]


# ---------------------------------------------------------------------------
# The kill-the-leader scenario
# ---------------------------------------------------------------------------


@dataclass
class ScenarioResult:
    """Outcome and measurements of :func:`run_kill_leader_scenario`."""

    initial_leader: int
    new_leader: int
    reelection_seconds: float
    committed_before_kill: list[str]
    committed_final: list[str]
    no_committed_entries_lost: bool
    converged: bool
    nodes_converged: int
    final_kv: dict[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """Whether every safety/liveness property the scenario checks held."""
        return (
            self.new_leader != self.initial_leader
            and self.no_committed_entries_lost
            and self.converged
        )


def _is_prefix(prefix: list[str], whole: list[str]) -> bool:
    """Whether ``prefix`` is a leading sublist of ``whole``."""
    return whole[: len(prefix)] == prefix


def run_kill_leader_scenario(
    num_nodes: int = 5,
    *,
    commands_before: int = 5,
    commands_after: int = 5,
    loss: float = 0.0,
    latency_min_ms: float = 0.0,
    latency_max_ms: float = 0.0,
    seed: Optional[int] = None,
    base_port: int = 7000,
    log_level: str = "WARNING",
    leader_timeout: float = 12.0,
    converge_timeout: float = 12.0,
) -> ScenarioResult:
    """Run the headline experiment and verify Raft's guarantees.

    Steps:

    1. Start an ``num_nodes``-node cluster and wait for a leader.
    2. Submit ``commands_before`` commands and record the committed log.
    3. **Crash the current leader** and time how long re-election takes.
    4. Submit ``commands_after`` more commands to the new leader.
    5. Restart the crashed node and wait for the whole cluster to converge.
    6. Verify (a) a new, different leader was elected, (b) every entry committed
       before the crash is still present (and in order) afterwards, and (c) all
       logs converged.

    Returns:
        A :class:`ScenarioResult` with measurements and pass/fail flags.
    """
    cluster = Cluster(
        num_nodes=num_nodes,
        base_port=base_port,
        loss=loss,
        latency_min_ms=latency_min_ms,
        latency_max_ms=latency_max_ms,
        seed=seed,
        log_level=log_level,
    )
    cluster.start()
    try:
        initial_leader = cluster.wait_for_leader(timeout=leader_timeout)
        if initial_leader is None:
            raise RuntimeError("no initial leader was elected")

        client = cluster.client()
        for i in range(commands_before):
            client.submit(f"SET pre{i} {i}")

        before_status = cluster.status(initial_leader)
        assert before_status is not None
        committed_before = [cmd for _, _, cmd in committed_log(before_status)]

        # --- crash the leader and time the recovery ----------------------
        start = time.monotonic()
        cluster.crash_node(initial_leader)
        new_leader = cluster.wait_for_leader(timeout=leader_timeout)
        reelection_seconds = time.monotonic() - start
        if new_leader is None:
            raise RuntimeError("no leader was re-elected after the crash")

        for i in range(commands_after):
            client.submit(f"SET post{i} {i}")

        # --- bring the old leader back and let everyone converge ---------
        cluster.restart_node(initial_leader)
        converged = cluster.wait_for_convergence(timeout=converge_timeout)

        statuses = cluster.statuses()
        final_status = statuses.get(new_leader) or cluster.status(new_leader)
        assert final_status is not None
        committed_final = [cmd for _, _, cmd in committed_log(final_status)]

        committed_sets = {
            tuple(committed_log(s)) for s in statuses.values() if s is not None
        }
        nodes_converged = sum(
            1
            for s in statuses.values()
            if s is not None and committed_log(s) == committed_log(final_status)
        )

        return ScenarioResult(
            initial_leader=initial_leader,
            new_leader=new_leader,
            reelection_seconds=reelection_seconds,
            committed_before_kill=committed_before,
            committed_final=committed_final,
            no_committed_entries_lost=_is_prefix(committed_before, committed_final),
            converged=converged and len(committed_sets) == 1,
            nodes_converged=nodes_converged,
            final_kv=final_status.kv,
        )
    finally:
        cluster.stop()


def _print_report(result: ScenarioResult) -> None:
    """Pretty-print a :class:`ScenarioResult` to stdout."""
    line = "=" * 64
    print(line)
    print("  KILL-THE-LEADER SCENARIO REPORT")
    print(line)
    print(f"  Initial leader        : node {result.initial_leader}")
    print(f"  New leader            : node {result.new_leader}")
    print(f"  Re-election / recovery: {result.reelection_seconds * 1000:.0f} ms")
    print(f"  Committed before crash: {len(result.committed_before_kill)} entries")
    print(f"  Committed at the end  : {len(result.committed_final)} entries")
    print(f"  Nodes converged       : {result.nodes_converged}")
    print(line)
    check = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731 - tiny local helper
    print(f"  (a) new leader elected      : {check(result.new_leader != result.initial_leader)}")
    print(f"  (b) no committed entry lost : {check(result.no_committed_entries_lost)}")
    print(f"  (c) all logs converged      : {check(result.converged)}")
    print(line)
    print(f"  RESULT: {check(result.passed)}")
    print(line)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point: run the kill-the-leader scenario and print a report."""
    parser = argparse.ArgumentParser(
        description="Run the kill-the-leader Raft recovery scenario."
    )
    parser.add_argument("--nodes", type=int, default=5, help="cluster size")
    parser.add_argument("--commands-before", type=int, default=5)
    parser.add_argument("--commands-after", type=int, default=5)
    parser.add_argument("--loss", type=float, default=0.0, help="message loss probability")
    parser.add_argument("--latency-min-ms", type=float, default=0.0)
    parser.add_argument("--latency-max-ms", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--base-port", type=int, default=7000)
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)

    configure_logging(level="WARNING")
    result = run_kill_leader_scenario(
        num_nodes=args.nodes,
        commands_before=args.commands_before,
        commands_after=args.commands_after,
        loss=args.loss,
        latency_min_ms=args.latency_min_ms,
        latency_max_ms=args.latency_max_ms,
        seed=args.seed,
        base_port=args.base_port,
        log_level=args.log_level,
    )
    _print_report(result)
    return 0 if result.passed else 1


if __name__ == "__main__":  # pragma: no cover - process entry point
    raise SystemExit(main())
