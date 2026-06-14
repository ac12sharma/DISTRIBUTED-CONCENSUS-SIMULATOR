"""Cluster orchestration and the test harness.

The :class:`Cluster` launches each Raft node as its *own OS process* (so a
"crash" is a real ``kill`` and a "restart" is a real relaunch that reloads state
from disk) and offers convenience methods the harness and tests build on:
starting/stopping nodes, querying their status, and waiting for a stable leader.

Failure injection (killing/restarting nodes) and the end-to-end scenario are
layered on in later steps.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from typing import Optional

from .client import RaftClient
from .config import PeerInfo, format_peers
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

    def _majority(self) -> int:
        """Quorum size for this cluster."""
        return len(self.peers) // 2 + 1
