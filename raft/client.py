"""A thin client for submitting commands and reading the replicated log.

The client knows nothing about Raft internals.  It just needs to find the
leader: it remembers its best guess, tries that node first, and follows the
``leader_hint`` a non-leader returns.  Unreachable nodes (a crashed or
partitioned leader) are skipped and the client retries until the cluster has a
new leader or its retry budget runs out -- which is exactly the resilience a real
client of a consensus system needs.
"""

from __future__ import annotations

import argparse
import time
from typing import Optional

from . import config
from .config import PeerInfo
from .log import LogEntry
from .rpc import (
    ClientCommandRequest,
    ClientCommandResponse,
    StatusRequest,
    StatusResponse,
    send_message,
)


class RaftClientError(RuntimeError):
    """Raised when a command cannot be committed within the retry budget."""


class RaftClient:
    """A leader-following client for a Raft cluster."""

    def __init__(
        self,
        peers: dict[int, PeerInfo],
        *,
        rpc_timeout_ms: int = 1000,
    ) -> None:
        """Create a client.

        Args:
            peers: Cluster membership (``node_id -> PeerInfo``).
            rpc_timeout_ms: Per-attempt socket timeout.
        """
        self._peers = peers
        self._rpc_timeout = rpc_timeout_ms / 1000.0
        self._leader_guess: Optional[int] = None

    def _candidate_order(self) -> list[int]:
        """Node ids to try, current leader guess first."""
        ids = list(self._peers)
        if self._leader_guess in self._peers:
            ids.remove(self._leader_guess)
            ids.insert(0, self._leader_guess)
        return ids

    def submit(self, command: str, *, retries: int = 30, retry_delay: float = 0.1) -> str:
        """Submit a command and return its applied result.

        Tries the suspected leader first, follows leader hints, and retries
        across re-elections until the command commits or the budget is spent.

        Args:
            command: The command string (e.g. ``"SET x 1"``).
            retries: Number of full sweeps over the cluster to attempt.
            retry_delay: Pause between sweeps, in seconds.

        Returns:
            The result the state machine produced for the committed command.

        Raises:
            RaftClientError: If the command never committed within the budget.
        """
        last_error = "no reachable node"
        for _ in range(retries):
            for node_id in self._candidate_order():
                reply = send_message(
                    self._peers[node_id].address,
                    ClientCommandRequest(command),
                    self._rpc_timeout,
                )
                if reply is None:
                    continue
                assert isinstance(reply, ClientCommandResponse)
                if reply.ok:
                    self._leader_guess = node_id
                    return reply.result or ""
                if reply.leader_hint is not None:
                    self._leader_guess = reply.leader_hint
                last_error = reply.error or "unknown error"
            time.sleep(retry_delay)
        raise RaftClientError(f"command {command!r} failed: {last_error}")

    def read_log(self, node_id: Optional[int] = None) -> list[LogEntry]:
        """Read back the committed log from a node (default: the leader).

        Args:
            node_id: Node to read from; when ``None`` the current leader is used.

        Returns:
            The list of committed :class:`~raft.log.LogEntry` objects.

        Raises:
            RaftClientError: If no node could be reached.
        """
        status = self.status(node_id)
        if status is None:
            raise RaftClientError("no node reachable for read")
        return [e for e in status.log if e.index <= status.commit_index]

    def status(self, node_id: Optional[int] = None) -> Optional[StatusResponse]:
        """Return a status snapshot from ``node_id`` or the discovered leader."""
        order = [node_id] if node_id is not None else self._candidate_order()
        for nid in order:
            reply = send_message(self._peers[nid].address, StatusRequest(), self._rpc_timeout)
            if isinstance(reply, StatusResponse):
                if reply.role == "leader":
                    self._leader_guess = nid
                return reply
        return None


# ---------------------------------------------------------------------------
# Runnable entry point: ``python -m raft.client ...``
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> None:
    """Entry point for a small command-line client."""
    parser = argparse.ArgumentParser(description="Submit commands to a Raft cluster.")
    parser.add_argument("--peers", required=True, help="cluster spec 'id:host:port,...'")
    sub = parser.add_subparsers(dest="action", required=True)

    submit_p = sub.add_parser("submit", help="submit a command")
    submit_p.add_argument("command", help="e.g. 'SET x 1'")

    read_p = sub.add_parser("read", help="read the committed log")
    read_p.add_argument("--node", type=int, default=None, help="node to read from")

    args = parser.parse_args(argv)
    client = RaftClient(config.parse_peers(args.peers))

    if args.action == "submit":
        result = client.submit(args.command)
        print(result)
    elif args.action == "read":
        entries = client.read_log(args.node)
        for entry in entries:
            print(f"{entry.index:>4}  term={entry.term:<3}  {entry.command}")


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()
