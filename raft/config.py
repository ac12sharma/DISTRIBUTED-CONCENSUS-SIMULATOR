"""Shared configuration: cluster membership and Raft timing constants.

Keeping the timing knobs in one place makes the behaviour of the cluster easy to
reason about and easy to tune from tests.  The defaults are deliberately on the
"fast" side (tens to low-hundreds of milliseconds) so a local simulation reacts
quickly while still leaving enough head-room for the simulated network latency.
"""

from __future__ import annotations

from dataclasses import dataclass


# --- Raft timing -----------------------------------------------------------
#
# Raft only requires that the *broadcast time* (the time to send RPCs to every
# peer and get responses) is much smaller than the election timeout, which in
# turn is much smaller than the mean time between failures:
#
#     broadcastTime << electionTimeout << MTBF
#
# Election timeouts are randomized in ``[ELECTION_TIMEOUT_MIN_MS,
# ELECTION_TIMEOUT_MAX_MS]`` so that split votes are rare: nodes time out at
# different moments, one of them almost always wins the race cleanly.

ELECTION_TIMEOUT_MIN_MS: int = 300
ELECTION_TIMEOUT_MAX_MS: int = 600

#: How often a leader sends heartbeats / replication RPCs.  Must be comfortably
#: below ``ELECTION_TIMEOUT_MIN_MS`` so a healthy leader keeps followers calm.
HEARTBEAT_INTERVAL_MS: int = 80

#: Per-RPC network timeout used by the transport when waiting for a reply.
RPC_TIMEOUT_MS: int = 200


@dataclass(frozen=True)
class PeerInfo:
    """Network identity of a single node in the cluster."""

    node_id: int
    host: str
    port: int

    @property
    def address(self) -> tuple[str, int]:
        """Return the ``(host, port)`` tuple used by the socket layer."""
        return (self.host, self.port)


def parse_peers(spec: str) -> dict[int, PeerInfo]:
    """Parse a cluster specification string into a peer map.

    The format is a comma-separated list of ``id:host:port`` triples, e.g.::

        "0:127.0.0.1:5000,1:127.0.0.1:5001,2:127.0.0.1:5002"

    Args:
        spec: The cluster specification string.

    Returns:
        A mapping of ``node_id -> PeerInfo`` for every node in the cluster.

    Raises:
        ValueError: If the specification is malformed or contains duplicate ids.
    """
    peers: dict[int, PeerInfo] = {}
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) != 3:
            raise ValueError(f"invalid peer token {token!r}; expected id:host:port")
        node_id = int(parts[0])
        host = parts[1]
        port = int(parts[2])
        if node_id in peers:
            raise ValueError(f"duplicate node id {node_id} in peer spec")
        peers[node_id] = PeerInfo(node_id=node_id, host=host, port=port)
    if not peers:
        raise ValueError("peer spec did not contain any nodes")
    return peers


def format_peers(peers: dict[int, PeerInfo]) -> str:
    """Render a peer map back into the ``id:host:port,...`` string format."""
    return ",".join(
        f"{p.node_id}:{p.host}:{p.port}" for p in sorted(peers.values(), key=lambda x: x.node_id)
    )
