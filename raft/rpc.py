"""Wire protocol and transport for the cluster.

This module is the only place that knows how nodes actually talk to each other.
It contains three things:

1. **Typed messages** -- small frozen dataclasses for every RPC in the system
   (the two Raft RPCs plus client/status messages).  Keeping them typed means
   the node logic reads in terms of ``msg.term`` rather than ``msg["term"]``.

2. **Transport** -- a request/response framing over plain TCP.  Each RPC opens a
   fresh connection, sends one length-prefixed JSON frame, reads one
   length-prefixed JSON frame back, and closes.  Connection-per-RPC is not the
   most efficient design, but it is the easiest to reason about and it makes a
   crashed node fail loudly (connection refused) instead of hanging.

3. **Network simulation** -- :class:`NetworkConfig` injects configurable message
   loss and latency on the *sending* side so we can study how Raft behaves on an
   unreliable link.
"""

from __future__ import annotations

import json
import random
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .log import LogEntry

# 4-byte big-endian unsigned length prefix in front of every JSON frame.
_LENGTH_PREFIX = struct.Struct(">I")
_MAX_FRAME_BYTES = 16 * 1024 * 1024  # generous safety cap on a single message


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------
#
# Every message knows its own ``MSG_TYPE`` and how to (de)serialize its payload.
# The wire envelope is ``{"type": <MSG_TYPE>, "payload": {...}}`` which makes the
# stream self-describing and trivial to dispatch on.


@dataclass(frozen=True)
class RequestVoteRequest:
    """Candidate -> peers: "please vote for me in this term"."""

    MSG_TYPE = "RequestVote"

    term: int
    candidate_id: int
    last_log_index: int
    last_log_term: int

    def to_dict(self) -> dict[str, object]:
        return {
            "term": self.term,
            "candidate_id": self.candidate_id,
            "last_log_index": self.last_log_index,
            "last_log_term": self.last_log_term,
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "RequestVoteRequest":
        return cls(
            term=int(d["term"]),  # type: ignore[arg-type]
            candidate_id=int(d["candidate_id"]),  # type: ignore[arg-type]
            last_log_index=int(d["last_log_index"]),  # type: ignore[arg-type]
            last_log_term=int(d["last_log_term"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class RequestVoteResponse:
    """Peer -> candidate: whether the vote was granted, and the peer's term."""

    MSG_TYPE = "RequestVoteReply"

    term: int
    vote_granted: bool

    def to_dict(self) -> dict[str, object]:
        return {"term": self.term, "vote_granted": self.vote_granted}

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "RequestVoteResponse":
        return cls(term=int(d["term"]), vote_granted=bool(d["vote_granted"]))  # type: ignore[arg-type]


@dataclass(frozen=True)
class AppendEntriesRequest:
    """Leader -> followers: replicate entries (empty list == heartbeat)."""

    MSG_TYPE = "AppendEntries"

    term: int
    leader_id: int
    prev_log_index: int
    prev_log_term: int
    entries: list[LogEntry]
    leader_commit: int

    def to_dict(self) -> dict[str, object]:
        return {
            "term": self.term,
            "leader_id": self.leader_id,
            "prev_log_index": self.prev_log_index,
            "prev_log_term": self.prev_log_term,
            "entries": [e.to_dict() for e in self.entries],
            "leader_commit": self.leader_commit,
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "AppendEntriesRequest":
        raw_entries: list[dict[str, object]] = d["entries"]  # type: ignore[assignment]
        return cls(
            term=int(d["term"]),  # type: ignore[arg-type]
            leader_id=int(d["leader_id"]),  # type: ignore[arg-type]
            prev_log_index=int(d["prev_log_index"]),  # type: ignore[arg-type]
            prev_log_term=int(d["prev_log_term"]),  # type: ignore[arg-type]
            entries=[LogEntry.from_dict(e) for e in raw_entries],
            leader_commit=int(d["leader_commit"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class AppendEntriesResponse:
    """Follower -> leader: success plus hints for fast log back-up.

    ``match_index`` lets a successful reply tell the leader exactly how far the
    follower's log now matches, and ``conflict_index`` lets a failed reply tell
    the leader where to retry from -- both avoid the slow one-index-at-a-time
    decrement of the naive algorithm.
    """

    MSG_TYPE = "AppendEntriesReply"

    term: int
    success: bool
    match_index: int
    conflict_index: int

    def to_dict(self) -> dict[str, object]:
        return {
            "term": self.term,
            "success": self.success,
            "match_index": self.match_index,
            "conflict_index": self.conflict_index,
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "AppendEntriesResponse":
        return cls(
            term=int(d["term"]),  # type: ignore[arg-type]
            success=bool(d["success"]),
            match_index=int(d["match_index"]),  # type: ignore[arg-type]
            conflict_index=int(d["conflict_index"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class ClientCommandRequest:
    """Client -> node: submit a command to be replicated and committed."""

    MSG_TYPE = "ClientCommand"

    command: str

    def to_dict(self) -> dict[str, object]:
        return {"command": self.command}

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "ClientCommandRequest":
        return cls(command=str(d["command"]))


@dataclass(frozen=True)
class ClientCommandResponse:
    """Node -> client: the outcome of a submitted command.

    On a non-leader the node sets ``leader_hint`` so the client can retry
    against the right node without blindly polling the whole cluster.
    """

    MSG_TYPE = "ClientCommandReply"

    ok: bool
    leader_hint: Optional[int] = None
    result: Optional[str] = None
    index: Optional[int] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "leader_hint": self.leader_hint,
            "result": self.result,
            "index": self.index,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "ClientCommandResponse":
        return cls(
            ok=bool(d["ok"]),
            leader_hint=None if d.get("leader_hint") is None else int(d["leader_hint"]),  # type: ignore[arg-type]
            result=None if d.get("result") is None else str(d["result"]),
            index=None if d.get("index") is None else int(d["index"]),  # type: ignore[arg-type]
            error=None if d.get("error") is None else str(d["error"]),
        )


@dataclass(frozen=True)
class StatusRequest:
    """Client/harness -> node: ask for a snapshot of the node's Raft state."""

    MSG_TYPE = "Status"

    def to_dict(self) -> dict[str, object]:
        return {}

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "StatusRequest":
        return cls()


@dataclass(frozen=True)
class StatusResponse:
    """Node -> client/harness: a read-only snapshot used by the test harness."""

    MSG_TYPE = "StatusReply"

    node_id: int
    role: str
    term: int
    leader_id: Optional[int]
    commit_index: int
    last_applied: int
    log: list[LogEntry] = field(default_factory=list)
    kv: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "role": self.role,
            "term": self.term,
            "leader_id": self.leader_id,
            "commit_index": self.commit_index,
            "last_applied": self.last_applied,
            "log": [e.to_dict() for e in self.log],
            "kv": self.kv,
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "StatusResponse":
        raw_log: list[dict[str, object]] = d.get("log", [])  # type: ignore[assignment]
        return cls(
            node_id=int(d["node_id"]),  # type: ignore[arg-type]
            role=str(d["role"]),
            term=int(d["term"]),  # type: ignore[arg-type]
            leader_id=None if d.get("leader_id") is None else int(d["leader_id"]),  # type: ignore[arg-type]
            commit_index=int(d["commit_index"]),  # type: ignore[arg-type]
            last_applied=int(d["last_applied"]),  # type: ignore[arg-type]
            log=[LogEntry.from_dict(e) for e in raw_log],
            kv=dict(d.get("kv", {})),  # type: ignore[arg-type]
        )


# A message is any of the dataclasses above.  We keep an explicit registry so
# decoding is a simple table lookup rather than a chain of ``if`` statements.
Message = object
_MESSAGE_TYPES: dict[str, type] = {
    cls.MSG_TYPE: cls  # type: ignore[attr-defined]
    for cls in (
        RequestVoteRequest,
        RequestVoteResponse,
        AppendEntriesRequest,
        AppendEntriesResponse,
        ClientCommandRequest,
        ClientCommandResponse,
        StatusRequest,
        StatusResponse,
    )
}


def encode_message(message: Message) -> bytes:
    """Serialize a message dataclass into its JSON frame body (no length prefix).

    The length prefix is added by :func:`_send_frame` at the moment of writing,
    so callers never have to worry about framing themselves.
    """
    envelope = {"type": message.MSG_TYPE, "payload": message.to_dict()}  # type: ignore[attr-defined]
    return json.dumps(envelope, separators=(",", ":")).encode("utf-8")


def decode_message(body: bytes) -> Message:
    """Deserialize a JSON frame body back into its message dataclass.

    Args:
        body: The JSON payload (without the length prefix).

    Returns:
        The reconstructed message dataclass.

    Raises:
        ValueError: If the message type is unknown or the JSON is malformed.
    """
    envelope = json.loads(body.decode("utf-8"))
    msg_type = envelope["type"]
    cls = _MESSAGE_TYPES.get(msg_type)
    if cls is None:
        raise ValueError(f"unknown message type {msg_type!r}")
    return cls.from_dict(envelope["payload"])


# ---------------------------------------------------------------------------
# Network simulation
# ---------------------------------------------------------------------------


@dataclass
class NetworkConfig:
    """Tunable, simulated network conditions applied on the sending side.

    Attributes:
        loss: Probability in ``[0, 1]`` that any single RPC is silently dropped.
            A drop models either the request or the reply being lost -- in both
            cases the caller simply observes "no response".
        latency_min_ms: Lower bound of the uniform one-way delay, in ms.
        latency_max_ms: Upper bound of the uniform one-way delay, in ms.
        seed: Optional seed for reproducible loss/latency in tests.
    """

    loss: float = 0.0
    latency_min_ms: float = 0.0
    latency_max_ms: float = 0.0
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._lock = threading.Lock()

    def next_delay_or_drop(self) -> Optional[float]:
        """Roll the dice for one RPC.

        Returns:
            ``None`` if the RPC should be dropped, otherwise the delay (in
            seconds) the caller should sleep before sending.
        """
        with self._lock:
            if self.loss > 0.0 and self._rng.random() < self.loss:
                return None
            if self.latency_max_ms <= 0.0:
                return 0.0
            lo = max(0.0, self.latency_min_ms)
            hi = max(lo, self.latency_max_ms)
            return self._rng.uniform(lo, hi) / 1000.0


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


def _send_frame(sock: socket.socket, body: bytes) -> None:
    """Write a single length-prefixed frame to ``sock``."""
    sock.sendall(_LENGTH_PREFIX.pack(len(body)) + body)


def _recv_exactly(sock: socket.socket, n: int) -> Optional[bytes]:
    """Read exactly ``n`` bytes from ``sock`` or ``None`` if the peer hung up."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_frame(sock: socket.socket) -> Optional[bytes]:
    """Read one length-prefixed frame body, or ``None`` on a clean EOF."""
    header = _recv_exactly(sock, _LENGTH_PREFIX.size)
    if header is None:
        return None
    (length,) = _LENGTH_PREFIX.unpack(header)
    if length > _MAX_FRAME_BYTES:
        raise ValueError(f"frame of {length} bytes exceeds cap {_MAX_FRAME_BYTES}")
    return _recv_exactly(sock, length)


def send_message(
    address: tuple[str, int],
    message: Message,
    timeout: float,
    network: Optional[NetworkConfig] = None,
) -> Optional[Message]:
    """Send one RPC and wait for its reply.

    The whole exchange (connect, send, receive, close) runs over a single fresh
    TCP connection.  Any failure -- a simulated drop, a refused connection from
    a crashed node, or a timeout -- is reported uniformly as ``None`` so callers
    have exactly one "no answer" case to handle.

    Args:
        address: ``(host, port)`` of the destination node.
        message: The request message to send.
        timeout: Socket timeout in seconds for connect/recv.
        network: Optional simulated network conditions to apply before sending.

    Returns:
        The decoded reply message, or ``None`` if no reply was obtained.
    """
    if network is not None:
        delay = network.next_delay_or_drop()
        if delay is None:
            return None  # simulated packet loss
        if delay > 0.0:
            time.sleep(delay)

    try:
        with socket.create_connection(address, timeout=timeout) as sock:
            sock.settimeout(timeout)
            _send_frame(sock, encode_message(message))
            reply = _recv_frame(sock)
    except OSError:
        return None
    if reply is None:
        return None
    return decode_message(reply)


class RpcServer:
    """A threaded TCP server that turns inbound frames into handler calls.

    The server owns an accept loop plus one short-lived thread per connection.
    Each connection carries exactly one request/response exchange, matching the
    client side of :func:`send_message`.
    """

    def __init__(
        self,
        address: tuple[str, int],
        handler: Callable[[Message], Message],
        *,
        name: str = "rpc-server",
    ) -> None:
        """Create (but do not start) the server.

        Args:
            address: ``(host, port)`` to bind and listen on.
            handler: Callback mapping a request message to a response message.
            name: Thread-name prefix, handy when reading logs.
        """
        self._address = address
        self._handler = handler
        self._name = name
        self._sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self) -> None:
        """Bind, listen and begin accepting connections in the background."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(self._address)
        sock.listen(128)
        sock.settimeout(0.2)  # periodic wakeups so we can observe the stop flag
        self._sock = sock
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name=f"{self._name}-accept", daemon=True
        )
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._serve_connection, args=(conn,), name=f"{self._name}-conn", daemon=True
            ).start()

    def _serve_connection(self, conn: socket.socket) -> None:
        with conn:
            try:
                body = _recv_frame(conn)
                if body is None:
                    return
                request = decode_message(body)
                response = self._handler(request)
                _send_frame(conn, encode_message(response))
            except (OSError, ValueError):
                # A malformed frame or a peer that vanished mid-exchange is not
                # fatal to the server; just drop this one connection.
                return

    def stop(self) -> None:
        """Stop accepting and close the listening socket."""
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=1.0)
