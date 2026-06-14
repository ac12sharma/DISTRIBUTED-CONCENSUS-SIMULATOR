"""Durable storage for the three pieces of state Raft must never forget.

Raft's safety proof assumes that ``currentTerm``, ``votedFor`` and the ``log``
survive a crash.  If a node could forget that it already voted in a term, it
might vote twice and split-brain the cluster; if it could forget committed log
entries, it could lose acknowledged data.  So those three fields are written to
disk *before* the node acts on them, and reloaded on restart.

The on-disk format is a single JSON file per node.  It is rewritten atomically
(write to a temp file, then ``os.replace``) so a crash mid-write can never leave
a half-written, unparseable state file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

from .log import Log


@dataclass
class PersistentState:
    """The subset of Raft state that must be durable across restarts."""

    current_term: int = 0
    voted_for: Optional[int] = None
    log: Log = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.log is None:
            self.log = Log()


class Storage:
    """Reads and writes a node's :class:`PersistentState` as one JSON file."""

    def __init__(self, path: str) -> None:
        """Create storage backed by ``path`` (its parent dirs are created)."""
        self._path = path
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)

    def load(self) -> PersistentState:
        """Load persisted state, or return fresh empty state if none exists."""
        if not os.path.exists(self._path):
            return PersistentState()
        with open(self._path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return PersistentState(
            current_term=int(data["current_term"]),
            voted_for=None if data["voted_for"] is None else int(data["voted_for"]),
            log=Log.from_list(data["log"]),
        )

    def save(self, state: PersistentState) -> None:
        """Atomically persist ``state`` to disk.

        The write goes to a sibling temp file which is then ``os.replace``-d over
        the real file -- an atomic rename on POSIX -- so readers and crash
        recovery only ever see a complete file.
        """
        payload = {
            "current_term": state.current_term,
            "voted_for": state.voted_for,
            "log": state.log.to_list(),
        }
        tmp_path = f"{self._path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self._path)
