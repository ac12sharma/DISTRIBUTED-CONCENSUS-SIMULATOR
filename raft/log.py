"""The replicated log: the single source of truth Raft keeps consistent.

Two ideas carry most of the weight here and are worth holding in your head:

* **Every entry is stamped with the term in which the leader created it.**  The
  term is what lets a follower detect that its history diverged from the
  leader's and lets Raft prove the *Log Matching Property*: if two logs contain
  an entry with the same index and term, then the logs are identical in all
  preceding entries.

* **Indexing is 1-based.**  We store a sentinel entry at index 0 (term 0) so
  that ``prev_log_index``/``prev_log_term`` arithmetic in AppendEntries never
  needs a special case for "the very first real entry".
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LogEntry:
    """A single command in the replicated log.

    Attributes:
        term: The leader's term when this entry was created.  This is the field
            that makes log comparison and conflict detection possible.
        index: The 1-based position of this entry in the log.
        command: The opaque command string handed to the state machine once the
            entry is committed.
    """

    term: int
    index: int
    command: str

    def to_dict(self) -> dict[str, object]:
        """Serialize the entry to a JSON-friendly dictionary."""
        return {"term": self.term, "index": self.index, "command": self.command}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "LogEntry":
        """Reconstruct an entry from its dictionary form."""
        return cls(
            term=int(data["term"]),  # type: ignore[arg-type]
            index=int(data["index"]),  # type: ignore[arg-type]
            command=str(data["command"]),
        )


class Log:
    """An append-only, 1-indexed log of :class:`LogEntry` objects.

    Internally entries are stored in a list whose slot ``0`` is a fixed sentinel
    ``LogEntry(term=0, index=0, command="")``.  Real entries therefore start at
    index ``1`` and ``self._entries[i].index == i`` always holds, which keeps the
    consistency checks below easy to read.
    """

    def __init__(self) -> None:
        self._entries: list[LogEntry] = [LogEntry(term=0, index=0, command="")]

    # --- size / lookup -----------------------------------------------------

    def __len__(self) -> int:
        """Number of *real* entries (excludes the index-0 sentinel)."""
        return len(self._entries) - 1

    @property
    def last_index(self) -> int:
        """Index of the last entry, or ``0`` when the log is empty."""
        return len(self._entries) - 1

    @property
    def last_term(self) -> int:
        """Term of the last entry, or ``0`` when the log is empty."""
        return self._entries[-1].term

    def term_at(self, index: int) -> int:
        """Return the term of the entry at ``index``.

        Args:
            index: A log index in ``[0, last_index]``.

        Returns:
            The term stored at ``index``.

        Raises:
            IndexError: If ``index`` is outside the current log.
        """
        if index < 0 or index > self.last_index:
            raise IndexError(f"log index {index} out of range (last={self.last_index})")
        return self._entries[index].term

    def get(self, index: int) -> LogEntry:
        """Return the entry at ``index`` (the sentinel for ``index == 0``)."""
        if index < 0 or index > self.last_index:
            raise IndexError(f"log index {index} out of range (last={self.last_index})")
        return self._entries[index]

    def entries_from(self, index: int) -> list[LogEntry]:
        """Return all real entries with ``entry.index >= index``.

        Used by a leader to build the ``entries`` payload of an AppendEntries
        RPC starting at a follower's ``next_index``.
        """
        start = max(index, 1)
        return list(self._entries[start:])

    def slice(self, start: int, end: int) -> list[LogEntry]:
        """Return entries in the half-open index range ``[start, end)``."""
        start = max(start, 1)
        end = max(end, 1)
        return list(self._entries[start:end])

    # --- mutation ----------------------------------------------------------

    def append_command(self, term: int, command: str) -> LogEntry:
        """Append a brand-new command to the end of the log (leader path).

        Args:
            term: The current leader term to stamp on the entry.
            command: The command string to store.

        Returns:
            The newly created :class:`LogEntry`, including its assigned index.
        """
        entry = LogEntry(term=term, index=self.last_index + 1, command=command)
        self._entries.append(entry)
        return entry

    def has_entry(self, index: int, term: int) -> bool:
        """Whether the log contains an entry at ``index`` with the given ``term``.

        This is exactly the AppendEntries consistency check on
        ``prev_log_index``/``prev_log_term``.  ``index == 0`` is always true
        (the sentinel), which is how a leader appends the very first entry.
        """
        if index < 0 or index > self.last_index:
            return False
        return self._entries[index].term == term

    def append_entries(self, prev_index: int, entries: list[LogEntry]) -> None:
        """Splice replicated ``entries`` in after ``prev_index`` (follower path).

        Implements the AppendEntries log-merge rules from the paper:

        * Existing entries that *agree* with the incoming ones (same index and
          term) are left untouched -- we never truncate on a mere heartbeat or
          a duplicated request, which keeps replication idempotent.
        * The first incoming entry that *conflicts* with an existing entry
          (same index, different term) triggers a truncation of everything from
          that point on, after which the remaining incoming entries are
          appended.

        Args:
            prev_index: The index immediately before ``entries`` (already known
                to match by the caller's consistency check).
            entries: The contiguous run of entries to merge in.
        """
        for offset, entry in enumerate(entries):
            index = prev_index + 1 + offset
            if index <= self.last_index:
                if self._entries[index].term == entry.term:
                    continue  # identical entry already present -> idempotent
                # Conflict: drop this entry and everything after it.
                del self._entries[index:]
            self._entries.append(entry)

    # --- (de)serialization for persistence --------------------------------

    def to_list(self) -> list[dict[str, object]]:
        """Serialize the real entries (sentinel excluded) for persistence."""
        return [e.to_dict() for e in self._entries[1:]]

    @classmethod
    def from_list(cls, data: list[dict[str, object]]) -> "Log":
        """Rebuild a log from its persisted list of entries."""
        log = cls()
        for item in data:
            log._entries.append(LogEntry.from_dict(item))
        return log

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        terms = [e.term for e in self._entries[1:]]
        return f"Log(last_index={self.last_index}, last_term={self.last_term}, terms={terms})"
