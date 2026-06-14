"""The deterministic state machine that committed log entries are applied to.

Raft's job is to make every node agree on the *same ordered sequence of
commands*.  What those commands mean is the state machine's concern.  As long as
the machine is deterministic, feeding every node the identical command sequence
produces identical state -- that is the whole point of replicated state
machines.

Here the machine is a tiny in-memory key/value store with a handful of string
commands so the replicated log is easy to read in a demo:

* ``SET <key> <value>``   -> store value, returns ``"OK"``
* ``DEL <key>``           -> delete key, returns ``"OK"``
* ``APPEND <key> <value>``-> append to existing value, returns the new value
* ``GET <key>``           -> returns the value (read of already-applied state)
"""

from __future__ import annotations


class StateMachineError(ValueError):
    """Raised when a command string cannot be parsed or executed."""


class KeyValueStateMachine:
    """A deterministic key/value store driven by the committed log.

    The store is intentionally simple and side-effect free apart from mutating
    its own ``_store`` dict, which guarantees that applying the same command
    sequence on every node yields the same state.
    """

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def apply(self, command: str) -> str:
        """Apply a single committed command and return its result.

        Args:
            command: A command string such as ``"SET x 1"``.

        Returns:
            A human-readable result string (``"OK"``, a stored value, ...).

        Raises:
            StateMachineError: If the command is empty or uses an unknown verb.
        """
        parts = command.split(" ", 2)
        verb = parts[0].upper() if parts and parts[0] else ""

        if verb == "SET":
            self._require(parts, 3, "SET <key> <value>")
            self._store[parts[1]] = parts[2]
            return "OK"
        if verb == "DEL":
            self._require(parts, 2, "DEL <key>")
            self._store.pop(parts[1], None)
            return "OK"
        if verb == "APPEND":
            self._require(parts, 3, "APPEND <key> <value>")
            self._store[parts[1]] = self._store.get(parts[1], "") + parts[2]
            return self._store[parts[1]]
        if verb == "GET":
            self._require(parts, 2, "GET <key>")
            return self._store.get(parts[1], "")
        raise StateMachineError(f"unknown command verb {verb!r}")

    def snapshot(self) -> dict[str, str]:
        """Return a copy of the current key/value state (for status/debugging)."""
        return dict(self._store)

    @staticmethod
    def _require(parts: list[str], n: int, usage: str) -> None:
        """Validate that a parsed command has exactly ``n`` whitespace fields."""
        if len(parts) != n:
            raise StateMachineError(f"malformed command; expected: {usage}")
