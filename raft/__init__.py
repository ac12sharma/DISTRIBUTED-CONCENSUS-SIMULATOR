"""A small, readable implementation of the Raft consensus algorithm.

The package is intentionally split along the lines of the Raft paper so each
concept lives in one place:

* :mod:`raft.rpc`            - wire messages + TCP transport + network simulation
* :mod:`raft.log`           - the replicated log and its matching rules
* :mod:`raft.state_machine` - the deterministic state machine commands are applied to
* :mod:`raft.node`          - the Raft node (elections, replication, heartbeats)
* :mod:`raft.client`        - a client that submits commands and reads the log
* :mod:`raft.simulator`     - cluster orchestration, failure injection and the harness
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
