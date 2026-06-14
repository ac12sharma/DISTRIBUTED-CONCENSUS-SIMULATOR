# Distributed Consensus Simulator (Raft)

A small, readable implementation of the [Raft consensus
algorithm](https://raft.github.io/raft.pdf) you can run locally, read in an
afternoon, and explain in an interview. Each node is a **real OS process** that
talks to its peers over **TCP**, so "crash a node" means actually killing a
process and "restart it" means relaunching it and watching it recover its state
from disk.

It implements the full Raft core — **leader election, log replication,
heartbeats, terms, and persistence** — and wraps it in a harness that injects
**configurable message loss and latency** and can **crash/restart nodes at
runtime**.

```
$ python -m raft.simulator --nodes 5
================================================================
  KILL-THE-LEADER SCENARIO REPORT
================================================================
  Initial leader        : node 4
  New leader            : node 0
  Re-election / recovery: 391 ms
  Committed before crash: 5 entries
  Committed at the end  : 10 entries
  Nodes converged       : 5
================================================================
  (a) new leader elected      : PASS
  (b) no committed entry lost  : PASS
  (c) all logs converged      : PASS
================================================================
  RESULT: PASS
================================================================
```

---

## Quick start

No third-party runtime dependencies — only the Python standard library
(Python 3.10+). The only dev dependency is `pytest`.

```bash
# 1. (optional) create a virtualenv
python -m venv .venv && source .venv/bin/activate

# 2. install the test dependency
pip install -r requirements.txt

# 3. run the headline experiment: kill the leader of a 5-node cluster
python -m raft.simulator --nodes 5

# 4. run it on a hostile network (15% loss, 10-40ms latency)
python -m raft.simulator --nodes 5 --loss 0.15 --latency-min-ms 10 --latency-max-ms 40

# 5. run the tests
pytest                       # everything (unit + integration)
pytest -m "not integration"  # fast unit tests only (~0.1s)
pytest -m integration        # the end-to-end cluster tests only
```

### Running a cluster by hand

You can also drive the pieces directly. Start five nodes in five terminals (or
background them), then submit and read with the client:

```bash
PEERS="0:127.0.0.1:6000,1:127.0.0.1:6001,2:127.0.0.1:6002,3:127.0.0.1:6003,4:127.0.0.1:6004"

# one per terminal (node 0 shown; repeat for --id 1..4)
python -m raft.node --id 0 --peers "$PEERS" --data-dir raft-data --log-level INFO

# submit a command (the client finds the leader and follows re-elections)
python -m raft.client --peers "$PEERS" submit "SET name ada"
python -m raft.client --peers "$PEERS" submit "APPEND name lovelace"

# read back the committed, replicated log
python -m raft.client --peers "$PEERS" read
#    1  term=1    SET name ada
#    2  term=1    APPEND name lovelace
```

Each node persists its state to `raft-data/node-<id>.state.json`, so you can
`Ctrl-C` a node and restart it with the same command — it rejoins and catches
up.

---

## Architecture overview

The package is split along the lines of the Raft paper so each concept lives in
one place:

| Module | Responsibility |
| --- | --- |
| `raft/rpc.py` | Typed wire messages, length-prefixed JSON framing over TCP, the threaded `RpcServer`, and `NetworkConfig` (simulated loss + latency). |
| `raft/log.py` | The 1-indexed replicated `Log` and the AppendEntries matching / conflict-truncation rules. |
| `raft/state_machine.py` | A deterministic key/value state machine that committed entries are applied to. |
| `raft/persistence.py` | Atomic on-disk storage for the durable triple `(currentTerm, votedFor, log)`. |
| `raft/node.py` | The `RaftNode`: roles, terms, election, replication, heartbeats, the applier — the algorithm itself. |
| `raft/client.py` | A leader-following client (`submit` / `read_log`) that retries across re-elections. |
| `raft/simulator.py` | Cluster orchestration, failure injection, convergence checks, and the kill-the-leader harness. |
| `raft/config.py` | Cluster-membership parsing and Raft timing constants. |
| `raft/logging_setup.py` | Structured (JSON or human) logging. |

### How a node is wired

Each `RaftNode` runs a handful of threads, all coordinating through **one
re-entrant lock**:

```
                         +--------------------------------------+
   peers -- TCP -------> |  RpcServer (accept loop + 1 thread   |
                         |  per connection) -> _dispatch()      |
                         +---------------+----------------------+
                                         | handlers mutate state
                +------------------------v-------------------------+
                |                  shared state                    |
   ticker -----># term / role / log / commitIndex (one RLock)      #<-- applier
   (elections,  |                                                  |   (applies
    heartbeats) +------------------------+-------------------------+    committed
                                         | senders snapshot, then        entries to
                         +---------------v----------------------+         the KV SM)
   peers <-- TCP ------  | RequestVote / AppendEntries senders  |
                         +--------------------------------------+
```

The **golden concurrency rule**, applied everywhere: *hold the lock while reading
or mutating state, but never hold it across a network call.* Senders snapshot
what they need under the lock, release it, perform the blocking RPC, then
re-acquire the lock to fold the reply back in (re-checking `role`/`term`, because
the world may have moved on).

---

## How it works

### Leader election

Every node is a `FOLLOWER`, `CANDIDATE`, or `LEADER`. A follower that doesn't
hear from a leader before its **randomized** election timeout (300–600 ms) starts
an election: it bumps the term, votes for itself, and asks every peer for a vote.
A voter grants its vote only if it hasn't already voted this term **and** the
candidate's log is at least as up-to-date as its own (the *election
restriction*). The first candidate to collect a majority becomes leader and
immediately starts sending heartbeats, which keep followers from timing out.

```mermaid
sequenceDiagram
    autonumber
    participant F1 as Follower 1
    participant C as Candidate (node 2)
    participant F3 as Follower 3

    Note over C: election timeout fires<br/>term 4, vote for self
    C->>F1: RequestVote(term=4, lastLogIndex, lastLogTerm)
    C->>F3: RequestVote(term=4, lastLogIndex, lastLogTerm)
    Note over F1: not voted in term 4<br/>& candidate log up-to-date
    F1-->>C: voteGranted = true
    F3-->>C: voteGranted = true
    Note over C: majority reached -><br/>become LEADER (term 4)
    C->>F1: AppendEntries(term=4, entries=[])
    C->>F3: AppendEntries(term=4, entries=[])
    Note over F1,F3: reset election timers,<br/>recognize leader 2
```

The state transitions every server follows:

```mermaid
stateDiagram-v2
    [*] --> Follower
    Follower --> Candidate: election timeout<br/>(no heartbeat)
    Candidate --> Candidate: split vote -><br/>timeout, new term
    Candidate --> Leader: wins majority
    Candidate --> Follower: discovers current leader<br/>or higher term
    Leader --> Follower: discovers higher term
```

### Log replication

A client sends a command to the leader. The leader appends it to its own log,
then replicates it to followers with `AppendEntries`. Each follower runs a
consistency check (`prevLogIndex`/`prevLogTerm`) before appending; on a mismatch
it returns a **conflict hint** so the leader rewinds a whole term at a time
instead of one entry per round-trip. Once an entry from the **current term** is
stored on a majority, the leader advances its `commitIndex`, applies the entry to
the state machine, and returns the result to the client. Followers learn the new
commit point from the next `AppendEntries` and apply in lock-step.

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant L as Leader
    participant F1 as Follower 1
    participant F2 as Follower 2

    Client->>L: submit("SET x 1")
    Note over L: append @ index i, term t<br/>(log persisted)
    L->>F1: AppendEntries(prevLog, entries=[i], leaderCommit)
    L->>F2: AppendEntries(prevLog, entries=[i], leaderCommit)
    Note over F1,F2: consistency check ok -><br/>append & persist
    F1-->>L: success, matchIndex=i
    F2-->>L: success, matchIndex=i
    Note over L: majority has i AND entry.term==t<br/>-> commitIndex=i, apply to SM
    L-->>Client: ok, result="OK", index=i
    L->>F1: AppendEntries(..., leaderCommit=i)
    L->>F2: AppendEntries(..., leaderCommit=i)
    Note over F1,F2: commitIndex=i -> apply to SM
```

### Surviving a leader crash (the harness)

`run_kill_leader_scenario` (and `python -m raft.simulator`) starts a cluster,
submits commands, **crashes the current leader** with `SIGKILL`, times the
re-election, submits more commands, restarts the dead node, and verifies the
three properties the project is judged on:

- **(a)** a new, *different* leader is elected;
- **(b)** no committed entry is lost — the pre-crash committed log is still a
  **prefix** of the final committed log (order and position preserved);
- **(c)** every node converges to one identical committed log.

It prints the **re-election / recovery time** (typically ~150–400 ms on a clean
link; longer under loss).

---

## Network fault injection

`NetworkConfig` is applied to every outbound RPC:

- `--loss P` drops each RPC with probability `P` (models either the request or
  the reply being lost — the caller just sees "no response").
- `--latency-min-ms` / `--latency-max-ms` add a uniform random one-way delay.

Raft tolerates this without any special handling: a lost `RequestVote` just means
the candidate retries after its randomized timeout; a lost `AppendEntries` is
resent on the next heartbeat; and the quorum commit rule means a minority of lost
messages can never advance commit incorrectly. The only visible effect is that
recovery takes longer.

---

## Design decisions & trade-offs

**Threads + one big lock, not `asyncio`.** Each node uses a thread per concern
(server accept loop, per-connection handlers, a ticker, an applier) guarded by a
single re-entrant lock. This mirrors the canonical Raft implementations (e.g. MIT
6.824) and keeps the code linear and easy to explain. The trade-off is that it
won't scale to thousands of nodes — but a consensus group is almost always 3, 5,
or 7 members, so that ceiling is irrelevant here. The discipline "never hold the
lock across I/O" is what keeps it deadlock-free.

**Connection-per-RPC over TCP.** Every RPC opens a fresh connection, exchanges
one length-prefixed JSON frame each way, and closes. This is not the most
efficient design (a real system would pool connections or use gRPC streams), but
it is the most *legible* and the most *crash-friendly*: a dead node yields an
instant `ConnectionRefused` instead of a hung pooled socket, and every failure
mode collapses into one "no answer" (`None`) case for the caller to handle.

**JSON on the wire.** Human-readable and trivially debuggable by eye, at the cost
of size and speed versus a binary codec like protobuf. For a learning/simulation
tool, inspectability wins.

**Synchronous, blocking client commands.** `submit()` blocks on the leader until
the entry commits and returns the *actual* applied result, rather than returning
an ack and making the client poll. Simpler client code; the trade-off is one
in-flight command per client connection.

**Persist on every change, with `fsync`.** `currentTerm`, `votedFor`, and the
`log` are written atomically (temp file + `os.replace`) before the node acts on
them. This is what makes crash/restart safe and correct, at the cost of a disk
sync on the hot path. A production system would batch these or use a log-append
format; here correctness and clarity matter more than write throughput.

**State machine = in-memory KV store.** Just enough to make the replicated log
meaningful and readable in a demo (`SET/GET/DEL/APPEND`). The state machine is
deliberately decoupled from Raft, so swapping in a different one touches only
`state_machine.py`.

**Reads are not linearizable.** `read_log` returns a node's committed entries
directly. A fully linearizable read would route through the log (or use a
leader-lease / ReadIndex). This is a conscious simplification — the project's
focus is election + replication safety, and the trade-off is documented rather
than hidden.

### What is intentionally *not* implemented

To keep the project focused and small, these parts of full Raft are out of
scope: **log compaction / snapshotting** (the log grows unbounded),
**cluster-membership changes** (joint consensus), **pre-vote** (to avoid
disruptive term inflation from a partitioned node), and **batching/pipelining**
of `AppendEntries`. Each is noted here so the boundaries of the implementation
are explicit.

---

## Repository layout

```
raft/
  rpc.py            # messages + TCP transport + network simulation
  log.py            # replicated log + matching rules
  state_machine.py  # deterministic KV state machine
  persistence.py    # atomic durable state
  node.py           # the Raft node (elections, replication, heartbeats)
  client.py         # leader-following client + CLI
  simulator.py      # cluster orchestration + failure injection + harness CLI
  config.py         # membership parsing + timing constants
  logging_setup.py  # structured logging
tests/
  test_log.py            # log indexing / matching / conflict rules
  test_term.py           # term + RequestVote/AppendEntries + commit rule
  test_state_machine.py  # determinism of the KV machine
  test_persistence.py    # durable-state round-trips
  test_integration.py    # kill-the-leader on a real 5-node cluster
```
