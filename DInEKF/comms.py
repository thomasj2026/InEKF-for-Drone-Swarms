"""Delayed, lossy inter-drone communication channel for neighbour estimates.

Model
-----
Every `period = 1/rate` seconds each drone j broadcasts its current estimate

    m_j(t_s) = (j, t_s, X_hat_j(t_s), P_j(t_s))

to each neighbour i in the communication graph. Each (j -> i) copy is
independently

    dropped      with probability p_drop,
    delivered at t_s + tau,   tau = delay + jitter * U[0, 1).

With jitter > 0, messages on the same link can arrive out of order unless
`fifo=True`, which forces arrivals on a link to be non-decreasing (as with a
reliable, in-order transport).

Matched realizations
--------------------
For each message copy, two uniforms are always drawn in a fixed order
(drop, jitter), whatever the settings. So, for the same seed and the same
broadcast times:
  * the set of dropped messages is identical across delay/jitter levels, and
  * the jitter draws are identical across drop levels (on surviving messages).
This keeps Monte Carlo comparisons "one variable at a time".

Payloads are copied on send, so later in-place changes to a filter's state
cannot leak into messages that are still in flight.

Clock synchronization is assumed: t_s is the true send time.

Usage
-----
    net = Network(num_drones=4, edges=CYCLE_EDGES, rate=10.0,
                  delay=0.1, jitter=0.0, p_drop=0.0, seed=0)
    for k in range(steps):
        t = k * dt
        net.broadcast_due(t, lambda j: (filters[j].X_hat, filters[j].P))
        for msg in net.deliver(t):
            filters[msg.receiver].on_neighbour_message(msg)
"""

from dataclasses import dataclass, field
import heapq
import itertools

import numpy as np

# Undirected communication edges for the 4-drone diamond (0-indexed cycle
# 0-1-2-3-0; drone 0 is the GPS anchor). Matches sensors.CYCLE_PAIRS.
CYCLE_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0)]

_EPS = 1e-9


@dataclass
class NeighbourMessage:
    sender: int
    receiver: int
    seq: int                 # per-sender broadcast counter
    t_send: float            # time the estimate is valid at (t_s)
    t_arrival: float         # delivery time t_s + tau
    X_hat: np.ndarray        # 5x5 SE_2(3) estimate of the sender (copy)
    P: np.ndarray            # 9x9 covariance of the sender (copy)

    @property
    def delay(self):
        return self.t_arrival - self.t_send


@dataclass
class ChannelStats:
    sent: int = 0            # message copies created (one per directed edge)
    dropped: int = 0
    delivered: int = 0
    out_of_order: int = 0    # delivered with t_send older than an earlier delivery on the same link
    bytes_delivered: int = 0
    delays: list = field(default_factory=list)

    @property
    def drop_rate(self):
        return self.dropped / self.sent if self.sent else 0.0


def message_bytes(float_bytes=4, header_bytes=16):
    """Payload size: X_hat (R 9 + v 3 + p 3 = 15 floats) + upper triangle of P
    (45 floats) + header (sender, seq, t_send). About 256 B with float32."""
    return (15 + 45) * float_bytes + header_bytes


def radius_edges(positions, radius):
    """Undirected edges between drones closer than `radius` (like
    BaseAviary._getAdjacencyMatrix). Use for distance-limited communication."""
    positions = np.asarray(positions, float)
    n = len(positions)
    return [(i, j) for i in range(n) for j in range(i + 1, n)
            if np.linalg.norm(positions[i] - positions[j]) < radius]


class Network:
    """Broadcast network with fixed or time-varying topology, delay, jitter and drops.

    Parameters
    ----------
    num_drones : int
    edges : list of (i, j)
        Undirected edges; each broadcast is copied to both directions.
        Use `set_edges` to change the topology during a run.
    rate : float
        Broadcast rate per drone, Hz.
    delay : float
        Fixed delay tau_0, s.
    jitter : float
        Extra uniform delay in [0, jitter), s.
    p_drop : float
        Independent drop probability per message copy.
    fifo : bool
        If True, arrivals on each directed link are non-decreasing (no reordering).
    seed : int or numpy.random.Generator
    """

    def __init__(self, num_drones, edges=CYCLE_EDGES, rate=10.0, delay=0.0,
                 jitter=0.0, p_drop=0.0, fifo=False, seed=None):
        if rate <= 0:
            raise ValueError("rate must be > 0")
        if delay < 0 or jitter < 0 or not 0.0 <= p_drop <= 1.0:
            raise ValueError("need delay >= 0, jitter >= 0, 0 <= p_drop <= 1")
        self.num_drones = int(num_drones)
        self.period = 1.0 / float(rate)
        self.delay = float(delay)
        self.jitter = float(jitter)
        self.p_drop = float(p_drop)
        self.fifo = bool(fifo)
        self.rng = np.random.default_rng(seed)
        self.set_edges(edges)
        self.reset()

    # -- topology ---------------------------------------------------------------
    def set_edges(self, edges):
        """Replace the undirected edge set (messages already in flight are kept)."""
        nbrs = {i: set() for i in range(self.num_drones)}
        for i, j in edges:
            if i == j or not (0 <= i < self.num_drones and 0 <= j < self.num_drones):
                raise ValueError(f"invalid edge {(i, j)}")
            nbrs[i].add(j)
            nbrs[j].add(i)
        self._nbrs = {i: sorted(s) for i, s in nbrs.items()}

    def neighbours(self, i):
        return list(self._nbrs[i])

    # -- state ------------------------------------------------------------------
    def reset(self):
        self._queue = []                         # heap of (t_arrival, t_send, tie, msg)
        self._tie = itertools.count()
        self._seq = [0] * self.num_drones
        self._next_tx = [None] * self.num_drones
        self._last_arrival = {}                  # (j, i) -> last scheduled arrival (fifo)
        self._last_delivered_send = {}           # (j, i) -> latest t_send delivered
        self.stats = ChannelStats()

    def in_flight(self):
        return len(self._queue)

    # -- sending ----------------------------------------------------------------
    def send(self, sender, t, X_hat, P):
        """Broadcast one estimate from `sender` at time t to all its neighbours."""
        X_hat = np.array(X_hat, float, copy=True)
        P = np.array(P, float, copy=True)
        seq = self._seq[sender]
        self._seq[sender] += 1
        for receiver in self._nbrs[sender]:
            u_drop, u_jit = self.rng.random(2)   # always drawn: matched realizations
            self.stats.sent += 1
            if u_drop < self.p_drop:
                self.stats.dropped += 1
                continue
            t_arr = t + self.delay + self.jitter * u_jit
            link = (sender, receiver)
            if self.fifo:
                t_arr = max(t_arr, self._last_arrival.get(link, -np.inf))
                self._last_arrival[link] = t_arr
            msg = NeighbourMessage(sender, receiver, seq, t, t_arr, X_hat, P)
            heapq.heappush(self._queue, (t_arr, t, next(self._tie), msg))

    def broadcast_due(self, t, get_estimate):
        """Send from every drone whose broadcast period has elapsed by time t.

        get_estimate : callable j -> (X_hat_j, P_j), called only for drones that send.
        Broadcast times follow a fixed grid t0, t0 + period, ... (no drift); if
        `t` skips several periods, one message is sent (the current estimate).
        """
        for j in range(self.num_drones):
            if self._next_tx[j] is None:
                self._next_tx[j] = t
            if t + _EPS >= self._next_tx[j]:
                while self._next_tx[j] <= t + _EPS:
                    self._next_tx[j] += self.period
                X_hat, P = get_estimate(j)
                self.send(j, t, X_hat, P)

    # -- receiving --------------------------------------------------------------
    def deliver(self, t):
        """Pop all messages with t_arrival <= t, in arrival order (ties: older t_send first)."""
        out = []
        while self._queue and self._queue[0][0] <= t + _EPS:
            *_, msg = heapq.heappop(self._queue)
            link = (msg.sender, msg.receiver)
            last = self._last_delivered_send.get(link, -np.inf)
            if msg.t_send < last:
                self.stats.out_of_order += 1
            else:
                self._last_delivered_send[link] = msg.t_send
            self.stats.delivered += 1
            self.stats.bytes_delivered += message_bytes()
            self.stats.delays.append(msg.delay)
            out.append(msg)
        return out