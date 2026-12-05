"""
Delayed, lossy broadcast channel for neighbour estimates (X_hat_j, P_j): each message copy is
dropped with probability p_drop or delivered after delay + jitter * (U[0, 1) - 1/2), optionally in FIFO order:
the latency is uniform on [delay - jitter/2, delay + jitter/2), so its mean is `delay` whatever the jitter
(requires jitter <= 2 * delay).
With latency="lognormal" the latency is instead delay * exp(sigma * Z - sigma^2 / 2), Z ~ N(0, 1): mean `delay`,
right-skewed with a heavy tail (most messages early, a few very late, as on a congested or retransmitting radio link),
and unbounded, so some messages can outlive the receivers' history buffer. sigma = 0 gives a constant delay. Z is
the normal quantile of the same uniform draw the jitter uses, so realizations stay matched across sigma.
Random draws happen in a fixed order per copy, so for one seed the dropped set and jitter are identical
across settings (matched Monte Carlo realizations). Payloads are copied on send; clocks are assumed synchronized.
"""

from dataclasses import dataclass, field
import heapq
import itertools
from statistics import NormalDist

import numpy as np

# Undirected communication edges for the 4-drone diamond (0-indexed cycle
# 0-1-2-3-0; drone 0 is the GPS anchor). Matches sensors.CYCLE_PAIRS.
CYCLE_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0)]

# Communication (and relative-sensing) graphs over the same 4-drone diamond, drone 0 = GPS anchor. In the diamond
# 0-1, 1-2, 2-3 and 3-0 are the 0.71 m sides and 0-2, 1-3 the 1 m diagonals, all within sensor range.
TOPOLOGIES = {
    "chain": [(0, 1), (1, 2), (2, 3)],                          # path: drone 3 is three hops from the anchor
    "ring": CYCLE_EDGES,                                        # the default: two paths to every follower
    "star": [(0, 1), (0, 2), (0, 3)],                           # every follower talks to the anchor only
    "complete": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
}


def directed_pairs(edges):
    """Ordered (observer, target) sensing pairs for an undirected edge list: both drones measure each other."""
    return [p for i, j in edges for p in ((i, j), (j, i))]


def hops_from(edges, n, root=0):
    """Hop distance of every node from `root` (breadth-first)."""
    nbrs = {i: [b for a, b in edges if a == i] + [a for a, b in edges if b == i] for i in range(n)}
    hops, queue = {root: 0}, [root]
    for i in queue:                                             # the list grows while it is walked: BFS order
        for j in nbrs[i]:
            if j not in hops:
                hops[j] = hops[i] + 1
                queue.append(j)
    return [hops.get(i) for i in range(n)]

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
    return (15 + 45) * float_bytes + header_bytes


def radius_edges(positions, radius):
    positions = np.asarray(positions, float)
    n = len(positions)
    return [(i, j) for i in range(n) for j in range(i + 1, n)
            if np.linalg.norm(positions[i] - positions[j]) < radius]


class Network:

    def __init__(self, num_drones, edges=CYCLE_EDGES, rate=10.0, delay=0.0,
                 jitter=0.0, p_drop=0.0, fifo=False, seed=None, latency="uniform", latency_sigma=0.0):
        if rate <= 0:
            raise ValueError("rate must be > 0")
        if delay < 0 or jitter < 0 or not 0.0 <= p_drop <= 1.0:
            raise ValueError("need delay >= 0, jitter >= 0, 0 <= p_drop <= 1")
        if jitter > 2.0 * delay + _EPS:
            raise ValueError("jitter is symmetric about the delay: need jitter <= 2 * delay")
        if latency not in ("uniform", "lognormal"):
            raise ValueError(f"unknown latency model {latency!r}")
        if latency == "lognormal" and (jitter > 0 or latency_sigma < 0):
            raise ValueError("lognormal latency: set latency_sigma >= 0 and leave jitter at 0")
        self.latency = latency
        self.latency_sigma = float(latency_sigma)
        self.num_drones = int(num_drones)
        self.period = 1.0 / float(rate)
        self.delay = float(delay)
        self.jitter = float(jitter)
        self.p_drop = float(p_drop)
        self.fifo = bool(fifo)
        self.outage = None                       # (t0, t1): every message sent in [t0, t1) is lost
        self.rng = np.random.default_rng(seed)
        self.set_edges(edges)
        self.reset()

    # -- topology --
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

    # -- state --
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

    # -- sending --
    def send(self, sender, t, X_hat, P):
        """Broadcast one estimate from `sender` at time t to all its neighbours."""
        X_hat = np.array(X_hat, float, copy=True)
        P = np.array(P, float, copy=True)
        seq = self._seq[sender]
        self._seq[sender] += 1
        for receiver in self._nbrs[sender]:
            u_drop, u_jit = self.rng.random(2)   # always drawn: matched realizations
            self.stats.sent += 1
            blackout = self.outage is not None and self.outage[0] <= t < self.outage[1]
            if u_drop < self.p_drop or blackout:          # draws above are kept: matched realizations
                self.stats.dropped += 1
                continue
            if self.latency == "lognormal":
                z = NormalDist().inv_cdf(min(max(u_jit, 1e-12), 1 - 1e-12))
                s = self.latency_sigma
                t_arr = t + self.delay * np.exp(s * z - 0.5 * s * s)
            else:
                t_arr = t + self.delay + self.jitter * (u_jit - 0.5)
            link = (sender, receiver)
            if self.fifo:
                t_arr = max(t_arr, self._last_arrival.get(link, -np.inf))
                self._last_arrival[link] = t_arr
            msg = NeighbourMessage(sender, receiver, seq, t, t_arr, X_hat, P)
            heapq.heappush(self._queue, (t_arr, t, next(self._tie), msg))

    def broadcast_due(self, t, get_estimate):
        for j in range(self.num_drones):
            if self._next_tx[j] is None:
                self._next_tx[j] = t
            if t + _EPS >= self._next_tx[j]:
                while self._next_tx[j] <= t + _EPS:
                    self._next_tx[j] += self.period
                X_hat, P = get_estimate(j)
                self.send(j, t, X_hat, P)

    # -- receiving --
    def deliver(self, t):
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