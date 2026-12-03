"""
Per-drone history buffer for delayed fusion (S3 replay and S4 transport).

Stores one entry per IMU tick over a fixed horizon (IMU sample, prior/posterior
state, applied updates, optional transition F) plus the drone's own relative
measurements, so a delayed neighbour estimate stamped t_s can be fused against
the state and z_ij at t_s. The buffer is passive: the filter supplies the math
through callables, so the same buffer serves both the DInEKF and the DEKF.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

import numpy as np


@dataclass
class Event:
    """One measurement update applied at a buffer tick."""
    kind: str               # 'gps', 'neighbour', 'mag', ...
    t_meas: float           # time the information is valid at
    data: Any               # whatever update_fn needs (measurement, message, ...)
    t_received: float = 0.0  # when it actually reached the filter (diagnostics)


@dataclass
class Entry:
    t: float
    imu: Any
    X_prior: np.ndarray
    P_prior: np.ndarray
    X_post: np.ndarray
    P_post: np.ndarray
    F: Optional[np.ndarray] = None
    events: List[Event] = field(default_factory=list)
    applied: int = 0          # number of S4 corrections already applied (global count)


class HistoryBuffer:

    def __init__(self, dt, horizon):
        self.dt = float(dt)
        self.capacity = int(np.ceil(horizon / self.dt)) + 1
        self._entries = deque(maxlen=self.capacity)
        self._first_tick = None
        self._relative = {}          # neighbour j -> deque of (t, measurement)
        self._corr = []              # pending S4 corrections: (t_s, correct_fn)
        self._corr_base = 0          # global index of self._corr[0]
        self._pushes = 0

    # -- book keeping --
    def _tick(self, t):
        return int(round(t / self.dt))

    def __len__(self):
        return len(self._entries)

    @property
    def oldest_t(self):
        return self._entries[0].t if self._entries else None

    @property
    def latest(self):
        return self[len(self._entries) - 1] if self._entries else None

    def _materialize(self, e):
        end = self._corr_base + len(self._corr)
        for g in range(e.applied, end):
            t_s, fn = self._corr[g - self._corr_base]
            if e.t > t_s + 1e-12:
                e.X_prior, e.P_prior = fn(e.X_prior, e.P_prior, e.t)
                e.X_post, e.P_post = fn(e.X_post, e.P_post, e.t)
        e.applied = end
        return e

    def _prune_corrections(self):
        if not self._corr or not self._entries:
            return
        lo = min(e.applied for e in self._entries)
        drop = lo - self._corr_base
        if drop > 0:
            del self._corr[:drop]
            self._corr_base = lo

    def index_of(self, t, tol=None):
        if not self._entries:
            return None
        tol = 0.5 * self.dt if tol is None else tol
        k = self._tick(t) - self._first_tick
        if not 0 <= k < len(self._entries):
            return None
        if abs(self._entries[k].t - t) > tol + 1e-12:
            return None
        return k

    def get(self, t, tol=None):
        k = self.index_of(t, tol)
        return None if k is None else self[k]

    def __getitem__(self, k):
        return self._materialize(self._entries[k])

    # -- recording during normal operation --
    def push(self, t, imu, X, P, F=None):
        """Record the state right after propagating to tick t (the prior at t)."""
        tick = self._tick(t)
        if self._entries:
            expected = self._first_tick + len(self._entries)
            if tick != expected:
                raise ValueError(f"non-consecutive tick: got {tick}, expected {expected}")
        else:
            self._first_tick = tick
        if len(self._entries) == self.capacity:          # deque will drop the oldest
            self._first_tick += 1
        X, P = np.array(X, copy=True), np.array(P, copy=True)
        self._entries.append(Entry(t, imu, X, P, X.copy(), P.copy(),
                                   None if F is None else np.array(F, copy=True),
                                   applied=self._corr_base + len(self._corr)))
        self._trim_relative()
        self._pushes += 1
        if self._pushes % 64 == 0:
            self._prune_corrections()

    def record_update(self, event, X_post, P_post):
        """Record an update applied at the latest tick and the resulting posterior."""
        e = self.latest
        e.events.append(event)
        e.X_post, e.P_post = np.array(X_post, copy=True), np.array(P_post, copy=True)

    # -- relative measurements (drone i's own z_ij) --
    def store_relative(self, j, t, meas):
        self._relative.setdefault(j, deque()).append((t, meas))

    def find_relative(self, j, t, tol):
        """Measurement of neighbour j closest to time t within tol, else None."""
        best, best_dt = None, tol + 1e-12
        for tm, m in self._relative.get(j, ()):
            if abs(tm - t) <= best_dt:
                best, best_dt = m, abs(tm - t)
        return best

    def latest_relative(self, j):
        q = self._relative.get(j)
        return q[-1][1] if q else None

    def _trim_relative(self):
        if self.oldest_t is None:
            return
        for q in self._relative.values():
            while q and q[0][0] < self.oldest_t - 1e-12:
                q.popleft()

    # -- queries used by the delay strategies --
    def events_between(self, t_start, t_end):
        """Events applied strictly after t_start and up to t_end (intermediate updates)."""
        return [ev for e in self._entries if t_start + 1e-12 < e.t <= t_end + 1e-12
                for ev in e.events]

    def cumulative_transitions(self, k_from):
        """{tick: F_k ... F_{k_from+1}} for every stored entry after k_from (DEKF S4).

        Computed when a correction is created: a lazily applied correction may run after
        the entry at k_from has left the horizon, when the stored F are no longer available.
        """
        out, M = {}, None
        for k in range(k_from + 1, len(self._entries)):
            e = self._entries[k]
            if e.F is None:
                raise ValueError(f"no stored F at entry {k}")
            M = e.F if M is None else e.F @ M
            out[self._tick(e.t)] = M
        return out

    def transition_product(self, k_from, k_to=None):
        """Product F_{k_to} ... F_{k_from+1} of stored transitions (k_to defaults to latest)."""
        n = len(self._entries) if k_to is None else k_to + 1
        M = None
        for k in range(k_from + 1, n):
            F = self._entries[k].F
            if F is None:
                raise ValueError(f"no stored F at entry {k}")
            M = F if M is None else F @ M
        if M is None:
            dim = self._entries[k_from].P_prior.shape[-1]
            M = np.eye(dim)
        return M

    # -- S3: buffer-and-replay --
    def insert_and_replay(self, event, propagate_fn: Callable, update_fn: Callable):
        """S3: insert a delayed event at its own tick, then re-propagate and re-apply every later update."""
        k0 = self.index_of(event.t_meas)
        if k0 is None:
            return None
        for k in range(k0, len(self._entries)):   # bring the history up to date
            self[k]
        e = self._entries[k0]
        e.events.append(event)
        X, P = e.X_prior.copy(), e.P_prior.copy()
        for ev in e.events:
            X, P = update_fn(X, P, ev)
        e.X_post, e.P_post = X.copy(), P.copy()
        for k in range(k0 + 1, len(self._entries)):
            e = self._entries[k]
            X, P, F = propagate_fn(X, P, e.imu, self.dt)
            e.X_prior, e.P_prior, e.F = X.copy(), P.copy(), F
            for ev in e.events:
                X, P = update_fn(X, P, ev)
            e.X_post, e.P_post = X.copy(), P.copy()
        return X, P

    # -- S4: transport a past correction through the history --
    def apply_correction(self, event, X0_post, P0_post, correct_fn: Callable):
        """S4: record the posterior (X0_post, P0_post) at the event's tick and transport it forward."""
        k0 = self.index_of(event.t_meas)
        if k0 is None:
            return None
        e = self[k0]
        e.events.append(event)
        e.X_post, e.P_post = np.array(X0_post, copy=True), np.array(P0_post, copy=True)
        self._corr.append((e.t, correct_fn))
        e.applied = self._corr_base + len(self._corr)
        last = self.latest                        # materializes the newest entry only
        return last.X_post.copy(), last.P_post.copy()

    def overwrite_latest(self, X, P):
        """Set the latest posterior (used after S4 transport or an S1 update)."""
        e = self.latest
        e.X_post, e.P_post = np.array(X, copy=True), np.array(P, copy=True)
