"""Per-drone history buffer for delayed fusion (strategies S3 replay and S4 transport).

Why it exists
-------------
A neighbour's estimate (X_hat_j, P_j) stamped t_s arrives at t = t_s + tau, but
drone i's filter is already at t. To use it correctly, the filter needs to
know what IT looked like at t_s, and what happened between t_s and t:

  * S3 buffer-and-replay: restore the state at t_s, apply the delayed update,
    then re-run every stored IMU step and every stored update up to t.
  * S4 invariant transport: compute the correction at t_s from the stored
    state at t_s, then carry it to t with Phi(t - t_s), with no replay. For the
    DEKF variant, use the product of the stored (estimate-dependent) F_k.
  * Both need drone i's own relative measurement z_ij taken at t_s, because
    that measurement is what pairs with the neighbour's estimate.

What it stores (one Entry per IMU tick, for the last `horizon` seconds)
------------------------------------------------------------------------
    t          tick time
    imu        IMU sample that propagated the state from the previous tick to t
    F          optional transition matrix used for that step (DEKF S4)
    X_prior,
    P_prior    state right after propagation to t (before any update at t)
    events     updates applied at t, in order (GPS, neighbour fusion, ...)
    X_post,
    P_post     state after all events at t

plus a separate store of the drone's own relative measurements, keyed by
neighbour and time.

The buffer is passive: it records and replays, and the filter supplies the
math through two callables (`propagate_fn`, `update_fn`). So the same buffer
serves the DInEKF and the DEKF.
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


class HistoryBuffer:
    """Fixed-horizon history of a single drone's filter, one entry per IMU tick.

    Parameters
    ----------
    dt : float
        IMU / filter tick period (s).
    horizon : float
        How far back the buffer reaches (s). Delayed information older than
        this cannot be replayed (S2/S3/S4 then treat it as too stale). Choose
        it at least as large as the largest delay plus jitter in the sweep.
    """

    def __init__(self, dt, horizon):
        self.dt = float(dt)
        self.capacity = int(np.ceil(horizon / self.dt)) + 1
        self._entries = deque(maxlen=self.capacity)
        self._first_tick = None
        self._relative = {}          # neighbour j -> deque of (t, measurement)

    # -- basic bookkeeping --------------------------------------------------------
    def _tick(self, t):
        return int(round(t / self.dt))

    def __len__(self):
        return len(self._entries)

    @property
    def oldest_t(self):
        return self._entries[0].t if self._entries else None

    @property
    def latest(self):
        return self._entries[-1] if self._entries else None

    def index_of(self, t, tol=None):
        """Index of the entry at time t (nearest tick within tol), or None if outside."""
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
        return None if k is None else self._entries[k]

    def __getitem__(self, k):
        return self._entries[k]

    # -- recording during normal operation ---------------------------------------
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
                                   None if F is None else np.array(F, copy=True)))
        self._trim_relative()

    def record_update(self, event, X_post, P_post):
        """Record an update applied at the latest tick and the resulting posterior."""
        e = self._entries[-1]
        e.events.append(event)
        e.X_post, e.P_post = np.array(X_post, copy=True), np.array(P_post, copy=True)

    # -- relative measurements (drone i's own z_ij) -------------------------------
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

    # -- queries used by the delay strategies ------------------------------------
    def events_between(self, t_start, t_end):
        """Events applied strictly after t_start and up to t_end (intermediate updates)."""
        return [ev for e in self._entries if t_start + 1e-12 < e.t <= t_end + 1e-12
                for ev in e.events]

    def transition_product(self, k_from):
        """F_{n} ... F_{k_from+1}: stored transitions from entry k_from to the latest.

        For the DEKF S4 variant (D-GVIO style). Requires F to have been stored
        at every step after k_from.
        """
        n = len(self._entries)
        M = None
        for k in range(k_from + 1, n):
            F = self._entries[k].F
            if F is None:
                raise ValueError(f"no stored F at entry {k}")
            M = F if M is None else F @ M
        return M

    # -- S3: buffer-and-replay ----------------------------------------------------
    def insert_and_replay(self, event, propagate_fn: Callable, update_fn: Callable):
        """Insert a delayed event at its own time and replay up to the present.

        propagate_fn(X, P, imu, dt) -> (X, P, F_or_None)
        update_fn(X, P, event)      -> (X, P)

        Steps: start from X_prior at the event's tick, re-apply that tick's
        events with the delayed one appended, then for every later tick
        re-propagate with its stored IMU sample and re-apply its events. Every
        entry is rewritten, so later delayed messages replay from the
        corrected history.

        Returns (X, P) at the latest tick, or None if the event is older than
        the buffer horizon.
        """
        k0 = self.index_of(event.t_meas)
        if k0 is None:
            return None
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

    # -- S4: transport a past correction through the history ---------------------
    def apply_correction(self, event, X0_post, P0_post, correct_fn: Callable):
        """Record a delayed update computed at the event's tick and carry it forward.

        X0_post, P0_post : posterior at t_meas after the delayed update
                           (computed by the filter from self.get(t_meas)).
        correct_fn(X, P, k) -> (X, P)
            Applies the transported correction to a stored state at entry k,
            e.g. for the DInEKF:
                X <- Exp(Phi(t_k - t_s) delta) X,
                P <- P - Phi (P(t_s) - P+(t_s)) Phi^T.

        Every later entry (prior and posterior) is corrected, not just the
        latest. Otherwise a second delayed message would be fused against a
        stale, uncorrected state and re-apply part of the same correction.
        No re-propagation and no re-application of updates happen, which is
        what makes S4 cheap. Do not mix S3 and S4 in one run.

        Returns (X, P) at the latest tick, or None if outside the horizon.
        """
        k0 = self.index_of(event.t_meas)
        if k0 is None:
            return None
        e = self._entries[k0]
        e.events.append(event)
        e.X_post, e.P_post = np.array(X0_post, copy=True), np.array(P0_post, copy=True)
        for k in range(k0 + 1, len(self._entries)):
            e = self._entries[k]
            e.X_prior, e.P_prior = correct_fn(e.X_prior, e.P_prior, k)
            e.X_post, e.P_post = correct_fn(e.X_post, e.P_post, k)
        return self._entries[-1].X_post.copy(), self._entries[-1].P_post.copy()

    def overwrite_latest(self, X, P):
        """Set the latest posterior (used after S4 transport or an S1 update)."""
        e = self._entries[-1]
        e.X_post, e.P_post = np.array(X, copy=True), np.array(P, copy=True)