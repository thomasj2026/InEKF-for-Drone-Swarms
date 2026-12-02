"""
Shared logic for the DInEKF and DEKF: propagation, GPS and CI neighbour updates, the delay strategies S1-S4,
the history buffer, messages and NEES. Subclasses supply only the geometry (`_transition`, `_retract`, `_error`,
`_gps_model`, `_relative_model`, `_transport_matrix`), so the two filters differ only in the error definition.
Each tick call propagate, store_relative, update_gps, broadcast, then on_neighbour_message (see synthetic.py).
"""

import time

import numpy as np

import lie
from buffer import HistoryBuffer, Event

STRATEGIES = ("ignore", "discard", "replay", "transport")   # S1, S2, S3, S4


def _sym(P):
    return 0.5 * (P + P.T)


class DistributedFilter:
    """One drone's distributed filter, started from (X0, P0) in its own error coordinates, with IMU noise PSD
    `imu_psd`, optional `gps_cov`, and `rel_cov_fn(z)` for relative measurements. `strategy` selects the delay
    handling ('ignore', 'discard', 'replay', 'transport' = S1-S4) and `fusion` 'ci' or 'naive'; `horizon` must
    cover the largest delay plus jitter.
    """

    name = "base"

    def __init__(self, drone_id, X0, P0, dt, imu_psd, gps_cov=None, rel_cov_fn=None,
                 strategy="replay", max_age=0.1, horizon=0.6, fusion="ci",
                 ci_omega=None, rel_tol=None, gravity=lie.GRAVITY):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if fusion not in ("ci", "naive"):
            raise ValueError("fusion must be 'ci' or 'naive'")
        self.id = int(drone_id)
        self.X = np.array(X0, float)
        self.P = _sym(np.array(P0, float))
        self.dt = float(dt)
        self.imu_psd = np.asarray(imu_psd, float)
        self.gps_cov = None if gps_cov is None else np.asarray(gps_cov, float)
        self.rel_cov_fn = rel_cov_fn
        self.strategy = strategy
        self.max_age = float(max_age)
        self.fusion = fusion
        self.ci_omega = ci_omega
        self.rel_tol = 0.5 * dt if rel_tol is None else float(rel_tol)
        self.g = np.asarray(gravity, float)
        self.t = None
        self.buffer = HistoryBuffer(dt, horizon)
        self.stats = {"msgs": 0, "fused": 0, "dropped_stale": 0, "dropped_nomeas": 0,
                      "gps": 0, "replay_steps": 0, "delayed": 0, "delay_cpu_s": 0.0}

    # -- Geometry --
    def _transition(self, X, gyro, accel, dt):
        raise NotImplementedError

    def _retract(self, X, delta):
        raise NotImplementedError

    def _error(self, X_hat, X):
        raise NotImplementedError

    def _gps_model(self, X):
        raise NotImplementedError

    def _relative_model(self, Xi, Xj):
        raise NotImplementedError

    def _transport_matrix(self, t_s, t_k):
        raise NotImplementedError

    def _delta(self, X_new, X_old):
        """Correction delta with X_new = retract(X_old, delta)."""
        return self._error(X_old, X_new)

    # -- Propagation --
    def _propagate(self, X, P, imu, dt):
        F, Qd = self._transition(X, imu.gyro, imu.accel, dt)
        X = lie.propagate(X, imu.gyro, imu.accel, dt, self.g)
        return X, _sym(F @ P @ F.T + Qd), F

    def initialize(self, t):
        """Record the initial state at time t (call once before the first propagate)."""
        self.t = float(t)
        self.buffer.push(self.t, None, self.X, self.P)

    def propagate(self, imu, t):
        """Propagate with the IMU sample covering [t - dt, t]."""
        if self.t is None:
            raise RuntimeError("call initialize(t0) first")
        self.X, self.P, F = self._propagate(self.X, self.P, imu, self.dt)
        self.t = float(t)
        self.buffer.push(self.t, imu, self.X, self.P, F=F)

    # -- Updates --
    @staticmethod
    def _kalman(P, H, r, S_extra):
        """Joseph-form update; returns (delta, P+). S_extra = everything but H P H^T."""
        S = H @ P @ H.T + S_extra
        K = np.linalg.solve(S, H @ P).T
        I_KH = np.eye(P.shape[0]) - K @ H
        return K @ r, _sym(I_KH @ P @ I_KH.T + K @ S_extra @ K.T)

    def _gps_update(self, X, P, pos):
        y_hat, H = self._gps_model(X)
        delta, P = self._kalman(P, H, np.asarray(pos) - y_hat, self.gps_cov)
        return self._retract(X, delta), P

    def _fuse_neighbour(self, X, P, msg, z):
        """Relative-measurement update using the neighbour estimate (X_j, P_j); only this drone is updated.
        CI inflates P_i by 1/w and P_j by 1/(1-w), with w minimizing trace(P_i+) unless `ci_omega` is fixed;
        'naive' fusion skips the inflation.
        """
        y_hat, Hi, Hj = self._relative_model(X, msg.X_hat)
        Sigma = self.rel_cov_fn(y_hat)
        r = np.asarray(z) - y_hat
        Rj = Hj @ msg.P @ Hj.T
        if self.fusion == "naive":
            delta, P = self._kalman(P, Hi, r, Rj + Sigma)
            return self._retract(X, delta), P

        def post(w):
            return self._kalman(P / w, Hi, r, Rj / (1.0 - w) + Sigma)

        if self.ci_omega is not None:
            w = float(self.ci_omega)
        else:                                    # golden-section search on trace(P+)
            a, b = 0.02, 0.98
            gr = 0.5 * (np.sqrt(5.0) - 1.0)
            c, d = b - gr * (b - a), a + gr * (b - a)
            fc, fd = np.trace(post(c)[1]), np.trace(post(d)[1])
            for _ in range(20):                  # interval shrinks to ~1e-4
                if fc < fd:
                    b, d, fd = d, c, fc
                    c = b - gr * (b - a)
                    fc = np.trace(post(c)[1])
                else:
                    a, c, fc = c, d, fd
                    d = a + gr * (b - a)
                    fd = np.trace(post(d)[1])
            w = 0.5 * (a + b)
        delta, P = post(w)
        return self._retract(X, delta), P

    def _apply_event(self, X, P, ev):
        """update_fn for buffer replay: re-apply a stored event."""
        if ev.kind == "gps":
            return self._gps_update(X, P, ev.data)
        if ev.kind == "neighbour":
            msg, z = ev.data
            return self._fuse_neighbour(X, P, msg, z)
        raise ValueError(f"unknown event kind {ev.kind}")

    def _replay_propagate(self, X, P, imu, dt):
        self.stats["replay_steps"] += 1
        return self._propagate(X, P, imu, dt)

    # -- GPS (anchor) --
    def update_gps(self, fix, t_now):
        """Apply a GPS fix. Delayed fixes (fix.t < t_now) are always replayed (S3),
        identically for both filters, as specified in the README."""
        if self.gps_cov is None:
            return
        self.stats["gps"] += 1
        ev = Event("gps", fix.t, np.asarray(fix.pos, float), t_received=t_now)
        if abs(fix.t - t_now) <= 0.5 * self.dt:
            self.X, self.P = self._gps_update(self.X, self.P, ev.data)
            self.buffer.record_update(ev, self.X, self.P)
            return
        out = self.buffer.insert_and_replay(ev, self._replay_propagate, self._apply_event)
        if out is not None:
            self.X, self.P = out

    # -- Relative / Neighbours --
    def store_relative(self, meas):
        """Store this drone's own relative measurement of neighbour meas.j."""
        if meas.i != self.id:
            raise ValueError("measurement belongs to another drone")
        self.buffer.store_relative(meas.j, meas.t, meas.z)

    def message(self):
        """(X_hat, P) to broadcast (comms.Network copies it)."""
        return self.X, self.P

    def on_neighbour_message(self, msg, t_now):
        """Fuse a (possibly delayed) neighbour estimate with the chosen strategy."""
        self.stats["msgs"] += 1
        age = t_now - msg.t_send
        on_time = age <= 0.5 * self.dt

        if self.strategy in ("ignore", "discard") or on_time:
            if self.strategy == "discard" and age > self.max_age:
                self.stats["dropped_stale"] += 1
                return
            z = self.buffer.latest_relative(msg.sender)       # S1: newest z, stale X_j
            if z is None:
                self.stats["dropped_nomeas"] += 1
                return
            self.X, self.P = self._fuse_neighbour(self.X, self.P, msg, z)
            self.buffer.record_update(Event("neighbour", t_now, (msg, z), t_now),
                                      self.X, self.P)
            self.stats["fused"] += 1
            return

        z = self.buffer.find_relative(msg.sender, msg.t_send, self.rel_tol)
        if z is None:                                         # no z at t_s, or too old
            self.stats["dropped_nomeas"] += 1
            return
        ev = Event("neighbour", msg.t_send, (msg, z), t_received=t_now)

        t0 = time.perf_counter()
        if self.strategy == "replay":                         # S3
            out = self.buffer.insert_and_replay(ev, self._replay_propagate, self._apply_event)
        else:                                                 # S4
            out = self._transport(ev)
        self.stats["delay_cpu_s"] += time.perf_counter() - t0
        self.stats["delayed"] += 1
        if out is None:
            self.stats["dropped_stale"] += 1
            return
        self.X, self.P = out
        self.stats["fused"] += 1

    def _transport(self, ev):
        """S4: compute the update at t_s from the stored state, then carry it forward."""
        k0 = self.buffer.index_of(ev.t_meas)
        if k0 is None:
            return None
        e0 = self.buffer[k0]
        X0p, P0p = self._apply_event(e0.X_post, e0.P_post, ev)
        delta = self._delta(X0p, e0.X_post)
        dP = e0.P_post - P0p
        t_s = e0.t

        def correct(X, P, t_k):
            Phi = self._transport_matrix(t_s, t_k)
            return self._retract(X, Phi @ delta), _sym(P - Phi @ dP @ Phi.T)

        return self.buffer.apply_correction(ev, X0p, P0p, correct)

    # -- Metrics --
    def error(self, X_true):
        """Error of the truth relative to the estimate, in this filter's coordinates."""
        return self._error(self.X, X_true)

    def nees(self, X_true, block=slice(0, 9)):
        e = self.error(X_true)[block]
        return float(e @ np.linalg.solve(self.P[block, block], e))

    def state_vector20(self, last_rpm=None):
        from scipy.spatial.transform import Rotation
        R, v, p = lie.unpack(self.X)
        rot = Rotation.from_matrix(R)
        s = np.zeros(20)
        s[0:3], s[3:7], s[7:10], s[10:13] = p, rot.as_quat(), rot.as_euler("xyz"), v
        if last_rpm is not None:
            s[16:20] = last_rpm
        return s
