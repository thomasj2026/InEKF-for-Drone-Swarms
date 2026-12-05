"""
Shared logic for the DInEKF and DEKF: propagation, GPS and CI neighbour updates, the delay strategies S1-S4,
the history buffer, messages and NEES. Subclasses supply only the geometry (`_transition`, `_retract`, `_error`,
`_gps_model`, `_relative_model`, `_transport_matrix`), so the two filters differ only in the error definition.
Each tick call propagate, store_relative, update_gps, broadcast, then on_neighbour_message (see synthetic.py).
"""

import time

import numpy as np
from scipy.stats import chi2

import lie
from buffer import HistoryBuffer, Event

STRATEGIES = ("ignore", "discard", "replay", "transport")   # S1, S2, S3, S4


def _sym(P):
    return 0.5 * (P + np.swapaxes(P, -1, -2))       # also symmetrizes a split-CI stack [P, P_ind]


def _total(P):
    """Total covariance of a plain 9x9 P or of a split-CI stack [P_total, P_independent]."""
    return P[0] if P.ndim == 3 else P


class DistributedFilter:
    """One drone's distributed filter, started from (X0, P0) in its own error coordinates, with IMU noise PSD
    `imu_psd`, optional `gps_cov`, and `rel_cov_fn(z)` for relative measurements. `strategy` selects the delay
    handling ('ignore', 'discard', 'replay', 'transport' = S1-S4) and `fusion` 'ci', 'split_ci' or 'naive';
    `horizon` must cover the largest delay plus jitter.

    With 'split_ci' the covariance is carried as a stack [P_total, P_independent] (self.P has shape (2, 9, 9);
    `cov` is always the 9x9 total). The independent part holds what is known not to be shared with any
    neighbour: the initial error, this drone's IMU process noise and its own GPS / relative-measurement noise.
    Everything received from neighbours goes into the dependent part P_total - P_independent, and only that
    part is inflated by CI. Propagation, the Joseph update and the S4 correction act on both layers alike.

    `gate_prob` (e.g. 0.999) enables chi-square innovation gating against thr = chi2.ppf(gate_prob, 3). An
    innovation with squared Mahalanobis distance d2 > thr is either down-weighted (`gate_mode='inflate'`, default:
    its noise is scaled by d2 / thr, which caps any single measurement's influence at the gate level) or skipped
    (`gate_mode='reject'`). Hard rejection locks the filter out when it is far from convergence (e.g. a 170 deg
    initial yaw error, where the linearized innovation covariance is far too small), so it is kept only as an
    ablation. The test uses the uninflated innovation covariance (H P H^T + neighbour + sensor noise), so CI
    inflation cannot hide an outlier, and applies on every path (live, S3 replay, S4 transport), since all go
    through `_gps_update` / `_fuse_neighbour`.
    """

    name = "base"

    def __init__(self, drone_id, X0, P0, dt, imu_psd, gps_cov=None, rel_cov_fn=None,
                 strategy="replay", max_age=0.1, horizon=0.6, fusion="ci",
                 ci_omega=None, ci_criterion="det", rel_tol=None, gravity=lie.GRAVITY, gate_prob=None,
                 gate_mode="inflate"):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if fusion not in ("ci", "split_ci", "naive"):
            raise ValueError("fusion must be 'ci', 'split_ci' or 'naive'")
        if ci_criterion not in ("det", "trace"):
            raise ValueError("ci_criterion must be 'det' or 'trace'")
        self.id = int(drone_id)
        self.X = np.array(X0, float)
        self.P = _sym(np.array(P0, float))
        if fusion == "split_ci":                     # initial errors are independent across drones
            self.P = np.stack([self.P, self.P])
        self.dt = float(dt)
        self.imu_psd = np.asarray(imu_psd, float)
        self.gps_cov = None if gps_cov is None else np.asarray(gps_cov, float)
        self.rel_cov_fn = rel_cov_fn
        self.strategy = strategy
        self.max_age = float(max_age)
        self.fusion = fusion
        self.ci_omega = ci_omega
        # 'det' is invariant to the choice of error coordinates (and so to the world origin for the
        # right-invariant DInEKF); 'trace' mixes rad^2 with m^2 and is kept only as an ablation
        self.ci_criterion = ci_criterion
        self.rel_tol = 0.5 * dt if rel_tol is None else float(rel_tol)
        self.g = np.asarray(gravity, float)
        self.t = None
        self.buffer = HistoryBuffer(dt, horizon)
        if gate_mode not in ("inflate", "reject"):
            raise ValueError("gate_mode must be 'inflate' or 'reject'")
        self.gate_prob = gate_prob if gate_prob else None
        self.gate_mode = gate_mode
        self._gate_thr = float(chi2.ppf(self.gate_prob, 3)) if self.gate_prob else None
        self.stats = {"msgs": 0, "fused": 0, "dropped_stale": 0, "dropped_nomeas": 0,
                      "gps": 0, "replay_steps": 0, "delayed": 0, "delay_cpu_s": 0.0,
                      "gated_gps": 0, "gated_neighbour": 0, "oosm_replays": 0,
                      # per delayed message handled by S3/S4: CPU seconds and IMU steps re-propagated
                      "delay_cpu_samples": [], "delay_step_samples": []}
        self._s4_latest = -np.inf                     # newest t_s whose S4 correction has been transported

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

    def _transport_fn(self, k0, t_s):
        """t_k -> transport matrix from t_s, for a correction created now at buffer entry k0.

        S4 corrections are applied lazily, possibly after t_s has left the buffer, so anything
        read from the buffer must be captured here. The default suits closed-form transports.
        """
        return lambda t_k: self._transport_matrix(t_s, t_k)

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
    @property
    def cov(self):
        """9x9 total covariance (also for split CI)."""
        return _total(self.P)

    @staticmethod
    def _kalman(P, H, r, S_extra):
        """Joseph-form update; returns (delta, P+). S_extra = everything but H P H^T.

        For a split-CI stack the gain comes from the total and both layers get the same Joseph update,
        so S_extra must be independent noise (true for GPS and for this drone's own sensor noise).
        """
        Pt = _total(P)
        S = H @ Pt @ H.T + S_extra
        K = np.linalg.solve(S, H @ Pt).T
        I_KH = np.eye(Pt.shape[0]) - K @ H
        return K @ r, _sym(I_KH @ P @ I_KH.T + K @ S_extra @ K.T)

    def _gate(self, r, S, kind):
        """Chi-square gate on innovation r with covariance S: the factor to scale the measurement noise by
        (1 = accept as is, d2 / thr = down-weight), or None to skip the update ('reject' mode).

        Counts every evaluation that trips the gate, so an event re-evaluated during S3 replay can be counted
        more than once.
        """
        if self._gate_thr is None:
            return 1.0
        d2 = float(r @ np.linalg.solve(S, r))
        if d2 <= self._gate_thr:
            return 1.0
        self.stats[f"gated_{kind}"] += 1
        return None if self.gate_mode == "reject" else d2 / self._gate_thr

    def _att_residual(self, X, R_meas):
        """Attitude innovation in this filter's own rotation-error coordinates (H = [I, 0, 0])."""
        raise NotImplementedError

    def _anchor_model(self, X, data):
        """Innovation and Jacobian of an anchor fix: position (3,) or position + attitude (12,, pose sensor)."""
        data = np.asarray(data, float)
        y_hat, H = self._gps_model(X)
        r = data[:3] - y_hat
        if data.size == 12:
            Ha = np.zeros((3, 9))
            Ha[:, 0:3] = np.eye(3)
            r = np.concatenate([r, self._att_residual(X, data[3:].reshape(3, 3))])
            H = np.vstack([H, Ha])
        return r, H

    def _gps_update(self, X, P, data):
        r, H = self._anchor_model(X, data)
        scale = self._gate(r, H @ _total(P) @ H.T + self.gps_cov, "gps")
        if scale is None:
            return X, P
        delta, P = self._kalman(P, H, r, scale * self.gps_cov)
        return self._retract(X, delta), P

    def _fuse_neighbour(self, X, P, msg, z):
        """Relative-measurement update using the neighbour estimate (X_j, P_j); only this drone is updated.
        CI inflates P_i by 1/w and P_j by 1/(1-w), with w minimizing det(P_i+) (or trace, `ci_criterion`) unless
        `ci_omega` is fixed;
        'naive' fusion skips the inflation.
        """
        y_hat, Hi, Hj = self._relative_model(X, msg.X_hat)
        Sigma = self.rel_cov_fn(y_hat)
        r = np.asarray(z) - y_hat
        Rj = Hj @ _total(np.asarray(msg.P)) @ Hj.T
        scale = self._gate(r, Hi @ _total(P) @ Hi.T + Rj + Sigma, "neighbour")
        if scale is None:
            return X, P
        Rj, Sigma = scale * Rj, scale * Sigma        # down-weight an implausible innovation (scale = 1 if not)
        if self.fusion == "naive":
            delta, P = self._kalman(P, Hi, r, Rj + Sigma)
            return self._retract(X, delta), P

        if self.fusion == "split_ci":
            # split CI: inflate only the dependent layers; this drone's independent layer and the sensor
            # noise are not inflated. The neighbour's whole estimate becomes dependent after fusion.
            P_ind, P_dep = P[1], P[0] - P[1]
            Pj = np.asarray(msg.P, float)
            Rj_ind, Rj_dep = scale * (Hj @ Pj[1] @ Hj.T), scale * (Hj @ (Pj[0] - Pj[1]) @ Hj.T)

            def post(w):
                P1 = P_dep / w + P_ind
                S_extra = Rj_dep / (1.0 - w) + Rj_ind + Sigma
                K = np.linalg.solve(Hi @ P1 @ Hi.T + S_extra, Hi @ P1).T
                I_KH = np.eye(P1.shape[0]) - K @ Hi
                tot = I_KH @ P1 @ I_KH.T + K @ S_extra @ K.T
                ind = I_KH @ P_ind @ I_KH.T + K @ Sigma @ K.T
                return K @ r, _sym(np.stack([tot, ind]))
        else:
            def post(w):
                return self._kalman(P / w, Hi, r, Rj / (1.0 - w) + Sigma)

        def cost(w):
            Pw = _total(post(w)[1])
            return np.linalg.slogdet(Pw)[1] if self.ci_criterion == "det" else np.trace(Pw)

        if self.ci_omega is not None:
            w = float(self.ci_omega)
        else:                                    # golden-section search on the CI cost
            a, b = 0.02, 0.98
            gr = 0.5 * (np.sqrt(5.0) - 1.0)
            c, d = b - gr * (b - a), a + gr * (b - a)
            fc, fd = cost(c), cost(d)
            for _ in range(20):                  # interval shrinks to ~1e-4
                if fc < fd:
                    b, d, fd = d, c, fc
                    c = b - gr * (b - a)
                    fc = cost(c)
                else:
                    a, c, fc = c, d, fd
                    d = a + gr * (b - a)
                    fd = cost(d)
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
        ev = Event("gps", fix.t, fix.data() if hasattr(fix, "data") else np.asarray(fix.pos, float),
                   t_received=t_now)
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

        steps0 = self.stats["replay_steps"]
        t0 = time.perf_counter()
        if self.strategy == "replay":                         # S3
            out = self.buffer.insert_and_replay(ev, self._replay_propagate, self._apply_event)
        elif ev.t_meas < self._s4_latest - 1e-9:              # S4, out-of-sequence: replay instead
            # transporting a correction older than one already transported would subtract the newer
            # covariance reduction twice (P loses definiteness), so out-of-order messages are replayed
            out = self.buffer.insert_and_replay(ev, self._replay_propagate, self._apply_event)
            self.stats["oosm_replays"] += 1
        else:                                                 # S4
            out = self._transport(ev)
            if out is not None:
                self._s4_latest = ev.t_meas
        cpu = time.perf_counter() - t0
        self.stats["delay_cpu_s"] += cpu
        self.stats["delay_cpu_samples"].append(cpu)
        self.stats["delay_step_samples"].append(self.stats["replay_steps"] - steps0)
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
        transport = self._transport_fn(k0, e0.t)

        def correct(X, P, t_k):
            Phi = transport(t_k)
            return self._retract(X, Phi @ delta), _sym(P - Phi @ dP @ Phi.T)

        return self.buffer.apply_correction(ev, X0p, P0p, correct)

    # -- Metrics --
    def error(self, X_true):
        """Error of the truth relative to the estimate, in this filter's coordinates."""
        return self._error(self.X, X_true)

    def nees(self, X_true, block=slice(0, 9)):
        e = self.error(X_true)[block]
        return float(e @ np.linalg.solve(self.cov[block, block], e))

    def _att_cov_world(self):
        """3x3 covariance of the world-frame attitude error phi, R = Exp(phi) R_hat."""
        raise NotImplementedError

    def yaw_error_std(self, R_true):
        """(signed world-frame yaw error [rad], the filter's own 1-sigma for it [rad]).

        Both use phi = Log(R R_hat^T), so the two filters are compared in the same coordinates.
        """
        phi = lie.so3_log(R_true @ self.X[:3, :3].T)
        return float(phi[2]), float(np.sqrt(self._att_cov_world()[2, 2]))

    def state_vector20(self, last_rpm=None):
        from scipy.spatial.transform import Rotation
        R, v, p = lie.unpack(self.X)
        rot = Rotation.from_matrix(R)
        s = np.zeros(20)
        s[0:3], s[3:7], s[7:10], s[10:13] = p, rot.as_quat(), rot.as_euler("xyz"), v
        if last_rpm is not None:
            s[16:20] = last_rpm
        return s
