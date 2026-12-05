"""
Centralized consistency baseline: one filter over all drones' states with a joint (9N x 9N) covariance,
so every relative measurement is fused with its exact cross-correlations (no CI, no double counting).
The per-drone geometry (transition, retraction, error, GPS and relative Jacobians) is borrowed from the
DInEKF or DEKF instances passed in, so a centralized DInEKF and a centralized DEKF again differ only in the
error definition. There is no communication: measurements are processed when they are taken, so delay
strategies do not apply (use it with gps_delay = 0).
"""

import numpy as np

import lie
from .base import DistributedFilter, _sym


class CentralizedFilter:
    """Joint filter over `drones` (DistributedFilter instances supplying geometry and initial X, P).

    After `sync()` each drone object holds its own X and its 9x9 marginal of the joint P, so the per-drone
    metrics (`nees`, `yaw_error_std`, `error`) work unchanged.
    """

    def __init__(self, drones):
        self.drones = list(drones)
        self.n = len(self.drones)
        self.X = [np.array(d.X, float) for d in self.drones]
        self.P = np.zeros((9 * self.n, 9 * self.n))
        for i, d in enumerate(self.drones):
            self.P[self._b(i), self._b(i)] = d.cov             # independent initial errors
        self.dt = self.drones[0].dt
        self.g = self.drones[0].g

    @staticmethod
    def _b(i):
        return slice(9 * i, 9 * i + 9)

    def propagate(self, imus):
        """Propagate every drone with its IMU sample covering [t - dt, t]."""
        F = np.zeros_like(self.P)
        Q = np.zeros_like(self.P)
        for i, (d, imu) in enumerate(zip(self.drones, imus)):
            Fi, Qi = d._transition(self.X[i], imu.gyro, imu.accel, self.dt)
            F[self._b(i), self._b(i)], Q[self._b(i), self._b(i)] = Fi, Qi
            self.X[i] = lie.propagate(self.X[i], imu.gyro, imu.accel, self.dt, self.g)
        self.P = _sym(F @ self.P @ F.T + Q)

    def _update(self, H, r, Rm, kind):
        """Joint Kalman update; gated like the anchor drone's filter (see DistributedFilter._gate)."""
        scale = self.drones[0]._gate(r, H @ self.P @ H.T + Rm, kind)
        if scale is None:
            return
        delta, self.P = DistributedFilter._kalman(self.P, H, r, scale * Rm)
        for i, d in enumerate(self.drones):
            self.X[i] = d._retract(self.X[i], delta[self._b(i)])

    def update_gps(self, drone, data):
        """Anchor fix: position (3,) or position + flattened attitude (12,) from a pose sensor."""
        d = self.drones[drone]
        r, Hs = d._anchor_model(self.X[drone], data)
        H = np.zeros((len(r), 9 * self.n))
        H[:, self._b(drone)] = Hs
        self._update(H, r, d.gps_cov, "gps")

    def update_relative(self, meas):
        """Body-frame relative measurement z = R_i^T (p_j - p_i) taken by drone meas.i of drone meas.j."""
        i, j = meas.i, meas.j
        y_hat, Hi, Hj = self.drones[i]._relative_model(self.X[i], self.X[j])
        H = np.zeros((3, 9 * self.n))
        H[:, self._b(i)], H[:, self._b(j)] = Hi, Hj
        self._update(H, np.asarray(meas.z, float) - y_hat, self.drones[i].rel_cov_fn(y_hat), "neighbour")

    def sync(self):
        """Copy each drone's estimate and covariance marginal into its drone object (for metrics)."""
        for i, d in enumerate(self.drones):
            d.X = self.X[i].copy()
            d.P = self.P[self._b(i), self._b(i)].copy()
