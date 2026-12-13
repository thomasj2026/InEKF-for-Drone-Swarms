"""
Right-invariant EKF on SE_2(3) (DInEKF): error X = Exp(e) X_hat with corrections applied on the left.
Its transition Phi(dt) is closed-form and independent of the estimate, so S4 transport needs no stored matrices;
Jacobians come from lie.py (relative H_i = R_hat_i^T [ [p_hat_j]x, 0, -I ], GPS H = [ -[p_hat]x, 0, I ]).
"""

import lie
from .base import DistributedFilter


class DInEKF(DistributedFilter):
    name = "DInEKF"

    def _transition(self, X, gyro, accel, dt):
        return lie.Phi(dt, self.g), lie.process_noise(X, dt, self.imu_psd, self.g)

    def _retract(self, X, delta):
        return lie.exp(delta) @ X

    def _error(self, X_hat, X):
        return lie.right_error(X_hat, X)

    def _gps_model(self, X):
        return lie.gps_model(X)

    def _att_residual(self, X, R_meas):
        return lie.so3_log(R_meas @ X[:3, :3].T)          # R = Exp(phi) R_hat: world-frame phi

    def _relative_model(self, Xi, Xj):
        return lie.relative_model(Xi, Xj)

    def _att_cov_world(self):
        return self.cov[0:3, 0:3]                         # the right-invariant phi is already world-frame

    def _transport_matrix(self, t_s, t_k):
        return lie.Phi(t_k - t_s, self.g)
