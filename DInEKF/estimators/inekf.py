# Right-invariant EKF on SE_2(3) (DInEKF); closed-form, estimate-independent Phi for S4.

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
