"""
Error-state (multiplicative) EKF baseline (DEKF) with the same nominal state and propagation as the DInEKF,
so only the error definition differs: R = R_hat Exp(d_theta), v = v_hat + d_v, p = p_hat + d_p.
F depends on R_hat and the measured specific force, the relative Jacobian on R_hat_i, p_hat_i and p_hat_j,
and GPS is linear (H = [0, 0, I]); S4 uses the product of stored F_k, and the covariance reset Jacobian is neglected.
"""

import numpy as np

import lie
from .base import DistributedFilter


class DEKF(DistributedFilter):
    name = "DEKF"

    def _transition(self, X, gyro, accel, dt):
        R = X[:3, :3]
        Ax = R @ lie.hat3(accel)
        F = np.eye(9)
        F[0:3, 0:3] = lie.so3_exp(np.asarray(gyro) * dt).T
        F[3:6, 0:3] = -Ax * dt
        F[6:9, 0:3] = -0.5 * Ax * dt**2
        F[6:9, 3:6] = np.eye(3) * dt
        G = np.zeros((9, 6))
        G[0:3, 0:3] = np.eye(3)
        G[3:6, 3:6] = R
        return F, F @ G @ self.imu_psd @ G.T @ F.T * dt

    def _retract(self, X, delta):
        R, v, p = lie.unpack(X)
        return lie.make(R @ lie.so3_exp(delta[0:3]), v + delta[3:6], p + delta[6:9])

    def _error(self, X_hat, X):
        R_h, v_h, p_h = lie.unpack(X_hat)
        R, v, p = lie.unpack(X)
        return np.concatenate([lie.so3_log(R_h.T @ R), v - v_h, p - p_h])

    def _gps_model(self, X):
        H = np.zeros((3, 9))
        H[:, 6:9] = np.eye(3)
        return X[:3, 4].copy(), H

    def _att_residual(self, X, R_meas):
        return lie.so3_log(X[:3, :3].T @ R_meas)          # R = R_hat Exp(d_theta): body-frame d_theta
                                                          # (isotropic noise, so the covariance is unchanged)

    def _relative_model(self, Xi, Xj):
        Ri, pi, pj = Xi[:3, :3], Xi[:3, 4], Xj[:3, 4]
        y = Ri.T @ (pj - pi)
        Hi = np.zeros((3, 9))
        Hi[:, 0:3] = lie.hat3(y)
        Hi[:, 6:9] = -Ri.T
        Hj = np.zeros((3, 9))
        Hj[:, 6:9] = Ri.T
        return y, Hi, Hj

    def _att_cov_world(self):
        R = self.X[:3, :3]                              # R = R_hat Exp(d_theta) = Exp(R_hat d_theta) R_hat
        return R @ self.cov[0:3, 0:3] @ R.T

    def _transport_matrix(self, t_s, t_k):
        """Product of the stored F_k between t_s and t_k (evaluated about the OLD estimates)."""
        b = self.buffer
        return b.transition_product(b.index_of(t_s), b.index_of(t_k))

    def _transport_fn(self, k0, t_s):
        # products of the stored F_k are taken now, while every F between t_s and the
        # latest entry is still in the buffer (a lazy correction may run after t_s ages out)
        b = self.buffer
        mats = b.cumulative_transitions(k0)
        return lambda t_k: mats[b._tick(t_k)]
