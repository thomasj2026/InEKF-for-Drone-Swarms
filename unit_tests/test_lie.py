"""Pure-math checks of lie.py (no simulator)."""

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

import lie

RNG = np.random.default_rng(0)


def rand_X(scale=1.0):
    return lie.exp(RNG.normal(0.0, scale, 9))


@pytest.mark.parametrize("th", [0.0, 1e-9, 1e-3, 0.5, 2.0, np.pi - 1e-7, np.pi])
def test_so3_exp_log_roundtrip(th):
    axis = RNG.normal(size=3)
    phi = th * axis / np.linalg.norm(axis)
    R = lie.so3_exp(phi)
    np.testing.assert_allclose(R, Rotation.from_rotvec(phi).as_matrix(), atol=1e-12)
    # near-pi branch builds the axis from (R + I)/2, exact only at th = pi -> ~1e-7 error
    atol = 1e-6 if np.pi - th < 1e-5 else 1e-9
    np.testing.assert_allclose(lie.so3_exp(lie.so3_log(R)), R, atol=atol)


def test_se23_exp_matches_matrix_exponential_and_log_inverts():
    for _ in range(20):
        xi = RNG.normal(0.0, 1.0, 9)
        X = lie.exp(xi)
        np.testing.assert_allclose(X, expm(lie.hat(xi)), atol=1e-10)
        np.testing.assert_allclose(lie.log(X), xi, atol=1e-9)


def test_inverse_and_adjoint():
    X, xi = rand_X(), RNG.normal(0.0, 0.5, 9)
    np.testing.assert_allclose(X @ lie.inv(X), np.eye(5), atol=1e-12)
    np.testing.assert_allclose(X @ lie.exp(xi) @ lie.inv(X),
                               lie.exp(lie.adjoint(X) @ xi), atol=1e-10)


def test_left_jacobian_first_order():
    xi, d = RNG.normal(0.0, 1.0, 9), 1e-6 * RNG.normal(size=9)
    lhs = lie.exp(xi + d)
    rhs = lie.exp(lie.jl(xi) @ d) @ lie.exp(xi)
    np.testing.assert_allclose(lhs, rhs, atol=1e-10)
    np.testing.assert_allclose(lie.jl_inv(xi) @ lie.jl(xi), np.eye(9), atol=1e-10)


def test_Phi_is_expm_of_A():
    for dt in (0.0, 1 / 240, 0.1):
        np.testing.assert_allclose(lie.Phi(dt), expm(lie.A_matrix() * dt), atol=1e-12)


def test_right_error_correct_roundtrip():
    X_hat, e = rand_X(), RNG.normal(0.0, 0.3, 9)
    X = lie.right_correct(X_hat, e)
    np.testing.assert_allclose(lie.right_error(X_hat, X), e, atol=1e-9)


def _numeric_H(h, X_hat, eps=1e-6):
    """Finite-difference d h(Exp(e) X_hat) / d e at e = 0."""
    y0 = h(X_hat)
    cols = []
    for k in range(9):
        e = np.zeros(9)
        e[k] = eps
        cols.append((h(lie.exp(e) @ X_hat) - y0) / eps)
    return np.array(cols).T


def test_measurement_jacobians_match_finite_differences():
    Xi, Xj, m = rand_X(), rand_X(), np.array([0.2, 0.0, 0.5])

    y, H = lie.gps_model(Xi)
    np.testing.assert_allclose(y, Xi[:3, 4])
    np.testing.assert_allclose(H, _numeric_H(lambda X: lie.gps_model(X)[0], Xi), atol=1e-5)

    y, H = lie.magnetometer_model(Xi, m)
    np.testing.assert_allclose(H, _numeric_H(lambda X: lie.magnetometer_model(X, m)[0], Xi),
                               atol=1e-5)

    y, Hi, Hj = lie.relative_model(Xi, Xj)
    np.testing.assert_allclose(Hi, _numeric_H(lambda X: lie.relative_model(X, Xj)[0], Xi),
                               atol=1e-5)
    np.testing.assert_allclose(Hj, _numeric_H(lambda X: lie.relative_model(Xi, X)[0], Xj),
                               atol=1e-5)


def test_process_noise_is_symmetric_psd():
    Qd = lie.process_noise(rand_X(), 1 / 48, np.diag([1e-4] * 3 + [1e-2] * 3))
    np.testing.assert_allclose(Qd, Qd.T, atol=1e-15)
    assert np.linalg.eigvalsh(Qd).min() > -1e-15
