"""Lie-group utilities for SO(3) and SE_2(3), plus right-invariant InEKF helpers.

Conventions (used everywhere in this project)
---------------------------------------------
Extended pose (5x5):

        [ R  v  p ]
    X = [ 0  1  0 ]  in SE_2(3),   R in SO(3), v, p in R^3 (world frame)
        [ 0  0  1 ]

Tangent vector ordering:  xi = [phi; nu; rho]  (rotation, velocity, position), 9x1.

Right-invariant error (world frame), "truth relative to estimate":

    X = Exp(e) X_hat      <=>     e = Log(X X_hat^{-1})  ( = -Log(X_hat X^{-1}) )

so a measurement residual z = y - h(X_hat) linearizes as z ~ H e, and the
Kalman correction is applied on the left:

    X_hat+ = Exp(K z) X_hat.

This is the README's eta = X_hat X^{-1} with e = -Log(eta); the sign flip only
makes the update read like a standard EKF and does not change NEES or the
log-linear property (both are invariant to e -> -e).

Discrete IMU propagation (matches sensors.IMU, R taken at the START of the
interval):

    R+ = R Exp(w dt),  v+ = v + (R a + g) dt,  p+ = p + v dt + 1/2 (R a + g) dt^2

For this map the right-invariant error obeys e+ = Phi(dt) e EXACTLY (not just
to first order), with Phi(dt) = expm(A dt) and the constant
A = [[0,0,0],[g^,0,0],[0,I,0]]  (bias-free model).

Quaternions elsewhere in the project are PyBullet (x, y, z, w); this module
works with rotation matrices only.
"""

import numpy as np

_EPS = 1e-8          # threshold for small-angle Taylor expansions
GRAVITY = np.array([0.0, 0.0, -9.8])


# ----------------------------------------------------------------------------
# SO(3)
# ----------------------------------------------------------------------------

def hat3(a):
    """3-vector -> 3x3 skew-symmetric matrix, hat3(a) @ b = a x b."""
    a = np.asarray(a, float)
    return np.array([[0.0, -a[2], a[1]],
                     [a[2], 0.0, -a[0]],
                     [-a[1], a[0], 0.0]])


def vee3(S):
    """3x3 skew-symmetric matrix -> 3-vector."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def _coefs(th):
    """Stable a = sin(th)/th, b = (1-cos th)/th^2, c = (th - sin th)/th^3."""
    if th < 1e-2:
        t2 = th * th
        return (1.0 - t2 / 6.0 + t2 * t2 / 120.0,
                0.5 - t2 / 24.0 + t2 * t2 / 720.0,
                1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0)
    s = np.sin(th)
    h = np.sin(0.5 * th)
    return s / th, 2.0 * h * h / (th * th), (th - s) / th**3


def so3_exp(phi):
    """Rotation vector -> rotation matrix (Rodrigues)."""
    phi = np.asarray(phi, float)
    a, b, _ = _coefs(np.linalg.norm(phi))
    K = hat3(phi)
    return np.eye(3) + a * K + b * K @ K


def so3_log(R):
    """Rotation matrix -> rotation vector in the ball |phi| <= pi (robust near 0 and pi)."""
    R = np.asarray(R, float)
    w = vee3(R - R.T)                              # = 2 sin(th) * axis
    c = 0.5 * (np.trace(R) - 1.0)                  # = cos(th)
    th = np.arctan2(0.5 * np.linalg.norm(w), c)    # accurate for small th (arccos is not)
    if th < _EPS:                                  # near identity
        return 0.5 * w
    if np.pi - th < 1e-6:                          # near pi: axis from symmetric part
        B = 0.5 * (R + np.eye(3))                  # = n n^T  at th = pi
        k = int(np.argmax(np.diag(B)))
        n = B[:, k] / np.sqrt(max(B[k, k], 1e-300))
        n /= np.linalg.norm(n)
        # resolve the sign with the (small) antisymmetric part
        if n @ vee3(R - R.T) < 0:
            n = -n
        return th * n
    return (th / (2.0 * np.sin(th))) * w


def so3_jl(phi):
    """Left Jacobian of SO(3):  Exp(phi + d) ~ Exp(J_l(phi) d) Exp(phi)."""
    phi = np.asarray(phi, float)
    _, b, c = _coefs(np.linalg.norm(phi))
    K = hat3(phi)
    return np.eye(3) + b * K + c * K @ K


def so3_jr(phi):
    """Right Jacobian of SO(3):  J_r(phi) = J_l(-phi)."""
    return so3_jl(-np.asarray(phi, float))


def so3_jl_inv(phi):
    """Inverse left Jacobian of SO(3) (solved numerically; robust near pi)."""
    return np.linalg.solve(so3_jl(phi), np.eye(3))


# ----------------------------------------------------------------------------
# SE_2(3)
# ----------------------------------------------------------------------------

def make(R, v, p):
    """Build a 5x5 SE_2(3) element."""
    X = np.eye(5)
    X[:3, :3] = R
    X[:3, 3] = v
    X[:3, 4] = p
    return X


def unpack(X):
    """5x5 SE_2(3) element -> (R, v, p) (views copied)."""
    return X[:3, :3].copy(), X[:3, 3].copy(), X[:3, 4].copy()


def inv(X):
    """Closed-form inverse of an SE_2(3) element."""
    R, v, p = unpack(X)
    Rt = R.T
    return make(Rt, -Rt @ v, -Rt @ p)


def hat(xi):
    """9-vector [phi; nu; rho] -> 5x5 Lie-algebra matrix."""
    xi = np.asarray(xi, float)
    M = np.zeros((5, 5))
    M[:3, :3] = hat3(xi[0:3])
    M[:3, 3] = xi[3:6]
    M[:3, 4] = xi[6:9]
    return M


def vee(M):
    """5x5 Lie-algebra matrix -> 9-vector [phi; nu; rho]."""
    return np.concatenate([vee3(M[:3, :3]), M[:3, 3], M[:3, 4]])


def exp(xi):
    """Exponential map R^9 -> SE_2(3)."""
    xi = np.asarray(xi, float)
    phi, nu, rho = xi[0:3], xi[3:6], xi[6:9]
    J = so3_jl(phi)
    return make(so3_exp(phi), J @ nu, J @ rho)


def log(X):
    """Logarithm map SE_2(3) -> R^9 (rotation part in |phi| <= pi)."""
    R, v, p = unpack(X)
    phi = so3_log(R)
    J = so3_jl(phi)
    return np.concatenate([phi, np.linalg.solve(J, v), np.linalg.solve(J, p)])


def adjoint(X):
    """9x9 adjoint:  X Exp(xi) X^{-1} = Exp(Ad_X xi)."""
    R, v, p = unpack(X)
    Ad = np.zeros((9, 9))
    Ad[0:3, 0:3] = R
    Ad[3:6, 0:3] = hat3(v) @ R
    Ad[3:6, 3:6] = R
    Ad[6:9, 0:3] = hat3(p) @ R
    Ad[6:9, 6:9] = R
    return Ad


def _Q(phi, rho):
    """Barfoot's Q(phi, rho): off-diagonal block of the SE(3)-type left Jacobian."""
    th = np.linalg.norm(phi)
    P, Rh = hat3(phi), hat3(rho)
    PR, RP = P @ Rh, Rh @ P
    PRP = P @ Rh @ P
    if th < 1e-2:
        t2 = th * th
        c1 = 1.0 / 6.0 - t2 / 120.0
        c2 = 1.0 / 24.0 - t2 / 720.0
        c3 = 1.0 / 120.0 - t2 / 2520.0
    else:
        s, c = np.sin(th), np.cos(th)
        c1 = (th - s) / th**3
        c2 = (th**2 + 2.0 * c - 2.0) / (2.0 * th**4)
        c3 = (2.0 * th - 3.0 * s + th * c) / (2.0 * th**5)
    return (0.5 * Rh + c1 * (PR + RP + PRP)
            + c2 * (P @ P @ Rh + Rh @ P @ P - 3.0 * PRP)
            + c3 * (PRP @ P + P @ PRP))


def jl(xi):
    """Left Jacobian of SE_2(3):  Exp(xi + d) ~ Exp(J_l(xi) d) Exp(xi)."""
    xi = np.asarray(xi, float)
    phi, nu, rho = xi[0:3], xi[3:6], xi[6:9]
    J3 = so3_jl(phi)
    J = np.zeros((9, 9))
    J[0:3, 0:3] = J3
    J[3:6, 3:6] = J3
    J[6:9, 6:9] = J3
    J[3:6, 0:3] = _Q(phi, nu)
    J[6:9, 0:3] = _Q(phi, rho)
    return J


def jl_inv(xi):
    """Inverse left Jacobian of SE_2(3)."""
    return np.linalg.solve(jl(xi), np.eye(9))


# ----------------------------------------------------------------------------
# Right-invariant InEKF helpers (bias-free)
# ----------------------------------------------------------------------------

def right_error(X_hat, X):
    """Right-invariant error e = Log(X X_hat^{-1}) (world frame), so X = Exp(e) X_hat."""
    return log(X @ inv(X_hat))


def right_correct(X_hat, delta):
    """Apply a correction on the left: X_hat+ = Exp(delta) X_hat."""
    return exp(delta) @ X_hat


def A_matrix(g=GRAVITY):
    """Constant continuous-time error matrix (right-invariant, no biases)."""
    A = np.zeros((9, 9))
    A[3:6, 0:3] = hat3(g)
    A[6:9, 3:6] = np.eye(3)
    return A


def Phi(dt, g=GRAVITY):
    """Closed-form transition expm(A dt) (A^3 = 0); depends only on dt and g."""
    G = hat3(g)
    F = np.eye(9)
    F[3:6, 0:3] = dt * G
    F[6:9, 0:3] = 0.5 * dt**2 * G
    F[6:9, 3:6] = dt * np.eye(3)
    return F


def propagate(X, gyro, accel, dt, g=GRAVITY):
    """One discrete IMU step (consistent with sensors.IMU; R at interval start)."""
    R, v, p = unpack(X)
    acc_w = R @ np.asarray(accel, float) + g
    return make(R @ so3_exp(np.asarray(gyro, float) * dt),
                v + acc_w * dt,
                p + v * dt + 0.5 * acc_w * dt**2)


def process_noise(X_hat, dt, noise_psd, g=GRAVITY):
    """Discrete process-noise covariance Q_d for the right-invariant error.

    Body-frame IMU noise w = [n_gyro; n_accel] enters as  e_dot = A e + Ad_{X_hat} L w,
    with L mapping gyro noise to phi and accel noise to nu (sign is irrelevant
    for a covariance). First-order discretization:
        Q_d = Phi Ad L Q_c L^T Ad^T Phi^T dt.
    Note Q_d DEPENDS on X_hat through the adjoint; only the mean transport is
    estimate-free.

    noise_psd : 6x6 continuous PSD (sensors.IMU.noise_psd()).
    """
    L = np.zeros((9, 6))
    L[0:3, 0:3] = np.eye(3)
    L[3:6, 3:6] = np.eye(3)
    G = adjoint(X_hat) @ L
    F = Phi(dt, g)
    return F @ G @ noise_psd @ G.T @ F.T * dt


# ----------------------------------------------------------------------------
# Measurement models and Jacobians (residual z = y - h(X_hat) ~ H e)
# ----------------------------------------------------------------------------

def gps_model(X_hat):
    """GPS y = p (world frame).

    Returns (y_hat, H) with H = [ -[p_hat]x, 0, I ]. Depends on p_hat (not R_hat).
    Place the world origin near the flight area to keep |p_hat| small.
    """
    _, _, p = unpack(X_hat)
    H = np.zeros((3, 9))
    H[:, 0:3] = -hat3(p)
    H[:, 6:9] = np.eye(3)
    return p, H


def relative_model(X_hat_i, X_hat_j):
    """Relative position y = R_i^T (p_j - p_i), body frame of observer i.

    Returns (y_hat, H_i, H_j), with residual z = y - y_hat ~ H_i e_i + H_j e_j + n:

        H_i = R_hat_i^T [ [p_hat_j]x, 0, -I ],     H_j = -H_i.

    Equivalently, the world-frame residual R_hat_i z ~ W (e_i - e_j) with
    W = [ [p_hat_j]x, 0, -I ], which involves neither R_hat_i nor p_hat_i: only
    the neighbour estimate p_hat_j. Use the body-frame noise Sigma directly
    with this (body-frame) H.
    """
    Ri, _, pi = unpack(X_hat_i)
    _, _, pj = unpack(X_hat_j)
    W = np.zeros((3, 9))
    W[:, 0:3] = hat3(pj)
    W[:, 6:9] = -np.eye(3)
    Hi = Ri.T @ W
    return Ri.T @ (pj - pi), Hi, -Hi


def magnetometer_model(X_hat, m_world):
    """Magnetometer y = R^T m (body frame). Returns (y_hat, H), H = R_hat^T [ [m]x, 0, 0 ].

    The world-frame residual R_hat z ~ [m]x phi is constant (right-invariant observation).
    """
    R, _, _ = unpack(X_hat)
    m = np.asarray(m_world, float)
    H = np.zeros((3, 9))
    H[:, 0:3] = R.T @ hat3(m)
    return R.T @ m, H