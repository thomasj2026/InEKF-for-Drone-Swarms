"""
Lie-group utilities for SO(3) and SE_2(3) (X = [[R, v, p], [0, 1, 0], [0, 0, 1]], tangent order
[phi; nu; rho]) plus right-invariant InEKF helpers. The error is e = Log(X X_hat^{-1}) so X = Exp(e) X_hat,
residuals linearize as z ~ H e, and corrections are applied on the left: X_hat+ = Exp(K z) X_hat.
For the discrete IMU step (R at the start of the interval) e+ = Phi(dt) e holds exactly; rotations only, no quaternions.
"""

import numpy as np

_EPS = 1e-8          # threshold for small-angle Taylor expansions
GRAVITY = np.array([0.0, 0.0, -9.8])


# -- SO(3) --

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

        if n @ vee3(R - R.T) < 0:
            n = -n
        return th * n
    return (th / (2.0 * np.sin(th))) * w


def so3_jl(phi):
    """Left Jacobian of SO(3)"""
    phi = np.asarray(phi, float)
    _, b, c = _coefs(np.linalg.norm(phi))
    K = hat3(phi)
    return np.eye(3) + b * K + c * K @ K


def so3_jr(phi):
    """Right Jacobian of SO(3)"""
    return so3_jl(-np.asarray(phi, float))


def so3_jl_inv(phi):
    """Inverse left Jacobian of SO(3)"""
    return np.linalg.solve(so3_jl(phi), np.eye(3))



# -- SE_2(3) --

def make(R, v, p):
    """Build a 5x5 SE_2(3) element."""
    X = np.eye(5)
    X[:3, :3] = R
    X[:3, 3] = v
    X[:3, 4] = p
    return X


def unpack(X):
    """5x5 SE_2(3) element -> (R, v, p)"""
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
    """5x5 Lie-algebra matrix -> 9-vector [phi; nu; rho]"""
    return np.concatenate([vee3(M[:3, :3]), M[:3, 3], M[:3, 4]])


def exp(xi):
    """Exponential map R^9 -> SE_2(3)"""
    xi = np.asarray(xi, float)
    phi, nu, rho = xi[0:3], xi[3:6], xi[6:9]
    J = so3_jl(phi)
    return make(so3_exp(phi), J @ nu, J @ rho)


def log(X):
    """Logarithm map SE_2(3) -> R^9"""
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
    """Barfoot's Q(phi, rho): off-diagonal block of the SE(3)-type left Jacobian"""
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
    """Left Jacobian of SE_2(3)"""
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


# -- Right-invariant InEKF helpers (bias-free) --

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
    """Discrete process-noise covariance Q_"""
    L = np.zeros((9, 6))
    L[0:3, 0:3] = np.eye(3)
    L[3:6, 3:6] = np.eye(3)
    G = adjoint(X_hat) @ L
    F = Phi(dt, g)
    return F @ G @ noise_psd @ G.T @ F.T * dt


# -- Measurement models and Jacobians --

def gps_model(X_hat):
    _, _, p = unpack(X_hat)
    H = np.zeros((3, 9))
    H[:, 0:3] = -hat3(p)
    H[:, 6:9] = np.eye(3)
    return p, H


def relative_model(X_hat_i, X_hat_j):
    Ri, _, pi = unpack(X_hat_i)
    _, _, pj = unpack(X_hat_j)
    W = np.zeros((3, 9))
    W[:, 0:3] = hat3(pj)
    W[:, 6:9] = -np.eye(3)
    Hi = Ri.T @ W
    return Ri.T @ (pj - pi), Hi, -Hi


def magnetometer_model(X_hat, m_world):
    R, _, _ = unpack(X_hat)
    m = np.asarray(m_world, float)
    H = np.zeros((3, 9))
    H[:, 0:3] = R.T @ hat3(m)
    return R.T @ m, H