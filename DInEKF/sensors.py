"""
Simulated sensors that turn gym-pybullet-drones ground truth into noisy measurements:
a zero-bias IMU, an anchor GPS with fixed delay (or a motion-capture pose sensor, e.g. Vicon, that also
measures attitude), and a body-frame range-bearing sensor.
Noise is white Gaussian (the GPS can add a slowly drifting Gauss-Markov error); IMU noise is a continuous-time
density (per-sample std = density / sqrt(dt)).
PyBullet conventions: (x, y, z, w) body-to-world quaternions, world-frame linear and angular velocity.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from lie import so3_exp, so3_log

GRAVITY = np.array([0.0, 0.0, -9.8])  # world frame, matches BaseAviary.G


def quat_to_rot(quat):
    """ Body-to-world rotation matrix from a PyBullet (x, y, z, w) quaternion """
    x, y, z, w = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_to_quat(R):
    """ PyBullet (x, y, z, w) quaternion from a rotation matrix (Shepperd's method) """
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    return np.array(q)


class Gyroscope:
    """ Body-frame angular-rate sensor with zero bias and white noise """

    def __init__(self, noise_density, rng=None):
        self.noise_density = np.broadcast_to(np.asarray(noise_density, float), (3,)).copy()
        self.rng = rng if rng is not None else np.random.default_rng()

    def std(self, dt):
        return self.noise_density / np.sqrt(dt)     # Standard deviation generation

    def covariance(self, dt):
        return np.diag(self.std(dt) ** 2)       # Covariance

    def true_value(self, R, ang_vel_world):
        return R.T @ np.asarray(ang_vel_world, float)       # Ground truth angular vel values

    def measure(self, R, ang_vel_world, dt):
        return self.true_value(R, ang_vel_world) + self.rng.normal(0.0, self.std(dt))       # Angular vel in body frame and adding noise


class Accelerometer:
    """ Accelerometer simulation using Pybullet ground truth data """

    def __init__(self, noise_density, gravity=GRAVITY, rng=None):
        self.noise_density = np.broadcast_to(np.asarray(noise_density, float), (3,)).copy()
        self.gravity = np.asarray(gravity, float)
        self.rng = rng if rng is not None else np.random.default_rng()

    def std(self, dt):
        return self.noise_density / np.sqrt(dt)     # Generate standard deviation for noise

    def covariance(self, dt):
        return np.diag(self.std(dt) ** 2)       # Covariance

    def true_value(self, R, acc_world):
        return R.T @ (np.asarray(acc_world, float) - self.gravity)      # Ground truth accel

    def measure(self, R, acc_world, dt):
        return self.true_value(R, acc_world) + self.rng.normal(0.0, self.std(dt))       # Noisy sensor measurement


@dataclass
class IMUMeasurement:
    t: float
    gyro: np.ndarray   # omega_m, rad/s, body frame
    accel: np.ndarray  # a_m, m/s^2, body frame (specific force)


class IMU:
    """Zero-bias IMU that differentiates consecutive PyBullet attitudes and velocities (PyBullet reports no acceleration). """

    def __init__(self, dt, gyro_noise_density, accel_noise_density,
                 gravity=GRAVITY, seed=None):
        self.dt = float(dt)
        rng = np.random.default_rng(seed)
        self.gyroscope = Gyroscope(gyro_noise_density, rng=rng)
        self.accelerometer = Accelerometer(accel_noise_density, gravity=gravity, rng=rng)
        self.reset()

    def reset(self):
        self._prev_R = None
        self._prev_vel = None

    def noise_covariance(self):
        Q = np.zeros((6, 6))
        Q[:3, :3] = self.gyroscope.covariance(self.dt)
        Q[3:, 3:] = self.accelerometer.covariance(self.dt)
        return Q

    def noise_psd(self):
        """Continuous-time 6x6 noise power spectral density diag(density^2)."""
        return np.diag(np.concatenate([self.gyroscope.noise_density,
                                       self.accelerometer.noise_density]) ** 2)

    def measure(self, quat, vel_world, ang_vel_world=None, t=0.0):
        R = quat_to_rot(quat)
        vel_world = np.asarray(vel_world, float)
        if self._prev_R is None:
            w_world = np.zeros(3) if ang_vel_world is None else ang_vel_world
            omega_b = R.T @ np.asarray(w_world, float)
            acc_world, R_acc = np.zeros(3), R
        else:
            omega_b = so3_log(self._prev_R.T @ R) / self.dt
            acc_world, R_acc = (vel_world - self._prev_vel) / self.dt, self._prev_R
        self._prev_R, self._prev_vel = R.copy(), vel_world.copy()

        gyro = omega_b + self.gyroscope.rng.normal(0.0, self.gyroscope.std(self.dt))
        accel = self.accelerometer.measure(R_acc, acc_world, self.dt)
        return IMUMeasurement(t=t, gyro=gyro, accel=accel)

    def measure_from_state(self, state, t=0.0):
        """Convenience wrapper"""
        state = np.asarray(state, float)
        return self.measure(state[3:7], state[10:13], state[13:16], t=t)


@dataclass
class GPSMeasurement:
    t: float           # sample time t_k (when the position was observed)
    t_arrival: float   # delivery time t_k + tau_GPS
    pos: np.ndarray    # z = p(t_k) + n, world frame, m
    R: np.ndarray = None   # pose sensor only: R_z = Exp(n_R) R(t_k), body-to-world, n_R world-frame

    def data(self):
        """What the filter fuses: position (3,) or position + flattened attitude (12,)."""
        return np.asarray(self.pos, float) if self.R is None else np.concatenate([self.pos, np.ravel(self.R)])


class GPS:
    """Absolute position fixes: white noise (noise_std) plus an optional first-order Gauss-Markov error
    (gm_std, gm_tau) that drifts slowly, like the multipath / atmospheric error of a standalone GNSS receiver.
    The filter is given the total variance as if the error were white, as a GNSS-aided filter usually is."""

    def __init__(self, rate, noise_std, delay=0.0, dropout_prob=0.0, seed=None, gm_std=0.0, gm_tau=60.0):
        self.period = 1.0 / float(rate)
        self.noise_std = np.broadcast_to(np.asarray(noise_std, float), (3,)).copy()
        self.gm_std = np.broadcast_to(np.asarray(gm_std, float), (3,)).copy()
        self.gm_tau = float(gm_tau)
        self.delay = float(delay)
        self.dropout_prob = float(dropout_prob)
        self.rng = np.random.default_rng(seed)
        # separate stream, so gm_std = 0 leaves the white-noise draws (and every earlier result) unchanged
        self._gm_rng = np.random.default_rng(None if seed is None else [int(seed), 1])
        self.reset()

    def reset(self):
        """Clear pending fixes and restart the sampling clock."""
        self._next_sample_t = None
        self._pending = []
        self._gm, self._gm_t = None, None

    def covariance(self):
        """3x3 measurement-noise covariance R (white + Gauss-Markov variance)."""
        return np.diag(self.noise_std ** 2 + self.gm_std ** 2)

    def _gm_error(self, t):
        """Gauss-Markov error at t: b_k = a b_(k-1) + sqrt(1 - a^2) gm_std w, a = exp(-dt / gm_tau)."""
        if not self.gm_std.any():
            return 0.0
        if self._gm is None:
            self._gm = self._gm_rng.normal(0.0, self.gm_std)           # start in steady state
        else:
            a = np.exp(-(t - self._gm_t) / self.gm_tau)
            self._gm = a * self._gm + np.sqrt(1.0 - a * a) * self._gm_rng.normal(0.0, self.gm_std)
        self._gm_t = t
        return self._gm

    def true_value(self, pos_world):
        return np.asarray(pos_world, float).copy()

    def sample(self, pos_world, t, R_world=None):
        """Draw one noisy fix at time t (ignores rate, delay and dropout); GPS ignores the attitude."""
        return GPSMeasurement(
            t=t,
            t_arrival=t + self.delay,
            pos=self.true_value(pos_world) + self.rng.normal(0.0, self.noise_std) + self._gm_error(t),
        )

    def step(self, pos_world, t, R_world=None):
        """Advance the sensor to time t; return fixes delivered by time t."""
        eps = 1e-9
        if self._next_sample_t is None:
            self._next_sample_t = t
        if t + eps >= self._next_sample_t:
            while self._next_sample_t <= t + eps:
                self._next_sample_t += self.period
            fix = self.sample(pos_world, t, R_world)
            if self.rng.random() >= self.dropout_prob:
                self._pending.append(fix)

        delivered = [m for m in self._pending if m.t_arrival <= t + eps]
        self._pending = [m for m in self._pending if m.t_arrival > t + eps]
        return delivered

    def step_from_state(self, state, t):
        """`step` for a gym-pybullet-drones 20-element state vector."""
        state = np.asarray(state, float)
        return self.step(state[0:3], t, quat_to_rot(state[3:7]))


class PoseSensor(GPS):
    """Motion-capture pose (e.g. Vicon): world-frame position and body-to-world attitude, with isotropic
    world-frame attitude noise R_z = Exp(n_R) R, n_R ~ N(0, att_std^2 I). Gives the anchor an absolute heading."""

    def __init__(self, rate, pos_std, att_std, delay=0.0, dropout_prob=0.0, seed=None):
        super().__init__(rate, pos_std, delay=delay, dropout_prob=dropout_prob, seed=seed)
        self.att_std = float(att_std)

    def covariance(self):
        """6x6 noise covariance: position block, then attitude block (rad^2)."""
        Rm = np.zeros((6, 6))
        Rm[:3, :3] = np.diag(self.noise_std ** 2)
        Rm[3:, 3:] = np.eye(3) * self.att_std ** 2
        return Rm

    def sample(self, pos_world, t, R_world=None):
        if R_world is None:
            raise ValueError("PoseSensor needs the true attitude")
        fix = super().sample(pos_world, t)
        fix.R = so3_exp(self.rng.normal(0.0, self.att_std, 3)) @ np.asarray(R_world, float)
        return fix

MIN_RANGE = 1e-6  # m; below this the bearing (and covariance) is undefined

# Ordered (observer, target) pairs for the 4-drone diamond with the cycle
# communication graph 0-1-2-3-0 (0-indexed; drone 0 is the GPS anchor).
CYCLE_PAIRS = [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (3, 0), (0, 3)]


@dataclass
class RelativeMeasurement:
    t: float            # sample time
    t_arrival: float    # = t unless a processing latency is set
    i: int              # observing drone
    j: int              # observed neighbour
    z: np.ndarray       # noisy R_i^T (p_j - p_i), body frame of drone i, m
    range: float        # noisy range ||z||, m
    bearing: np.ndarray # noisy unit line-of-sight vector z / ||z||, body frame of i


class RangeBearingSensor:

    def __init__(self, rate, range_std, bearing_std, max_range=np.inf, pairs=None,
                 delay=0.0, dropout_prob=0.0, seed=None):
        self.period = 1.0 / float(rate)
        self.range_std = float(range_std)
        self.bearing_std = float(bearing_std)
        self.max_range = float(max_range)
        self.pairs = None if pairs is None else [tuple(p) for p in pairs]
        self.delay = float(delay)
        self.dropout_prob = float(dropout_prob)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self._next_sample_t = None
        self._pending = []

    def covariance(self, z):
        """3x3 body-frame noise covariance linearized at relative vector z."""
        z = np.asarray(z, float)
        r = np.linalg.norm(z)
        if r < MIN_RANGE:
            raise ValueError("RangeBearingSensor.covariance: |z| ~ 0, covariance undefined")
        u = z / r
        P_par = np.outer(u, u)
        return self.range_std ** 2 * P_par + (r * self.bearing_std) ** 2 * (np.eye(3) - P_par)

    @staticmethod
    def true_value(R_i, p_i, p_j):
        """Noise-free R_i^T (p_j - p_i)."""
        return R_i.T @ (np.asarray(p_j, float) - np.asarray(p_i, float))

    def measure(self, R_i, p_i, p_j):
        """One noisy relative vector; returns (z, range, bearing)."""
        y = self.true_value(R_i, p_i, p_j)
        r = np.linalg.norm(y)
        if r < MIN_RANGE:
            raise ValueError("RangeBearingSensor.measure: drones i and j coincide (r ~ 0)")
        u = y / r
        r_m = max(r + self.rng.normal(0.0, self.range_std), 0.0)
        n = self.rng.normal(0.0, self.bearing_std, 3)
        n_perp = n - (n @ u) * u                      # angular noise across line of sight
        u_m = Rotation.from_rotvec(n_perp).apply(u)
        return r_m * u_m, r_m, u_m

    def sample(self, positions, quats, t):
        """Measure every in-range pair at time t (ignores rate, delay, dropout)."""
        positions = np.asarray(positions, float)
        n = len(positions)
        pairs = self.pairs if self.pairs is not None else \
            [(i, j) for i in range(n) for j in range(n) if i != j]
        out = []
        for i, j in pairs:
            if np.linalg.norm(positions[j] - positions[i]) > self.max_range:
                continue
            z, r_m, u_m = self.measure(quat_to_rot(quats[i]), positions[i], positions[j])
            out.append(RelativeMeasurement(t=t, t_arrival=t + self.delay, i=i, j=j,
                                           z=z, range=r_m, bearing=u_m))
        return out

    def step(self, positions, quats, t):
        """Advance the sensor to time t; return measurements delivered by time t."""
        eps = 1e-9
        if self._next_sample_t is None:
            self._next_sample_t = t
        if t + eps >= self._next_sample_t:
            while self._next_sample_t <= t + eps:
                self._next_sample_t += self.period
            for m in self.sample(positions, quats, t):
                if self.rng.random() >= self.dropout_prob:
                    self._pending.append(m)

        delivered = [m for m in self._pending if m.t_arrival <= t + eps]
        self._pending = [m for m in self._pending if m.t_arrival > t + eps]
        return delivered

    def step_from_states(self, states, t):
        """`step` for a list of gym-pybullet-drones 20-element state vectors."""
        states = np.asarray(states, float)
        return self.step(states[:, 0:3], states[:, 3:7], t)