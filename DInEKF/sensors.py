"""Simulated sensors that turn PyBullet ground truth into noisy measurements.

IMU model (zero bias):

    omega_m = omega + n_omega        (gyroscope, body frame)
    a_m     = a     + n_a            (accelerometer, body-frame specific force)

where the true specific force is a = R^T (p_ddot - g), with g the world-frame
gravity vector. Noise is white Gaussian, specified as a continuous-time noise
density: a sample taken at period dt has standard deviation density / sqrt(dt).
For the filter's process noise use `IMU.noise_psd()` (continuous-time PSD) and
discretize as Q_d = G Q_c G^T dt. Each IMU sample describes the interval
[t - dt, t]; see `IMU.measure`.

GPS model (anchor drone):

    z_k = p(t_k) + n_k,   delivered at t_k + tau_GPS (timestamp t_k retained)

Relative-position model (range + bearing, body frame of observer i):

    z_ij = R_i^T (p_j - p_i) + n,   available immediately (no delay).
    Communication delay of neighbour estimates is modelled in comms.py.

Conventions in gym-pybullet-drones follow:
    quaternion  (x, y, z, w), body-to-world
    velocity    world frame
    ang. vel.   world frame
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

GRAVITY = np.array([0.0, 0.0, -9.8])  # world frame, matches BaseAviary.G


def quat_to_rot(quat):
    """ Body-to-world rotation matrix from a PyBullet (x, y, z, w) quaternion """
    return Rotation.from_quat(quat).as_matrix()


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
        """Standalone use only: instantaneous rate at the sample time.

        `IMU.measure` does NOT call this; it derives the rate from consecutive
        attitudes so it matches the filter's discrete propagation. Do not use
        this method to drive the filter.
        """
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
    """Zero-bias IMU combining a gyroscope and an accelerometer.

    PyBullet does not report acceleration, so the IMU differentiates the
    world-frame velocity (and attitude) between consecutive samples. Call
    `measure` once per sample period, after `env.step()`, with the current
    ground truth; the returned sample propagates the filter from t - dt to t.
    On the first call (or after `reset`) the drone is assumed at rest.

    Parameters
    ----------
    dt : float
        Sample period in seconds (e.g. 1 / env.CTRL_FREQ).
    gyro_noise_density : float or array_like (3,)
        rad/s/sqrt(Hz).
    accel_noise_density : float or array_like (3,)
        m/s^2/sqrt(Hz).
    gravity : array_like (3,)
        World-frame gravity vector.
    seed : int or numpy.random.Generator, optional
        Seed for reproducible noise; both sensors share one generator.
    """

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
        """Per-sample (discrete) 6x6 covariance diag(density^2 / dt).

        This is the variance of each noisy sample. For filter process noise,
        use `noise_psd()` (continuous) and discretize as Q_d = G Q_c G^T dt,
        or use this matrix with G scaled by dt. Do not combine this matrix
        with an extra factor of dt.
        """
        Q = np.zeros((6, 6))
        Q[:3, :3] = self.gyroscope.covariance(self.dt)
        Q[3:, 3:] = self.accelerometer.covariance(self.dt)
        return Q

    def noise_psd(self):
        """Continuous-time 6x6 noise power spectral density diag(density^2)."""
        return np.diag(np.concatenate([self.gyroscope.noise_density,
                                       self.accelerometer.noise_density]) ** 2)

    def measure(self, quat, vel_world, ang_vel_world=None, t=0.0):
        """Return the IMU sample describing the interval [t - dt, t].

        Gyro and accelerometer are computed from the previous and current
        ground-truth states so that the filter's discrete propagation
            R <- R Exp(omega_m dt),   v <- v + (R a_m + g) dt
        (with R taken at the START of the interval) reproduces the true
        rotation and velocity exactly when noise is zero. The filter must
        therefore use this sample to propagate from t - dt to t.

        On the first call (or after `reset`) the drone is assumed at rest:
        the gyro uses `ang_vel_world` if given and the accelerometer reads
        -R^T g.
        """
        R = quat_to_rot(quat)
        vel_world = np.asarray(vel_world, float)
        if self._prev_R is None:
            w_world = np.zeros(3) if ang_vel_world is None else ang_vel_world
            omega_b = R.T @ np.asarray(w_world, float)
            acc_world, R_acc = np.zeros(3), R
        else:
            omega_b = Rotation.from_matrix(self._prev_R.T @ R).as_rotvec() / self.dt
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


class GPS:
    """World-frame position sensor with white noise and fixed delivery delay.

    Model:  z_k = p(t_k) + n_k,   n_k ~ N(0, diag(noise_std^2)),
            t_arrival,k = t_k + delay.

    The sample timestamp t_k is kept on each measurement so the filter can
    buffer and repropagate instead of treating stale fixes as current.

    Usage: call `step(pos_world, t)` every simulation/control tick. It samples
    a new fix whenever a GPS period has elapsed and returns the list of fixes
    whose arrival time has been reached (usually empty).

    Parameters
    ----------
    rate : float
        Sample rate in Hz (e.g. 5.0). Must not exceed the rate `step` is called at.
    noise_std : float or array_like (3,)
        Per-sample position noise standard deviation in m.
    delay : float
        Delivery latency tau_GPS in s (0 for no delay).
    dropout_prob : float
        Probability that an individual fix is lost (0 for none).
    seed : int or numpy.random.Generator, optional
    """

    def __init__(self, rate, noise_std, delay=0.0, dropout_prob=0.0, seed=None):
        self.period = 1.0 / float(rate)
        self.noise_std = np.broadcast_to(np.asarray(noise_std, float), (3,)).copy()
        self.delay = float(delay)
        self.dropout_prob = float(dropout_prob)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """Clear pending fixes and restart the sampling clock."""
        self._next_sample_t = None
        self._pending = []

    def covariance(self):
        """3x3 measurement-noise covariance R."""
        return np.diag(self.noise_std ** 2)

    def true_value(self, pos_world):
        return np.asarray(pos_world, float).copy()

    def sample(self, pos_world, t):
        """Draw one noisy fix at time t (ignores rate, delay and dropout)."""
        return GPSMeasurement(
            t=t,
            t_arrival=t + self.delay,
            pos=self.true_value(pos_world) + self.rng.normal(0.0, self.noise_std),
        )

    def step(self, pos_world, t):
        """Advance the sensor to time t; return fixes delivered by time t."""
        eps = 1e-9
        if self._next_sample_t is None:
            self._next_sample_t = t
        if t + eps >= self._next_sample_t:
            while self._next_sample_t <= t + eps:
                self._next_sample_t += self.period
            fix = self.sample(pos_world, t)
            if self.rng.random() >= self.dropout_prob:
                self._pending.append(fix)

        delivered = [m for m in self._pending if m.t_arrival <= t + eps]
        self._pending = [m for m in self._pending if m.t_arrival > t + eps]
        return delivered

    def step_from_state(self, state, t):
        """`step` for a gym-pybullet-drones 20-element state vector."""
        return self.step(np.asarray(state, float)[0:3], t)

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
    """Relative-position sensor: UWB-like range noise + camera-like bearing noise.

    Drone i observes neighbour j in its own body frame:

        y      = R_i^T (p_j - p_i),   r = ||y||,   u = y / r
        r_m    = r + n_r,                         n_r ~ N(0, range_std^2)
        u_m    = Exp(n_b_perp) u,                 n_b_perp ~ N(0, bearing_std^2) on the
                                                  two axes perpendicular to u
        z      = r_m u_m

    So the noise is anisotropic: range_std (m) along the line of sight and
    roughly r * bearing_std (m) across it. Near pairs are dominated by UWB
    range noise, far pairs by bearing noise. The matching linearized
    covariance (body frame of i) is

        Sigma = range_std^2 u u^T + (r bearing_std)^2 (I - u u^T),

    available from `covariance(z)`. Evaluate it at the PREDICTED vector
    z_hat = R_hat_i^T (p_hat_j - p_hat_i), not the measured one. In the
    right-invariant innovation X_hat Y - b the noise enters as R_hat_i n, so
    the filter must use R_hat_i Sigma R_hat_i^T.

    Measurements are available immediately (sensor on board). Only the
    neighbour's estimate (X_hat_j, P_j) is delayed, through comms.py.

    Usage: call `step(positions, quats, t)` every tick with all drones' ground
    truth. It samples every ordered pair (i, j) in `pairs` that is within
    `max_range` once per sensor period and returns the measurements whose
    arrival time has been reached.

    Parameters
    ----------
    rate : float
        Sample rate in Hz.
    range_std : float
        Range noise standard deviation, m (UWB: ~0.05-0.1).
    bearing_std : float
        Bearing noise standard deviation per perpendicular axis, rad
        (camera: ~0.005-0.02).
    max_range : float
        Pairs farther apart than this are not observed.
    pairs : iterable of (i, j), optional
        Ordered (observer, target) pairs. Default: all i != j. For the diamond
        with a cycle communication graph pass `CYCLE_PAIRS`: a measurement of
        j is only usable if drone i also receives j's estimate.
    delay : float
        Sensor processing latency only, s (default 0). NOT the communication
        delay of the study, which belongs to neighbour-estimate messages in
        comms.py.
    dropout_prob : float
        Probability that an individual measurement is lost.
    seed : int or numpy.random.Generator, optional
    """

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