"""Check sensors.py + lie.py against real gym-pybullet-drones ground truth.

These guard the interface between our code and the simulator: state-vector
layout, quaternion convention, gravity sign, and that noise-free sensors
driven by PyBullet reproduce the truth through our propagation/measurement
models.
"""

import numpy as np
import pybullet as pb

import lie
import sensors
from conftest import NUM_DRONES


def truth_X(state):
    """gym-pybullet-drones 20-vector -> SE_2(3) element."""
    return lie.make(sensors.quat_to_rot(state[3:7]), state[10:13], state[0:3])


def test_conventions_match_simulator(flight):
    assert np.allclose(sensors.GRAVITY, [0.0, 0.0, -flight.gravity])
    assert np.allclose(lie.GRAVITY, sensors.GRAVITY)
    for state in flight.states[::20, 0]:
        R_pb = np.array(pb.getMatrixFromQuaternion(state[3:7])).reshape(3, 3)
        np.testing.assert_allclose(sensors.quat_to_rot(state[3:7]), R_pb, atol=1e-9)
        # rpy entries of the state vector agree with the quaternion
        np.testing.assert_allclose(pb.getEulerFromQuaternion(state[3:7]), state[7:10], atol=1e-9)


def test_flight_is_nontrivial(flight):
    """Sanity: drones moved and rotated, so the other tests exercise something."""
    s = flight.states
    assert np.linalg.norm(s[-1, :, 0:3] - s[0, :, 0:3], axis=1).min() > 0.1
    assert np.abs(s[:, :, 9]).max() > 0.1   # yaw
    assert np.abs(s[:, :, 13:16]).max() > 0.1  # angular rate


def test_noise_free_imu_reproduces_truth(flight):
    """lie.propagate driven by sensors.IMU must track R and v exactly, p closely."""
    for i in range(NUM_DRONES):
        imu = sensors.IMU(flight.dt, 0.0, 0.0, seed=0)
        imu.measure_from_state(flight.states[0, i], t=0.0)  # init sample (at rest)
        X = truth_X(flight.states[0, i])
        for k in range(1, len(flight.t)):
            m = imu.measure_from_state(flight.states[k, i], t=flight.t[k])
            X = lie.propagate(X, m.gyro, m.accel, flight.dt)
        X_true = truth_X(flight.states[-1, i])
        np.testing.assert_allclose(X[:3, :3], X_true[:3, :3], atol=1e-8)
        np.testing.assert_allclose(X[:3, 3], X_true[:3, 3], atol=1e-8)
        # position integrates with a trapezoid rule vs. PyBullet's own integrator
        assert np.linalg.norm(X[:3, 4] - X_true[:3, 4]) < 0.02


def test_accelerometer_reads_plus_g_at_rest():
    imu = sensors.IMU(1 / 48, 0.0, 0.0)
    m = imu.measure(quat=[0, 0, 0, 1], vel_world=np.zeros(3))
    np.testing.assert_allclose(m.accel, [0.0, 0.0, 9.8])


def test_right_invariant_error_propagates_exactly_with_sim_imu(flight):
    """Core InEKF property: e+ = Phi(dt) e, independent of the estimate, on sim data."""
    imu = sensors.IMU(flight.dt, 0.0, 0.0)
    imu.measure_from_state(flight.states[0, 0])
    X = truth_X(flight.states[0, 0])
    X_hat = lie.right_correct(X, np.full(9, 0.05))
    for k in range(1, 30):
        m = imu.measure_from_state(flight.states[k, 0], t=flight.t[k])
        e = lie.right_error(X_hat, X)
        X = lie.propagate(X, m.gyro, m.accel, flight.dt)
        X_hat = lie.propagate(X_hat, m.gyro, m.accel, flight.dt)
        np.testing.assert_allclose(lie.right_error(X_hat, X), lie.Phi(flight.dt) @ e, atol=1e-9)


def test_imu_noise_statistics(flight):
    dens_g, dens_a = 0.01, 0.1
    imu = sensors.IMU(flight.dt, dens_g, dens_a, seed=1)
    clean = sensors.IMU(flight.dt, 0.0, 0.0)
    diffs = []
    for _ in range(3):  # repeat flight for more samples
        imu.reset(); clean.reset()
        for k in range(len(flight.t)):
            a, b = imu.measure_from_state(flight.states[k, 1]), clean.measure_from_state(flight.states[k, 1])
            diffs.append(np.concatenate([a.gyro - b.gyro, a.accel - b.accel]))
    emp = np.std(diffs, axis=0)
    expected = np.sqrt(np.diag(imu.noise_covariance()))
    np.testing.assert_allclose(emp, expected, rtol=0.15)
    np.testing.assert_allclose(imu.noise_covariance(), imu.noise_psd() / flight.dt)


def test_gps_rate_delay_and_values(flight):
    rate, delay = 6.0, 0.25
    gps = sensors.GPS(rate=rate, noise_std=0.0, delay=delay)
    pos_at = {round(t, 9): s[0, 0:3] for t, s in zip(flight.t, flight.states)}
    fixes = []
    for t, s in zip(flight.t, flight.states):
        for f in gps.step_from_state(s[0], t):
            assert t + 1e-9 >= f.t_arrival and np.isclose(f.t_arrival - f.t, delay)
            np.testing.assert_allclose(f.pos, pos_at[round(f.t, 9)])
            fixes.append(f)
    expected = (flight.t[-1] - delay) * rate
    assert abs(len(fixes) - expected) <= 2
    # GPS residual at truth is zero and its Jacobian has the right shape
    y_hat, H = lie.gps_model(truth_X(flight.states[-1, 0]))
    assert H.shape == (3, 9)
    np.testing.assert_allclose(y_hat, flight.states[-1, 0, 0:3])


def test_relative_sensor_consistent_with_relative_model(flight):
    sensor = sensors.RangeBearingSensor(rate=12.0, range_std=0.0, bearing_std=0.0,
                                        pairs=sensors.CYCLE_PAIRS)
    n_meas = 0
    for k, (t, s) in enumerate(zip(flight.t, flight.states)):
        for m in sensor.step_from_states(s, t):
            assert (m.i, m.j) in sensors.CYCLE_PAIRS
            y_hat, Hi, Hj = lie.relative_model(truth_X(s[m.i]), truth_X(s[m.j]))
            np.testing.assert_allclose(m.z, y_hat, atol=1e-9)
            np.testing.assert_allclose(m.range, np.linalg.norm(y_hat), atol=1e-9)
            Sigma = sensor.covariance(y_hat)
            assert Sigma.shape == (3, 3) and Hi.shape == Hj.shape == (3, 9)
            n_meas += 1
    assert n_meas >= len(sensors.CYCLE_PAIRS) * 12 * (flight.t[-1] - 0.1)


def test_relative_sensor_noise_matches_covariance(flight):
    s = flight.states[-1]
    sensor = sensors.RangeBearingSensor(rate=1.0, range_std=0.05, bearing_std=0.02, seed=2)
    R0 = sensors.quat_to_rot(s[0, 3:7])
    y = sensor.true_value(R0, s[0, 0:3], s[1, 0:3])
    samples = np.array([sensor.measure(R0, s[0, 0:3], s[1, 0:3])[0] for _ in range(20000)])
    emp = np.cov((samples - y).T)
    np.testing.assert_allclose(emp, sensor.covariance(y), atol=2e-4)
