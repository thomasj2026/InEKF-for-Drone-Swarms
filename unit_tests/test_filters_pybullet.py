"""End-to-end: DInEKF / DEKF on the recorded PyBullet flight (same loop as synthetic.py).

Checks that the whole stack (sensors -> comms -> estimators) runs on
gym-pybullet-drones ground truth and keeps every drone's estimate close to
the truth, with and without a 100 ms communication delay.
"""

import numpy as np
import pytest

import lie
import sensors
from comms import CYCLE_EDGES, Network
from conftest import NUM_DRONES
from estimators import DEKF, DInEKF


def truth_X(state):
    return lie.make(sensors.quat_to_rot(state[3:7]), state[10:13], state[0:3])


def run_pybullet(flight, cls, strategy="replay", delay=0.0, seed=0):
    rng = np.random.default_rng(seed)
    dt, S = flight.dt, flight.states
    imus = [sensors.IMU(dt, 0.003, 0.03, seed=seed + i) for i in range(NUM_DRONES)]
    gps = sensors.GPS(rate=8.0, noise_std=0.05, seed=seed)
    rel = sensors.RangeBearingSensor(rate=16.0, range_std=0.05, bearing_std=0.01,
                                     pairs=sensors.CYCLE_PAIRS, seed=seed)
    net = Network(NUM_DRONES, CYCLE_EDGES, rate=8.0, delay=delay, seed=seed)

    filters = []
    for i in range(NUM_DRONES):
        X0 = lie.right_correct(truth_X(S[0, i]), rng.normal(0, [0.02] * 3 + [0.05] * 3 + [0.1] * 3))
        P0 = np.diag([0.05] * 3 + [0.1] * 3 + [0.2] * 3) ** 2
        f = cls(i, X0, P0, dt, imus[i].noise_psd(),
                gps_cov=gps.covariance() if i == 0 else None, rel_cov_fn=rel.covariance,
                strategy=strategy, horizon=0.5)
        f.initialize(flight.t[0])
        imus[i].measure_from_state(S[0, i])
        filters.append(f)

    pos_err = []
    for k in range(1, len(flight.t)):
        t = flight.t[k]
        for i, f in enumerate(filters):
            f.propagate(imus[i].measure_from_state(S[k, i], t=t), t)
        for m in rel.step_from_states(S[k], t):
            filters[m.i].store_relative(m)
        for fix in gps.step_from_state(S[k, 0], t):
            filters[0].update_gps(fix, t)
        net.broadcast_due(t, lambda j: filters[j].message())
        for msg in net.deliver(t):
            filters[msg.receiver].on_neighbour_message(msg, t)
        pos_err.append([np.linalg.norm(f.X[:3, 4] - S[k, i, 0:3]) for i, f in enumerate(filters)])
    return np.array(pos_err), filters


@pytest.mark.parametrize("cls", [DInEKF, DEKF])
@pytest.mark.parametrize("strategy,delay", [("replay", 0.0), ("replay", 0.1), ("transport", 0.1)])
def test_filters_track_pybullet_truth(flight, cls, strategy, delay):
    err, filters = run_pybullet(flight, cls, strategy, delay)
    assert np.all(np.isfinite(err))
    # smoke-level bound (observed 5-23 cm over the last second); accuracy comparisons
    # belong in the Monte Carlo experiments, not here
    assert err[-len(err) // 4:].max() < 0.3, err[-1]
    for f in filters:
        assert np.all(np.linalg.eigvalsh(f.P) > 0)
    fused = sum(f.stats["fused"] for f in filters[1:])
    assert fused > 0
    if delay > 0:
        assert sum(f.stats["delayed"] for f in filters) > 0
        if strategy == "transport":
            assert all(f.stats["replay_steps"] == 0 for f in filters[1:])
