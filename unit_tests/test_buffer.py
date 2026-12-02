"""Tests for buffer.py: bookkeeping, and S3 replay / S4 transport on PyBullet data.

The two key properties checked with a real right-invariant filter:
  * S3: inserting a delayed GPS fix with `insert_and_replay` gives exactly the
    same state as fusing that fix on time.
  * S4: with zero process noise and no intermediate updates, `apply_correction`
    with invariant transport (Exp(Phi delta), P - Phi dP Phi^T) equals S3 replay,
    because the right-invariant error propagates exactly as e+ = Phi e.
"""

import numpy as np
import pytest

import lie
import sensors
from buffer import Event, HistoryBuffer

DT = 0.1


def filled(n, dt=DT, horizon=1.0, F=None):
    buf = HistoryBuffer(dt, horizon)
    for k in range(n):
        buf.push(k * dt, imu=k, X=np.eye(5) * k, P=np.eye(9) * k,
                 F=None if F is None else F(k))
    return buf


# -- bookkeeping ----------------------------------------------------------------

def test_push_lookup_and_horizon_eviction():
    buf = filled(25, horizon=1.0)                  # capacity = 1.0 / 0.1 + 1 = 11
    assert buf.capacity == 11 and len(buf) == 11
    assert buf.oldest_t == pytest.approx(1.4) and buf.latest.t == pytest.approx(2.4)
    assert buf.index_of(1.3) is None               # evicted
    assert buf.index_of(2.5) is None               # future
    assert buf.index_of(1.4) == 0 and buf.index_of(2.4) == 10
    assert buf.index_of(2.0 + 0.04) == 6           # nearest tick within dt/2
    assert buf.index_of(2.04, tol=0.01) is None
    assert buf.get(2.0).imu == 20 and buf[6].imu == 20


def test_push_rejects_non_consecutive_ticks():
    buf = filled(3)
    with pytest.raises(ValueError):
        buf.push(5 * DT, None, np.eye(5), np.eye(9))
    with pytest.raises(ValueError):
        buf.push(2 * DT, None, np.eye(5), np.eye(9))


def test_states_are_copied():
    buf = HistoryBuffer(DT, 1.0)
    X, P = np.eye(5), np.eye(9)
    buf.push(0.0, None, X, P)
    X[:] = 3.0
    P[:] = 3.0
    np.testing.assert_array_equal(buf.latest.X_prior, np.eye(5))
    np.testing.assert_array_equal(buf.latest.X_post, np.eye(5))
    assert buf.latest.X_post is not buf.latest.X_prior


def test_record_update_and_events_between():
    buf = filled(6)
    buf.record_update(Event("gps", 0.5, "a"), np.eye(5) * 9, np.eye(9) * 9)
    np.testing.assert_array_equal(buf.latest.X_post, np.eye(5) * 9)
    np.testing.assert_array_equal(buf.latest.X_prior, np.eye(5) * 5)   # prior untouched
    buf[2].events.append(Event("mag", 0.2, "b"))
    assert [e.data for e in buf.events_between(0.2, 0.5)] == ["a"]     # start exclusive
    assert [e.data for e in buf.events_between(0.1, 0.5)] == ["b", "a"]


def test_relative_store_and_trim():
    buf = HistoryBuffer(DT, horizon=0.5)          # capacity 6
    for k in range(10):
        buf.push(k * DT, None, np.eye(5), np.eye(9))
        buf.store_relative(1, k * DT, f"z1@{k}")
    assert buf.latest_relative(1) == "z1@9" and buf.latest_relative(3) is None
    assert buf.find_relative(1, 0.71, tol=0.02) == "z1@7"
    assert buf.find_relative(1, 0.75, tol=0.02) is None
    assert buf.find_relative(1, 0.2, tol=0.05) is None   # trimmed with the horizon
    assert buf.find_relative(1, 0.4, tol=0.01) == "z1@4"


def test_transition_product_order():
    rng = np.random.default_rng(0)
    Fs = [rng.normal(size=(9, 9)) for _ in range(6)]
    buf = filled(6, F=lambda k: Fs[k])
    np.testing.assert_allclose(buf.transition_product(2), Fs[5] @ Fs[4] @ Fs[3])
    np.testing.assert_array_equal(buf.transition_product(5), np.eye(9))   # empty product
    buf2 = filled(4)
    with pytest.raises(ValueError):
        buf2.transition_product(0)


def test_stale_event_returns_none():
    buf = filled(25, horizon=1.0)
    upd = lambda X, P, ev: (X, P)
    assert buf.insert_and_replay(Event("gps", 0.5, None), None, upd) is None
    assert buf.apply_correction(Event("gps", 0.5, None), None, None, None) is None


# -- a minimal right-invariant filter on PyBullet data ---------------------------

GPS_R = np.eye(3) * 0.05 ** 2


def make_fns(noise_psd):
    def propagate_fn(X, P, imu, dt):
        F = lie.Phi(dt)
        Xn = lie.propagate(X, imu.gyro, imu.accel, dt)
        Q = lie.process_noise(X, dt, noise_psd) if noise_psd is not None else 0.0
        return Xn, F @ P @ F.T + Q, F

    def update_fn(X, P, ev):
        y_hat, H = lie.gps_model(X)
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + GPS_R)
        IKH = np.eye(9) - K @ H
        return lie.right_correct(X, K @ (ev.data - y_hat)), IKH @ P @ IKH.T + K @ GPS_R @ K.T

    return propagate_fn, update_fn


@pytest.fixture(scope="module")
def sim(flight):
    """Noisy IMU samples, GPS fixes and initial state for drone 0 of the shared flight."""
    imu = sensors.IMU(flight.dt, 0.005, 0.05, seed=0)
    s = flight.states[:, 0]
    imus = [imu.measure_from_state(s[k], t=flight.t[k]) for k in range(len(flight.t))]
    rng = np.random.default_rng(1)
    gps = {k: s[k, 0:3] + rng.normal(0, 0.05, 3) for k in range(len(flight.t))}
    X0 = lie.right_correct(lie.make(sensors.quat_to_rot(s[0, 3:7]), s[0, 10:13], s[0, 0:3]),
                           np.r_[0.05, -0.03, 0.02, 0.1, 0.1, -0.1, 0.2, -0.1, 0.1])
    P0 = np.diag([0.05] * 3 + [0.1] * 3 + [0.2] * 3) ** 2
    return flight, imus, gps, X0, P0, imu.noise_psd()


def run_filter(sim, gps_ticks, arrival, strategy="S3", n_steps=150, horizon=1.0,
               with_noise=True):
    """Run one drone; GPS fix sampled at tick k is fused at tick arrival[k].

    strategy: 'S3' (insert_and_replay) or 'S4' (apply_correction, invariant transport).
    """
    flight, imus, gps, X, P, psd = sim
    prop, upd = make_fns(psd if with_noise else None)
    buf = HistoryBuffer(flight.dt, horizon)
    buf.push(flight.t[0], imus[0], X, P)
    due = {}
    for k in gps_ticks:
        due.setdefault(arrival[k], []).append(Event("gps", flight.t[k], gps[k],
                                                    t_received=flight.t[arrival[k]]))
    for n in range(1, n_steps + 1):
        X, P, F = prop(X, P, imus[n], flight.dt)
        buf.push(flight.t[n], imus[n], X, P, F)
        for ev in due.get(n, []):
            if buf.index_of(ev.t_meas) == len(buf) - 1:          # on time
                X, P = upd(X, P, ev)
                buf.record_update(ev, X, P)
            elif strategy == "S3":
                X, P = buf.insert_and_replay(ev, prop, upd)
            else:
                e = buf.get(ev.t_meas)
                Xs_post, Ps_post = upd(e.X_post, e.P_post, ev)
                delta = lie.right_error(e.X_post, Xs_post)
                dP, t_s = e.P_post - Ps_post, e.t

                def correct_fn(Xk, Pk, t_k):
                    Fk = lie.Phi(t_k - t_s)
                    return lie.right_correct(Xk, Fk @ delta), Pk - Fk @ dP @ Fk.T

                X, P = buf.apply_correction(ev, Xs_post, Ps_post, correct_fn)
    return X, P, buf


def assert_same(a, b, atol=1e-9):
    np.testing.assert_allclose(a[0], b[0], atol=atol)
    np.testing.assert_allclose(a[1], b[1], atol=atol)


def test_filter_sanity(sim):
    """The GPS-aided filter converges toward truth, so the comparisons are meaningful."""
    flight = sim[0]
    ticks = range(5, 150, 5)
    X, P, _ = run_filter(sim, ticks, {k: k for k in ticks})
    s = flight.states[150, 0]
    assert np.linalg.norm(X[:3, 4] - s[0:3]) < 0.1
    assert np.linalg.norm(X[:3, 3] - s[10:13]) < 0.3
    assert np.all(np.linalg.eigvalsh(P) > 0)


def test_s3_replay_equals_on_time_fusion(sim):
    ticks = list(range(5, 139, 5))                                   # all arrive by step 150
    on_time = run_filter(sim, ticks, {k: k for k in ticks})
    delayed = run_filter(sim, ticks, {k: k + 12 for k in ticks})   # 0.25 s delay
    assert_same(on_time[:2], delayed[:2])
    # history was rewritten: a mid-horizon entry also matches the on-time run
    t_mid = on_time[2].latest.t - 0.5
    assert_same((on_time[2].get(t_mid).X_post, on_time[2].get(t_mid).P_post),
                (delayed[2].get(t_mid).X_post, delayed[2].get(t_mid).P_post))


def test_s3_handles_out_of_order_arrivals(sim):
    ticks = [100, 110, 120]
    on_time = run_filter(sim, ticks, {k: k for k in ticks})
    shuffled = run_filter(sim, ticks, {100: 140, 110: 125, 120: 130})
    assert_same(on_time[:2], shuffled[:2])


def test_s3_drops_fixes_older_than_horizon(sim):
    no_gps = run_filter(sim, [], {})
    # 1.5 s delay > 1.0 s horizon: fix must be ignored (insert_and_replay -> None)
    flight, imus, gps, X, P, psd = sim
    prop, upd = make_fns(psd)
    buf = HistoryBuffer(flight.dt, 1.0)
    buf.push(flight.t[0], imus[0], X, P)
    for n in range(1, 151):
        X, P, F = prop(X, P, imus[n], flight.dt)
        buf.push(flight.t[n], imus[n], X, P, F)
    assert buf.insert_and_replay(Event("gps", flight.t[150 - 72], gps[78]), prop, upd) is None
    assert_same((X, P), no_gps[:2])


def test_s4_transport_equals_replay_without_process_noise(sim):
    ticks = [60, 100]
    arrival = {60: 75, 100: 120}                  # no overlap: no intermediate updates
    s3 = run_filter(sim, ticks, arrival, "S3", with_noise=False)
    s4 = run_filter(sim, ticks, arrival, "S4", with_noise=False)
    assert_same(s3[:2], s4[:2], atol=1e-8)
    # every later entry was corrected, priors included
    t_mid = s3[2].latest.t - 0.1
    np.testing.assert_allclose(s3[2].get(t_mid).X_prior, s4[2].get(t_mid).X_prior, atol=1e-8)


def test_s4_close_to_replay_with_process_noise(sim):
    """With Q != 0 transport is approximate, but should stay close to replay."""
    ticks = [60, 100]
    arrival = {60: 75, 100: 120}
    s3 = run_filter(sim, ticks, arrival, "S3")
    s4 = run_filter(sim, ticks, arrival, "S4")
    assert np.linalg.norm(lie.right_error(s3[0], s4[0])) < 1e-2
    assert np.all(np.linalg.eigvalsh(s4[1]) > 0)
