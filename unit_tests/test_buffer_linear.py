"""Tests for buffer.py with a LINEAR Kalman filter (run: `pytest test_buffer_linear.py`).

A 1-D constant-velocity model with position measurements, where the right
answers are known exactly:

  * S3 replay of a delayed measurement must equal processing it on time.
  * S4 transport (Larsen) must equal replay when no other update occurs in the
    delay window, including several delayed messages in a row. It differs
    (slightly) when intermediate updates exist.

The same properties on the nonlinear SE_2(3) filter with PyBullet data are in
test_buffer.py.
"""

import numpy as np

from buffer import HistoryBuffer, Event

DT = 0.01
F = np.array([[1.0, DT], [0.0, 1.0]])
Q = np.diag([1e-6, 1e-4])
H = np.array([[1.0, 0.0]])
RM = np.array([[0.04]])


def propagate(x, P, imu, dt):
    return F @ x + np.array([0.0, imu * dt]), F @ P @ F.T + Q, F


def update(x, P, ev):
    S = H @ P @ H.T + RM
    K = P @ H.T / S
    x = x + (K * (ev.data - H @ x)).ravel()
    P = (np.eye(2) - K @ H) @ P
    return x, P


def make_run(seed=0, N=200):
    rng = np.random.default_rng(seed)
    acc = rng.normal(0, 1, N)                         # "IMU" input
    z = np.cumsum(np.cumsum(acc) * DT) * DT + rng.normal(0, 0.2, N)
    return acc, z


def filter_run(acc, measurements, delayed=(), strategy='replay', horizon=0.5):
    """measurements: {tick: z} applied on time. delayed: [(tick_meas, tick_arrive, z)]."""
    buf = HistoryBuffer(DT, horizon)
    x, P = np.zeros(2), np.eye(2)
    buf.push(0.0, None, x, P)
    arrivals = {}
    for km, ka, zz in delayed:
        arrivals.setdefault(ka, []).append((km, zz))
    for k in range(1, len(acc)):
        x, P, Fk = propagate(x, P, acc[k], DT)
        buf.push(k * DT, acc[k], x, P, F=Fk)
        if k in measurements:
            ev = Event('pos', k * DT, measurements[k])
            x, P = update(x, P, ev)
            buf.record_update(ev, x, P)
        for km, zz in arrivals.get(k, []):
            ev = Event('pos', km * DT, zz, t_received=k * DT)
            if strategy == 'replay':
                x, P = buf.insert_and_replay(ev, propagate, update)
            else:                                     # Larsen transport, linear version
                e0 = buf.get(km * DT)
                x0p, P0p = update(e0.X_post, e0.P_post, ev)
                dx, dP = x0p - e0.X_post, e0.P_post - P0p
                tick0 = km                                 # absolute tick of t_s

                def correct(X, Pk, tk, dx=dx, dP=dP, tick0=tick0):
                    Phi = np.linalg.matrix_power(F, int(round(tk / DT)) - tick0)
                    return X + Phi @ dx, Pk - Phi @ dP @ Phi.T
                x, P = buf.apply_correction(ev, x0p, P0p, correct)
    return x, P


def test_replay_equals_on_time():
    acc, z = make_run()
    on_time = {k: z[k] for k in range(5, 200, 5)}
    x_ref, P_ref = filter_run(acc, on_time)
    late = {k: v for k, v in on_time.items() if k % 20 != 0}
    delayed = [(k, k + 13, z[k]) for k in on_time if k % 20 == 0 and k + 13 < 200]
    x, P = filter_run(acc, late, delayed, 'replay')
    assert np.allclose(x, x_ref) and np.allclose(P, P_ref)


def test_transport_equals_replay_without_intermediate_updates():
    acc, z = make_run(1)
    # only delayed measurements, spaced so windows never overlap
    delayed = [(k, k + 10, z[k]) for k in range(10, 190, 15)]
    xr, Pr = filter_run(acc, {}, delayed, 'replay')
    xt, Pt = filter_run(acc, {}, delayed, 'transport')
    assert np.allclose(xr, xt, atol=1e-12) and np.allclose(Pr, Pt, atol=1e-12)


def test_transport_with_overlapping_delays():
    """Several delayed messages whose windows overlap, still no on-time updates."""
    acc, z = make_run(2)
    delayed = [(k, k + 25, z[k]) for k in range(10, 170, 8)]
    xr, Pr = filter_run(acc, {}, delayed, 'replay')
    xt, Pt = filter_run(acc, {}, delayed, 'transport')
    assert np.allclose(xr, xt, atol=1e-10) and np.allclose(Pr, Pt, atol=1e-10)


def test_transport_approximate_with_intermediate_updates():
    acc, z = make_run(3)
    on_time = {k: z[k] for k in range(3, 200, 3)}
    delayed = [(k, k + 12, z[k]) for k in range(10, 180, 20)]
    xr, _ = filter_run(acc, on_time, delayed, 'replay')
    xt, _ = filter_run(acc, on_time, delayed, 'transport')
    gap = np.abs(xr - xt).max()
    assert 0 < gap < 0.05, gap


def test_horizon_and_lookup():
    buf = HistoryBuffer(DT, horizon=0.1)              # 11 entries
    for k in range(50):
        buf.push(k * DT, None, np.zeros(2), np.eye(2))
    assert len(buf) == 11 and abs(buf.oldest_t - 0.39) < 1e-12
    assert buf.get(0.30) is None                      # older than horizon
    assert buf.get(0.45).t == 0.45
    assert buf.get(0.4549) is not None and buf.get(0.4549, tol=1e-6) is None
    assert buf.insert_and_replay(Event('x', 0.2, 0), propagate, update) is None
    try:
        buf.push(0.60, None, np.zeros(2), np.eye(2))  # skipped ticks
        assert False
    except ValueError:
        pass


def test_relative_store_and_events_between():
    buf = HistoryBuffer(DT, horizon=0.2)
    for k in range(30):
        t = k * DT
        buf.push(t, None, np.zeros(2), np.eye(2))
        if k % 5 == 0:
            buf.store_relative(1, t, f"z1@{k}")
            buf.record_update(Event('gps', t, None), np.zeros(2), np.eye(2))
    assert buf.find_relative(1, 0.20, tol=0.005) == "z1@20"
    assert buf.find_relative(1, 0.22, tol=0.005) is None
    assert buf.find_relative(1, 0.05, tol=0.005) is None   # trimmed with the horizon
    assert buf.latest_relative(1) == "z1@25"
    assert len(buf.events_between(0.10, 0.25)) == 3        # ticks 15, 20, 25


def test_lazy_equals_eager_history():
    """After several S4 corrections, every stored entry equals the S3 (replay) history."""
    acc, z = make_run(4)
    delayed = [(k, k + 20, z[k]) for k in range(10, 150, 6)]
    hist = {}
    for strat in ('replay', 'transport'):
        buf_holder = {}
        orig = HistoryBuffer.__init__

        def capture(self, *a, **kw):
            orig(self, *a, **kw)
            buf_holder['b'] = self
        HistoryBuffer.__init__ = capture
        try:
            filter_run(acc, {}, delayed, strat, horizon=0.5)
        finally:
            HistoryBuffer.__init__ = orig
        b = buf_holder['b']
        hist[strat] = [(b[k].X_post.copy(), b[k].P_post.copy()) for k in range(len(b))]
    for (xr, Pr), (xt, Pt) in zip(hist['replay'], hist['transport']):
        assert np.allclose(xr, xt, atol=1e-10) and np.allclose(Pr, Pt, atol=1e-10)


def test_transition_product():
    acc, _ = make_run()
    buf = HistoryBuffer(DT, 1.0)
    x, P = np.zeros(2), np.eye(2)
    buf.push(0.0, None, x, P)
    for k in range(1, 20):
        x, P, Fk = propagate(x, P, acc[k], DT)
        buf.push(k * DT, acc[k], x, P, F=Fk)
    assert np.allclose(buf.transition_product(4), np.linalg.matrix_power(F, 15))
