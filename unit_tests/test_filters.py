"""Tests for estimators/ (DInEKF, DEKF) using the synthetic harness.

Run: `pytest unit_tests/test_filters.py` (about a minute).
"""

import numpy as np
from scipy.spatial.transform import Rotation

import lie
from estimators import DInEKF, DEKF
from synthetic import SimConfig, simulate

RNG = np.random.default_rng(0)


def rand_X():
    return lie.make(Rotation.random(random_state=int(RNG.integers(1e9))).as_matrix(),
                    RNG.normal(size=3), RNG.normal(size=3))


def make(cls, X=None):
    return cls(0, rand_X() if X is None else X, np.eye(9), 1 / 240, np.eye(6) * 1e-4,
               gps_cov=np.eye(3) * 0.01, rel_cov_fn=lambda z: np.eye(3) * 1e-3)


def num_jac(f, n, h=1e-6):
    return np.column_stack([(f(h * np.eye(n)[k]) - f(-h * np.eye(n)[k])) / (2 * h)
                            for k in range(n)])


# -- geometry ------------------------------------------------------------------
def test_transition_jacobians():
    """F maps a small initial error to the error after one IMU step (both filters)."""
    dt = 1 / 240
    for cls in (DInEKF, DEKF):
        f = make(cls)
        X, w, a = f.X, RNG.normal(size=3), RNG.normal(0, 5, size=3)
        F, _ = f._transition(X, w, a, dt)
        Xn = lie.propagate(X, w, a, dt)

        def step(e):
            Xt = f._retract(X, e)                 # truth = retract(estimate, e)
            return f._error(Xn, lie.propagate(Xt, w, a, dt))
        assert np.allclose(num_jac(step, 9), F, atol=1e-6), cls.name


def test_measurement_jacobians():
    for cls in (DInEKF, DEKF):
        f = make(cls)
        Xi, Xj = rand_X(), rand_X()
        y, Hi, Hj = f._relative_model(Xi, Xj)

        def h(Xa, Xb):
            return Xa[:3, :3].T @ (Xb[:3, 4] - Xa[:3, 4])
        assert np.allclose(h(Xi, Xj), y)
        assert np.allclose(num_jac(lambda e: h(f._retract(Xi, e), Xj), 9), Hi, atol=1e-6)
        assert np.allclose(num_jac(lambda e: h(Xi, f._retract(Xj, e)), 9), Hj, atol=1e-6)
        yg, Hg = f._gps_model(Xi)
        assert np.allclose(num_jac(lambda e: f._retract(Xi, e)[:3, 4], 9), Hg, atol=1e-6)


def test_retract_error_roundtrip():
    for cls in (DInEKF, DEKF):
        f = make(cls)
        X, e = rand_X(), RNG.normal(0, 0.3, 9)
        assert np.allclose(f._error(X, f._retract(X, e)), e, atol=1e-9)


# -- whole pipeline -------------------------------------------------------------
def _rmse(r, t0, cols=slice(1, 4)):
    last = r.t > t0
    return np.sqrt((r.pos_err[last, cols] ** 2).mean())


def test_noise_free_tracking():
    """Tiny noise and exact initialisation: estimates stay on the truth."""
    for flt in ("inekf", "ekf"):
        r = simulate(SimConfig(filter=flt, T=4, gyro_nd=1e-7, accel_nd=1e-6, gps_std=1e-4,
                               range_std=1e-4, bearing_std=1e-5, init_att_deg=0,
                               init_pos=0, init_vel=0, anchor_att_deg=0, anchor_pos=0,
                               anchor_vel=0, seed=1))
        assert r.pos_err.max() < 5e-3 and r.att_err.max() < 0.2, flt


def test_zero_delay_strategies_identical():
    res = [simulate(SimConfig(strategy=s, T=3, seed=2)) for s in ("ignore", "discard", "replay", "transport")]
    for r in res[1:]:
        assert np.allclose(r.pos_err, res[0].pos_err)


def test_convergence_and_ci_consistency():
    """Followers converge from 0.3 m / 5 deg errors; CI stays consistent; naive fusion
    on the cycle graph becomes overconfident (double counting)."""
    ci = simulate(SimConfig(T=12, seed=3))
    naive = simulate(SimConfig(T=12, fusion="naive", seed=3))
    last = ci.t > 6
    assert _rmse(ci, 6) < 0.2
    assert ci.nees_pos[last, 1:].mean() < 3.0 * 2        # not overconfident (CI is conservative)
    assert naive.nees_pos[last, 1:].mean() > 10 * ci.nees_pos[last, 1:].mean()


def test_delay_strategies():
    """At 200 ms: S3/S4 beat S1; S4 tracks S3; S4 does no re-propagation."""
    out = {}
    for s in ("ignore", "replay", "transport"):
        out[s] = simulate(SimConfig(strategy=s, delay=0.2, T=12, seed=4))
    e = {s: _rmse(r, 6) for s, r in out.items()}
    assert e["replay"] < 0.6 * e["ignore"] and e["transport"] < 0.6 * e["ignore"], e
    assert abs(e["transport"] - e["replay"]) < 0.1 * e["replay"], e
    assert out["transport"].stats[1]["replay_steps"] == 0
    assert out["replay"].stats[1]["replay_steps"] > 0
    assert out["transport"].stats[1]["delayed"] > 0


def test_large_initial_yaw_error_inekf():
    """InEKF followers recover from a 170 deg initial yaw error to the same steady-state
    attitude accuracy as an unperturbed run (geometry-limited at ~4-5 deg here)."""
    base = simulate(SimConfig(filter="inekf", T=25, seed=0))
    r = simulate(SimConfig(filter="inekf", init_yaw_deg=170, T=25, seed=0))
    late = r.t > 20
    assert r.att_err[r.t < 1, 1:].max() > 90                 # the error really was large
    assert r.att_err[late, 1:].mean() < 1.5 * base.att_err[late, 1:].mean() + 1.0
