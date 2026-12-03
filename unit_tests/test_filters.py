"""Tests for estimators/ (DInEKF, DEKF) using the synthetic harness.

Run: `pytest unit_tests/test_filters.py` (about a minute).
"""

import numpy as np
from scipy.spatial.transform import Rotation

import lie
from estimators import DInEKF, DEKF
from synthetic_experiment import SimConfig, simulate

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
    ci = simulate(SimConfig(T=12, fusion="ci", seed=3))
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


def test_dekf_transport_with_delay_near_horizon():
    """Regression: DEKF S4 transport must not read F_k after t_s left the buffer (delay ~ horizon),
    and lazy correction must equal correcting every stored entry immediately."""
    import synthetic_experiment as synthetic

    class EagerDEKF(DEKF):
        def _transport(self, ev):
            out = super()._transport(ev)
            for k in range(len(self.buffer)):       # reading an entry applies pending corrections
                self.buffer[k]
            return out

    cfg = SimConfig(filter="ekf", strategy="transport", delay=0.5, horizon=0.7, T=4, seed=1)
    lazy = simulate(cfg)
    orig = synthetic.DEKF
    synthetic.DEKF = EagerDEKF
    try:
        eager = simulate(cfg)
    finally:
        synthetic.DEKF = orig
    assert lazy.stats[1]["delayed"] > 0 and np.isfinite(lazy.pos_err).all()
    np.testing.assert_allclose(lazy.pos_err, eager.pos_err, atol=1e-9)


def test_inekf_independent_of_world_origin():
    """Translating the whole flight must not change the DInEKF's errors (det-based CI weight);
    the old trace-based weight made them depend on the origin (the S1 anomaly)."""
    from synthetic_experiment import DiamondTrajectory

    def run(offset, criterion):
        cfg = SimConfig(filter="inekf", strategy="ignore", delay=0.2, T=6, seed=2, ci_criterion=criterion)
        traj, off = DiamondTrajectory(), np.array([offset, -offset, 0.0])
        return simulate(cfg, lambda k: [(R, v, p + off) for R, v, p in
                                         (traj.state(i, k * cfg.dt) for i in range(4))]).pos_err

    near, far = run(0.0, "det"), run(10.0, "det")
    np.testing.assert_allclose(near, far, rtol=0.02, atol=5e-3)
    assert np.abs(run(0.0, "trace") - run(10.0, "trace")).max() > 0.05      # the ablation still shows it


# -- centralized baseline and anchor-only ----------------------------------------
def test_centralized_single_drone_matches_filter():
    """With one drone, the centralized filter is the same Kalman filter as the per-drone one."""
    from estimators import CentralizedFilter
    from sensors import IMUMeasurement
    rng = np.random.default_rng(4)
    for cls in (DInEKF, DEKF):
        X0 = rand_X()
        P0 = np.diag(rng.uniform(0.01, 0.1, 9))
        solo = cls(0, X0, P0, 1 / 240, np.eye(6) * 1e-4, gps_cov=np.eye(3) * 0.01)
        solo.initialize(0.0)
        cen = CentralizedFilter([cls(0, X0, P0, 1 / 240, np.eye(6) * 1e-4, gps_cov=np.eye(3) * 0.01)])
        for k in range(1, 60):
            imu = IMUMeasurement(k / 240, rng.normal(size=3), rng.normal(0, 3, size=3))
            solo.propagate(imu, k / 240)
            cen.propagate([imu])
            if k % 10 == 0:
                pos = rng.normal(size=3)
                solo.X, solo.P = solo._gps_update(solo.X, solo.P, pos)
                cen.update_gps(0, pos)
        np.testing.assert_allclose(cen.X[0], solo.X, atol=1e-10)
        np.testing.assert_allclose(cen.P, solo.P, atol=1e-12)


def test_centralized_relative_jacobian_couples_drones():
    """A relative measurement updates both drones and creates cross-covariance between them."""
    from estimators import CentralizedFilter
    from sensors import RelativeMeasurement
    for cls in (DInEKF, DEKF):
        Xi, Xj = rand_X(), rand_X()
        cen = CentralizedFilter([cls(0, Xi, np.eye(9) * 0.1, 1 / 240, np.eye(6) * 1e-4, rel_cov_fn=lambda z: np.eye(3) * 1e-3),
                                 cls(1, Xj, np.eye(9) * 0.1, 1 / 240, np.eye(6) * 1e-4, rel_cov_fn=lambda z: np.eye(3) * 1e-3)])
        z = Xi[:3, :3].T @ (Xj[:3, 4] - Xi[:3, 4]) + 0.05
        cen.update_relative(RelativeMeasurement(0.0, 0.0, 0, 1, z, float(np.linalg.norm(z)), z / np.linalg.norm(z)))
        assert np.abs(cen.P[0:9, 9:18]).max() > 1e-4
        assert not np.allclose(cen.X[0], Xi) and not np.allclose(cen.X[1], Xj)


def test_centralized_noise_free_tracking():
    for flt in ("inekf", "ekf"):
        r = simulate(SimConfig(filter=flt, architecture="centralized", T=4, gyro_nd=1e-7, accel_nd=1e-6,
                               gps_std=1e-4, range_std=1e-4, bearing_std=1e-5, init_att_deg=0, init_pos=0,
                               init_vel=0, anchor_att_deg=0, anchor_pos=0, anchor_vel=0, seed=1))
        assert r.pos_err.max() < 5e-3 and r.att_err.max() < 0.2, flt


def test_centralized_consistent_while_moving():
    """With exact cross-correlations the 9-dof NEES is near its expected value (9), unlike CI (about 2)."""
    for flt in ("inekf", "ekf"):
        r = simulate(SimConfig(filter=flt, architecture="centralized", T=12, seed=3))
        nees = r.nees[r.t > 6].mean()
        assert 3 < nees < 27, (flt, nees)


def test_anchor_only_runs_drone_zero_alone():
    r = simulate(SimConfig(architecture="anchor_only", T=3, seed=1))
    assert np.isfinite(r.pos_err[:, 0]).all() and np.isnan(r.pos_err[:, 1:]).all()
    assert np.isfinite(r.yaw_std[:, 0]).all() and r.pos_err[:, 0].max() < 0.5
    assert len(r.stats) == 1


# -- split covariance intersection -------------------------------------------------
from dataclasses import replace  # noqa: E402


def _split_pair(cls, ind_frac_i, ind_frac_j, seed=5):
    """Two filters with split-CI covariances whose independent layer is a fraction of the total."""
    from comms import NeighbourMessage
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(9, 9)); Pi = A @ A.T * 0.01 + np.eye(9) * 0.01
    B = rng.normal(size=(9, 9)); Pj = B @ B.T * 0.01 + np.eye(9) * 0.01
    Xi, Xj = rand_X(), rand_X()
    f = cls(0, Xi, Pi, 1 / 240, np.eye(6) * 1e-4, rel_cov_fn=lambda z: np.eye(3) * 1e-3, fusion="split_ci")
    f.P = np.stack([Pi, ind_frac_i * Pi])
    msg = NeighbourMessage(1, 0, 0, 0.0, 0.0, Xj, np.stack([Pj, ind_frac_j * Pj]))
    z = Xi[:3, :3].T @ (Xj[:3, 4] - Xi[:3, 4]) + 0.03
    return f, msg, z, Pi, Pj


def test_split_ci_reduces_to_naive_and_ci():
    """All-independent split CI is the naive (independent) update; all-dependent split CI is plain CI."""
    for cls in (DInEKF, DEKF):
        f, msg, z, Pi, Pj = _split_pair(cls, 1.0, 1.0)
        Xs, Ps = f._fuse_neighbour(f.X, f.P, msg, z)
        g = cls(0, f.X, Pi, 1 / 240, np.eye(6) * 1e-4, rel_cov_fn=f.rel_cov_fn, fusion="naive")
        Xn, Pn = g._fuse_neighbour(g.X, g.P, replace(msg, P=Pj), z)
        np.testing.assert_allclose(Xs, Xn, atol=1e-9)
        np.testing.assert_allclose(Ps[0], Pn, atol=1e-10)

        f, msg, z, Pi, Pj = _split_pair(cls, 0.0, 0.0)
        Xs, Ps = f._fuse_neighbour(f.X, f.P, msg, z)
        h = cls(0, f.X, Pi, 1 / 240, np.eye(6) * 1e-4, rel_cov_fn=f.rel_cov_fn, fusion="ci")
        Xc, Pc = h._fuse_neighbour(h.X, h.P, replace(msg, P=Pj), z)
        np.testing.assert_allclose(Xs, Xc, atol=1e-8)
        np.testing.assert_allclose(Ps[0], Pc, atol=1e-9)


def test_split_ci_layers_stay_ordered():
    """A delayed S4 run stays finite, and repeated fusions keep 0 <= P_independent <= P_total."""
    r = simulate(SimConfig(fusion="split_ci", strategy="transport", delay=0.2, T=4, seed=6))
    assert np.isfinite(r.pos_err).all() and np.isfinite(r.nees).all()
    for cls in (DInEKF, DEKF):
        f, msg, z, Pi, Pj = _split_pair(cls, 0.4, 0.6)
        for _ in range(5):
            f.X, f.P = f._fuse_neighbour(f.X, f.P, msg, z)
            dep = f.P[0] - f.P[1]
            assert np.linalg.eigvalsh(f.P[1]).min() > -1e-12
            assert np.linalg.eigvalsh(dep).min() > -1e-10


def test_split_ci_zero_delay_strategies_identical_and_tracks():
    res = [simulate(SimConfig(fusion="split_ci", strategy=s, T=3, seed=2)) for s in ("ignore", "replay", "transport")]
    for r in res[1:]:
        np.testing.assert_allclose(r.pos_err, res[0].pos_err)
    for flt in ("inekf", "ekf"):
        r = simulate(SimConfig(filter=flt, fusion="split_ci", T=4, gyro_nd=1e-7, accel_nd=1e-6, gps_std=1e-4,
                               range_std=1e-4, bearing_std=1e-5, init_att_deg=0, init_pos=0, init_vel=0,
                               anchor_att_deg=0, anchor_pos=0, anchor_vel=0, seed=1))
        assert r.pos_err.max() < 5e-3 and r.att_err.max() < 0.2, flt


# -- chi-square innovation gating ---------------------------------------------------
def test_gps_outlier_gating_modes():
    """A 50 m GPS outlier: ungated it drags the estimate, 'reject' ignores it, 'inflate' moves it only a little."""
    for cls in (DInEKF, DEKF):
        X0 = rand_X()
        steps = {}
        for name, kw in (("off", {}), ("reject", dict(gate_prob=0.999, gate_mode="reject")),
                         ("inflate", dict(gate_prob=0.999))):
            f = cls(0, X0, np.eye(9) * 0.01, 1 / 240, np.eye(6) * 1e-4, gps_cov=np.eye(3) * 0.01, **kw)
            X, _ = f._gps_update(f.X, f.P, X0[:3, 4] + np.array([50.0, 0, 0]))
            steps[name] = np.linalg.norm(X[:3, 4] - X0[:3, 4])
            assert f.stats["gated_gps"] == (0 if name == "off" else 1)
        assert steps["off"] > 2 and steps["reject"] == 0 and steps["inflate"] < 0.5, steps


def test_neighbour_outlier_gating():
    """A neighbour message whose position is 20 m off barely moves the estimate when gated (both fusions)."""
    for cls in (DInEKF, DEKF):
        for fusion in ("ci", "split_ci"):
            f, msg, z, Pi, Pj = _split_pair(cls, 0.5, 0.5)
            if fusion == "ci":
                f.P, msg = Pi, replace(msg, P=Pj)
            f.fusion = fusion
            bad = replace(msg, X_hat=lie.make(msg.X_hat[:3, :3], msg.X_hat[:3, 3], msg.X_hat[:3, 4] + 20.0))
            moved = {}
            for gate in (None, 0.999):
                f.gate_prob, f._gate_thr = gate, (None if gate is None else 16.27)
                X, _ = f._fuse_neighbour(f.X, f.P, bad, z)
                moved[gate] = np.linalg.norm(X[:3, 4] - f.X[:3, 4])
            assert moved[0.999] < 0.1 * moved[None], (cls.name, fusion, moved)


def test_gating_removes_relative_outliers():
    """5% of relative measurements corrupted by 2 m: gating restores the outlier-free accuracy."""
    clean = simulate(SimConfig(T=12, seed=4))
    dirty = simulate(SimConfig(T=12, seed=4, rel_outlier_prob=0.05, gate_prob=0))
    gated = simulate(SimConfig(T=12, seed=4, rel_outlier_prob=0.05))
    assert _rmse(dirty, 6) > 2 * _rmse(clean, 6)
    assert _rmse(gated, 6) < 1.3 * _rmse(clean, 6)
    assert sum(st["gated_neighbour"] for st in gated.stats) > 0
