"""Tests for estimators/ (DInEKF, DEKF) using the synthetic harness.

Run: `pytest unit_tests/test_filters.py` (about a minute).
"""

import numpy as np
import pytest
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


def test_transport_replays_out_of_sequence_messages():
    """Regression: with jitter > broadcast period messages arrive out of order; S4 must replay those
    (transporting them would subtract a covariance reduction twice and break positive definiteness)."""
    import synthetic_experiment as se

    seen = []
    orig = se.simulate

    for flt in ("inekf", "ekf"):
        cfg = SimConfig(filter=flt, strategy="transport", delay=0.2, jitter=0.3, T=5, seed=0)
        with np.errstate(all="raise"):
            r = orig(cfg)
        assert np.isfinite(r.pos_err).all() and np.isfinite(r.yaw_std).all()
        seen.append(sum(st["oosm_replays"] for st in r.stats))
    assert all(n > 0 for n in seen)


# -- motion-capture pose anchor (anchor_sensor = 'pose') ---------------------------
def _pose_data(X):
    return np.concatenate([X[:3, 4], X[:3, :3].ravel()])


def test_pose_jacobian_matches_numerical():
    """Position + attitude innovation is linear in each filter's own error with the stated H."""
    for cls in (DInEKF, DEKF):
        f = make(cls)
        X_hat = f.X.copy()
        r0, H = f._anchor_model(X_hat, _pose_data(X_hat))
        np.testing.assert_allclose(r0, 0, atol=1e-12)
        J = num_jac(lambda e: f._anchor_model(X_hat, _pose_data(f._retract(X_hat, e)))[0], 9)
        np.testing.assert_allclose(J, H, atol=1e-6)


def test_pose_update_corrects_heading():
    """A single pose fix removes most of a large yaw error (GPS alone cannot, at rest)."""
    for cls in (DInEKF, DEKF):
        X_true = rand_X()
        X_hat = lie.make(lie.so3_exp([0, 0, 0.6]) @ X_true[:3, :3], X_true[:3, 3], X_true[:3, 4])
        f = cls(0, X_hat, np.eye(9) * 0.5, 1 / 240, np.eye(6) * 1e-4,
                gps_cov=np.diag([1e-4] * 3 + [np.deg2rad(0.5) ** 2] * 3))
        f.X, f.P = f._gps_update(f.X, f.P, _pose_data(X_true))
        assert np.linalg.norm(lie.so3_log(f.X[:3, :3] @ X_true[:3, :3].T)) < 0.02


def test_pose_sensor_noise_and_centralized():
    from estimators import CentralizedFilter
    from sensors import PoseSensor
    s = PoseSensor(100, 0.002, 0.01, seed=0)
    assert s.covariance().shape == (6, 6)
    R = Rotation.random(random_state=1).as_matrix()
    errs = np.array([lie.so3_log(s.sample(np.zeros(3), 0.0, R).R @ R.T) for _ in range(4000)])
    np.testing.assert_allclose(errs.std(axis=0), 0.01, rtol=0.08)
    for cls in (DInEKF, DEKF):                     # the centralized filter fuses the same 12-vector identically
        X0, X_true = rand_X(), rand_X()
        cov = s.covariance()
        solo = cls(0, X0, np.eye(9) * 0.1, 1 / 240, np.eye(6) * 1e-4, gps_cov=cov)
        cen = CentralizedFilter([cls(0, X0, np.eye(9) * 0.1, 1 / 240, np.eye(6) * 1e-4, gps_cov=cov)])
        solo.X, solo.P = solo._gps_update(solo.X, solo.P, _pose_data(X_true))
        cen.update_gps(0, _pose_data(X_true))
        np.testing.assert_allclose(cen.X[0], solo.X, atol=1e-10)


def test_pose_anchor_observes_heading_at_hover():
    """At hover GPS leaves the anchor's yaw unobservable; a pose sensor pins it."""
    # noisy IMU (~12x BMI088) so the unobserved yaw sigma visibly grows within 4 s
    r = {sen: simulate(SimConfig(hover=True, T=4, anchor_att_deg=10.0, anchor_sensor=sen, seed=0,
                                 gyro_nd=0.003, accel_nd=0.03))
         for sen in ("gps", "pose")}
    late = r["gps"].t > 2
    gps_std, pose_std = r["gps"].yaw_std[:, 0], r["pose"].yaw_std[:, 0]           # rad
    assert gps_std[-1] > 1.3 * gps_std[late][0]                                   # GPS: yaw sigma keeps growing
    assert pose_std[late].max() < 0.005                                           # pose: pinned (< 0.3 deg)
    assert np.abs(r["pose"].yaw_err[late, 0]).mean() < 0.2 * np.abs(r["gps"].yaw_err[late, 0]).mean()


def test_position_covariance_is_world_frame():
    """Fig. 5 ellipses use H P H^T with H = the filter's own GPS Jacobian. Check that this is the covariance of the
    world-frame position: sample errors e ~ N(0, P), map them to true states with the filter's own retraction, and
    compare the spread of the resulting world positions. The pose is far from the origin and rotated, so a
    body-frame or attitude-blind covariance would fail."""
    rng = np.random.default_rng(3)
    R0 = Rotation.from_euler("zyx", [70, 20, -15], degrees=True).as_matrix()
    X0 = lie.make(R0, np.array([0.5, -0.2, 0.1]), np.array([3.0, -2.0, 1.5]))
    A = rng.normal(size=(9, 9))
    P = (A @ A.T / 9 + np.diag([4, 4, 4, 1, 1, 1, 1, 1, 1])) * 1e-4      # attitude terms dominate the cross-terms
    for cls in (DInEKF, DEKF):
        f = cls(0, X0.copy(), P.copy(), 1 / 240, np.eye(6) * 1e-4, gps_cov=np.eye(3) * 0.01,
                rel_cov_fn=lambda z: np.eye(3) * 1e-3)
        H = f._gps_model(f.X)[1]
        predicted = H @ f.cov @ H.T
        e = rng.multivariate_normal(np.zeros(9), P, size=40000)
        p = np.array([f._retract(f.X, ei)[:3, 4] for ei in e])
        sampled = np.cov(p.T)
        assert np.linalg.norm(sampled - predicted) / np.linalg.norm(predicted) < 0.03, cls.__name__
        body = R0.T @ predicted @ R0              # the same covariance expressed in the body frame: must not match
        assert np.linalg.norm(sampled - body) / np.linalg.norm(predicted) > 0.1, cls.__name__
        if cls is DInEKF:                         # without the -[p]x attitude coupling the ellipse would be wrong
            naive = P[6:9, 6:9]
            assert np.linalg.norm(sampled - naive) / np.linalg.norm(sampled) > 0.3


@pytest.mark.parametrize("topology", ["chain", "ring", "star", "complete"])
def test_every_topology_tracks_with_delay(topology):
    from synthetic_experiment import simulate
    r = simulate(SimConfig(topology=topology, strategy="transport", delay=0.2, T=8.0, seed=1))
    late = r.t > 4.0
    assert np.all(np.isfinite(r.pos_err))
    assert np.sqrt(np.mean(r.pos_err[late, 1:] ** 2)) < 0.5
    with pytest.raises(ValueError):
        simulate(SimConfig(topology="tree", T=0.1))


def test_isolated_architecture_is_non_cooperative():
    """'isolated': every drone runs its filter but nothing is shared. Drone 0 keeps GPS, the followers dead-reckon:
    no messages are sent, and their error and predicted position uncertainty grow far beyond the cooperative
    run's on the same seed."""
    iso = simulate(SimConfig(architecture="isolated", T=6, seed=5), record=True)
    coop = simulate(SimConfig(architecture="distributed", T=6, seed=5), record=True)
    assert iso.net_stats.sent == 0 and coop.net_stats.sent > 0
    assert np.all(np.isfinite(iso.pos_err))
    assert iso.pos_err[-1, 0] < 0.5                                   # the anchor is unaffected
    assert iso.pos_err[-1, 1:].min() > 5 * coop.pos_err[-1, 1:].max()
    sig = lambda r: np.sqrt(np.trace(r.pos_cov[-1], axis1=1, axis2=2))  # noqa: E731  per-drone position 1-sigma
    assert sig(iso)[1:].min() > 5 * sig(coop)[1:].max()               # the filter knows it is lost


# -- COTS sensor defaults, correlated GNSS error, formation-relative error -----------
def test_gps_gauss_markov_error():
    """gm_std = 0 leaves the white draws unchanged; with gm_std > 0 the error is slowly varying, with the
    requested steady-state std and a lag correlation of about exp(-dt / tau)."""
    from sensors import GPS
    p = np.zeros(3)
    rng = np.random.default_rng(4)                       # the draws the white-only model has always used
    white = [rng.normal(0.0, np.full(3, 0.3)) for _ in range(5)]
    g0 = GPS(10, 0.3, seed=4, gm_std=0.0)
    assert np.allclose([g0.sample(p, 0.1 * k).pos for k in range(5)], white)
    g = GPS(10, 0.0, seed=5, gm_std=2.0, gm_tau=60.0)
    e = np.array([g.sample(p, 0.1 * k).pos for k in range(60000)])[:, 0]     # 6000 s
    assert abs(e.std() - 2.0) < 0.3
    lag = 100                                                                  # 10 s
    rho = np.corrcoef(e[:-lag], e[lag:])[0, 1]
    assert abs(rho - np.exp(-10 / 60)) < 0.1
    assert np.allclose(np.diag(GPS(10, 0.3, gm_std=2.0).covariance()), 0.3 ** 2 + 2.0 ** 2)


def test_relative_error_ignores_common_offset():
    """rel_err measures the formation geometry: zero for the anchor, and no larger than the absolute errors."""
    r = simulate(SimConfig(T=3, seed=2, gps_std=1.0))
    assert np.allclose(r.rel_err[:, 0], 0.0)
    assert np.all(r.rel_err[:, 1:] <= r.pos_err[:, 1:] + r.pos_err[:, :1] + 1e-9)
