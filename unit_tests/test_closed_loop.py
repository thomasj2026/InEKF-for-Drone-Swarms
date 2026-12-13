"""Tests for closed_loop_experiment.py: displacement set-points, config checks, closed-loop flights and the runner."""

import numpy as np
import pytest

import closed_loop_experiment as cl
import lie
from synthetic_experiment import DiamondTrajectory


class _Swarm:
    """Stand-in for Swarm: filters with a given state and a table of relative measurements."""

    def __init__(self, X, latest_rel):
        self.filters = [type("F", (), {"X": x})() for x in X]
        self.latest_rel = latest_rel


def _exact(traj, t, yaw_err=0.0):
    """Estimates equal to truth (follower yaw off by yaw_err) and noise-free relative measurements."""
    refs = [traj.state(i, t) for i in range(4)]
    X = []
    for i, (R, v, p) in enumerate(refs):
        R_hat = lie.so3_exp(np.array([0, 0, yaw_err if i else 0.0])) @ R
        X.append(lie.make(R_hat, v, p))
    rel = {(i, j): refs[i][0].T @ (refs[j][2] - refs[i][2]) for i in range(4) for j in cl.NEIGHBOURS[i]}
    return refs, X, rel


def test_displacement_targets_hold_an_exact_formation():
    traj = DiamondTrajectory()
    refs, X, rel = _exact(traj, 1.3)
    cfg = cl.make_cfg({"control": "displacement"}, 0)
    targets = cl._targets(cfg, _Swarm(X, rel), refs)
    for i in range(4):
        np.testing.assert_allclose(targets[i], refs[i][2], atol=1e-12)


def test_displacement_targets_pull_a_displaced_follower_back():
    traj = DiamondTrajectory()
    refs, X, rel = _exact(traj, 0.7)
    shift = np.array([0.2, -0.1, 0.05])                  # drone 2 is off its slot; its estimate knows it
    R2, v2, p2 = refs[2]
    X[2] = lie.make(R2, v2, p2 + shift)
    for j in cl.NEIGHBOURS[2]:
        rel[(2, j)] = R2.T @ (refs[j][2] - (p2 + shift))
    targets = cl._targets(cl.make_cfg({}, 0), _Swarm(X, rel), refs)
    np.testing.assert_allclose(targets[2], p2, atol=1e-12)


def test_yaw_error_rotates_the_displacement_command():
    traj = DiamondTrajectory(hover=True)
    refs, X, rel = _exact(traj, 0.0, yaw_err=np.pi / 2)
    targets = cl._targets(cl.make_cfg({}, 0), _Swarm(X, rel), refs)
    assert np.linalg.norm(targets[1] - refs[1][2]) > 0.3   # a 90 deg yaw error sends the follower the wrong way
    np.testing.assert_allclose(targets[0], refs[0][2])     # the anchor tracks the path regardless


def test_config_checks():
    with pytest.raises(ValueError):
        cl.make_cfg({"control": "nope"}, 0)
    with pytest.raises(ValueError):
        cl.make_cfg({"architecture": "centralized"}, 0)
    assert cl.make_cfg({"delay": 0.5, "jitter": 0.4}, 0).horizon >= 0.9 - 1e-9
    assert len(cl.SWEEPS["closed_loop"]) == 6 + 72


@pytest.mark.parametrize("control", cl.CONTROL_MODES)
def test_closed_loop_flight_holds_formation(control):
    cfg = cl.make_cfg({"control": control, "T": 3.0, "warmup": 1.0, "delay": 0.1, "init_pos": 0.05,
                       "init_att_deg": 1.0, "init_vel": 0.05}, 0)
    r = cl.simulate_closed_loop(cfg)
    assert not np.isfinite(r["crash_t"])
    assert r["form_err"].shape == (len(r["t"]), 4) and np.isfinite(r["form_err"]).all()
    assert r["form_err"].max() < 0.4 and r["track_err"].max() < 0.6
    assert np.isfinite(r["pos_err"]).all()


def test_runner_and_summary(tmp_path):
    configs = [{"control": "truth", "T": 1.0, "warmup": 0.5}, {"control": "displacement", "T": 1.0, "warmup": 0.5}]
    jobs = [(c, s, o, seed) for c, o in enumerate(configs) for s, seed in enumerate([0, 1])]
    res = cl.px.run_jobs(jobs, cl.run_one, 2, 2, cl.TIME_SERIES, cl.RUN_SCALARS, workers=2, log=lambda *_: None)
    assert res["form_err"].shape == (2, 2, 20, 4) and not res["failed"].any()
    assert (res["crashed"] == 0).all()
    form, est, anchor, lost = cl.formation_metrics(res, t_from=0.5)
    assert np.isfinite(form).all() and not lost.any()
    path = tmp_path / "cl.npz"
    cl.px.save(str(path), configs, [0, 1], res, {"defaults": {"T": 1.0}})
    configs2, res2, _ = cl.px.load(str(path))
    assert configs2 == configs and np.array_equal(res2["form_err"], res["form_err"], equal_nan=True)
