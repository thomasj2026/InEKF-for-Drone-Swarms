"""Tests for pybullet_experiment.py: sweep grids, PyBullet recording, parallel runner and results files."""

import numpy as np

import pybullet_experiment as rx


def test_grid_and_horizon():
    g = rx.grid(filter=["inekf", "ekf"], delay=[0.0, 0.5])
    assert len(g) == 4 and {"filter": "ekf", "delay": 0.5} in g
    assert rx.make_cfg({"delay": 0.5, "jitter": 0.2}, 3).horizon >= 0.9 - 1e-9
    assert rx.make_cfg({}, 0).horizon == 0.8               # default kept when already long enough
    assert len(rx.SWEEPS["stress"]) == 72


def test_record_pybullet_tracks_reference():
    rec = rx.record_pybullet(T=1.0, dt=1 / 240, traj_period=8.0, traj_radius=1.0, hover=False, warmup=1.0)
    assert rec["R"].shape == (241, 4, 3, 3) and rec["p"].shape == (241, 4, 3)
    assert rec["track"].max() < 0.3
    RtR = np.einsum("kiab,kiac->kibc", rec["R"], rec["R"])
    np.testing.assert_allclose(RtR, np.broadcast_to(np.eye(3), RtR.shape), atol=1e-9)


def test_run_sweep_save_load(tmp_path):
    configs = rx.grid(filter=["inekf", "ekf"], strategy=["transport"], delay=[0.1], T=[1.0])
    for truth in ("synthetic", "pybullet"):
        res = rx.run_sweep(configs, seeds=[0, 1], truth=truth, workers=2, log=lambda *_: None)
        assert res["pos_err"].shape == (2, 2, 20, 4) and not res["failed"].any()
        assert np.isfinite(res["pos_err"]).all() and (res["cpu_per_delayed_ms"] > 0).all()
        rmse, att, nees, div = rx.follower_metrics(res, t_from=0.5)
        assert rmse.shape == (2, 2) and not div.any() and np.all(rmse < 1.0)

    path = tmp_path / "r.npz"
    rx.save(path, configs, [0, 1], res, {"sweep": "test"})
    cfgs, arrays, meta = rx.load(path)
    assert cfgs == configs and meta["sweep"] == "test"
    np.testing.assert_array_equal(arrays["pos_err"], res["pos_err"])


def test_matched_seeds_across_strategies():
    """Same seed -> same noise: at zero delay all strategies give identical results."""
    configs = rx.grid(strategy=["ignore", "replay", "transport"], delay=[0.0], T=[1.0])
    res = rx.run_sweep(configs, seeds=[5], workers=3, log=lambda *_: None)
    np.testing.assert_allclose(res["pos_err"][0], res["pos_err"][1])
    np.testing.assert_allclose(res["pos_err"][0], res["pos_err"][2])


def test_anchor_only_not_counted_as_diverged():
    """anchor_only runs log NaN for the followers; that must not read as divergence."""
    configs = rx.grid(architecture=["anchor_only", "centralized"], T=[1.0])
    res = rx.run_sweep(configs, seeds=[0], workers=2, log=lambda *_: None)
    _, _, _, div = rx.follower_metrics(res, t_from=0.5)
    assert not div.any() and not res["failed"].any()
    assert np.isfinite(res["yaw_std"][:, :, :, 0]).all()
    assert len(rx.SWEEPS["hover"]) == 16


def _fake_result(nees, err=None, t=None):
    """Minimal results dict for the analysis helpers: one config, arrays shaped (1, S, K, N)."""
    S, K, N = nees.shape
    t = np.arange(1, K + 1) * 0.05 if t is None else t
    return {"t": t, "nees": nees[None], "failed": np.zeros((1, S), bool),
            "att_err": (np.zeros_like(nees) if err is None else err)[None]}


def test_anees_band_matches_chi_square():
    """Consistent filter: NEES samples ~ chi2(9) -> ANEES ~ 9 and ~95% of samples inside the band."""
    rng = np.random.default_rng(0)
    res = _fake_result(rng.chisquare(9, size=(40, 400, 4)))
    a, lo, hi = rx.anees(res, 0)
    assert lo < 9 < hi and abs(np.mean(a) - 9) < 0.1
    assert 0.92 < np.mean((a >= lo) & (a <= hi)) < 0.98
    over = _fake_result(rng.chisquare(9, size=(40, 400, 4)) * 2)       # overconfident by 2x
    a2, _, hi2 = rx.anees(over, 0)
    assert np.mean(a2 > hi2) > 0.99


def test_convergence_time():
    """Error decays from 10 to a noise floor of 1 at t = 2 s; one seed never settles, one is excluded."""
    t = np.arange(1, 201) * 0.05                                          # 10 s at 20 Hz
    e = np.ones((4, 200, 4))
    e[:, t < 2.0] = 10.0
    e[1, t > 9.0, 2] = 10.0                                               # seed 1, follower 2 relapses at the end
    res = _fake_result(np.ones_like(e), err=e, t=t)
    ct = rx.convergence_time(res, 0, factor=2.0, diverged=np.array([False, False, False, True]))
    assert ct.shape == (4, 3)
    np.testing.assert_allclose(ct[0], 2.0)                               # first sample at or after 2 s
    assert np.isnan(ct[1, 1]) and np.isnan(ct[3]).all()                  # never settles / excluded run
