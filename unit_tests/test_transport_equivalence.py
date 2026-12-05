"""Tests for transport_equivalence.py: transport against replay on cloned filter state, packet by packet."""

import numpy as np

import transport_equivalence as te


def _rows(filt, case="propagation_only"):
    return te.run(case, filt, 0.2, 0, 3.0, "synthetic", {})


def test_inekf_transport_equals_replay_over_propagation_only_windows():
    rows = [r for r in _rows("inekf") if r["n_intermediate"] == 0]
    assert len(rows) > 20
    gaps = np.array([[r["att_gap_deg"], r["vel_gap"], r["pos_gap"], r["mahalanobis"]] for r in rows])
    assert gaps.max() < 1e-9                                      # group-affine: exact up to round-off
    assert max(r["cov_rel_frob"] for r in rows) < 1e-3            # only the state-dependent Q differs


def test_dekf_transport_is_only_approximate_over_the_same_windows():
    rows = [r for r in _rows("ekf") if r["n_intermediate"] == 0]
    assert len(rows) > 20
    assert max(r["pos_gap"] for r in rows) > 1e-6                 # linearization about the estimate is not exact


def test_summary_splits_windows_and_transport_is_cheaper():
    rows = _rows("inekf", "full")
    windows = {s["window"] for s in te.summarize(rows)}
    assert "clean" in windows and windows <= {"clean", "gps_between", "newer_neighbour"}
    assert np.median([r["cpu_transport_ms"] for r in rows]) < np.median([r["cpu_replay_ms"] for r in rows])


def test_transport_keeps_covariance_psd_in_order_and_breaks_it_out_of_order():
    rows = te.run("full", "inekf", 0.3, 0, 6.0, "synthetic", {})
    in_order = [r["transport_min_eig_rel"] for r in rows if r["n_neighbour"] == 0]
    out_of_order = [r["transport_min_eig_rel"] for r in rows if r["n_neighbour"] > 0]
    assert len(in_order) > 20 and min(in_order) > -1e-12             # PSD (all split-CI layers) up to round-off
    assert out_of_order and min(out_of_order) < -1e-3                 # why the filter replays these instead
    assert min(r["replay_min_eig_rel"] for r in rows) > -1e-12
