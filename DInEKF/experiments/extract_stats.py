"""Statistics extracted from the existing project sweeps (no new simulation).

    python DInEKF/experiments/extract_stats.py

convergence.csv  follower settling times per config of project_init, project_init_figure8 and project_stress: when the
                 2 s moving-median attitude error drops below 10 deg (position: 0.5 m) and stays there. Pooled over
                 seeds and followers; runs that diverged are counted separately, never as settled.
per_hop.csv      localization by hop distance from the GPS anchor (drone 0: anchor, drones 1 and 3: one hop, drone 2:
                 two hops) per config of project_delay: position RMSE, attitude error and NEES over the second half
                 of each run, median and interquartile range over the non-diverged seeds.
topology.csv     project_topology: per graph (chain / ring / star / complete) and config, the graph's properties
                 (edges, largest hop distance from the anchor, algebraic connectivity lambda_2), follower RMSE and
                 NEES, the per-drone RMSE, communication load, CPU per delayed message and Transport's out-of-order
                 fallback share.
"""

import csv
import os
import sys
import warnings

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))       # DInEKF/experiments/
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]           # sibling experiment scripts + the DInEKF library
from comms import TOPOLOGIES, hops_from  # noqa: E402
from pybullet_experiment import ROOT, convergence_time, follower_metrics, load  # noqa: E402

RES = os.path.join(ROOT, "results", "project")
OUT = os.path.join(RES, "stats")
HOPS = {0: [0], 1: [1, 3], 2: [2]}
SETTLE = {"att": ("att_err", 10.0), "pos": ("pos_err", 0.5)}


def _q(x, p):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else np.nan


def convergence(names=("project_init", "project_init_figure8", "project_stress")):
    rows = []
    for name in names:
        configs, r, meta = load(os.path.join(RES, "sweeps", f"{name}.npz"))
        _, _, _, div = follower_metrics(r, r["t"][-1] / 2)
        for c, cfg in enumerate(configs):
            row = {"sweep": name, "trajectory": cfg.get("trajectory", "circle"), "filter": cfg["filter"],
                   "strategy": cfg["strategy"], "delay": cfg["delay"], "init_yaw_deg": cfg.get("init_yaw_deg", 0.0),
                   "runs": div.shape[1], "diverged": int(div[c].sum())}
            for tag, (key, tol) in SETTLE.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    st = convergence_time(r, c, key, factor=0.0, floor=tol, diverged=div[c])   # (S, followers)
                ok = st[~div[c]]                                 # non-diverged runs; NaN = never settled
                row[f"{tag}_settle_median_s"] = _q(ok, 50)
                row[f"{tag}_settle_p25_s"] = _q(ok, 25)
                row[f"{tag}_settle_p75_s"] = _q(ok, 75)
                row[f"{tag}_settle_p90_s"] = _q(ok, 90)
                row[f"{tag}_settle_max_s"] = _q(ok, 100)
                row[f"{tag}_never_settled_frac"] = float(np.mean(~np.isfinite(ok))) if ok.size else np.nan
                if tag == "att":                                 # followers 1, 3 are one hop, follower 2 two hops
                    row["att_settle_median_1hop_s"] = _q(ok[:, [0, 2]], 50)
                    row["att_settle_median_2hop_s"] = _q(ok[:, [1]], 50)
            rows.append(row)
    return rows


def per_hop(name="project_delay"):
    configs, r, meta = load(os.path.join(RES, "sweeps", f"{name}.npz"))
    _, _, _, div = follower_metrics(r, r["t"][-1] / 2)
    late = r["t"] > r["t"][-1] / 2
    rows = []
    for c, cfg in enumerate(configs):
        keep = ~div[c]
        row = {"sweep": name, "trajectory": cfg.get("trajectory", "circle"), "filter": cfg["filter"],
               "strategy": cfg["strategy"], "delay": cfg["delay"], "runs": int(keep.sum())}
        for hop, drones in HOPS.items():
            pe_ = r["pos_err"][c][keep][:, late][:, :, drones].astype(float)        # (S, K, d)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rmse = np.sqrt(np.nanmean(pe_ ** 2, axis=(1, 2)))
                att = np.nanmean(r["att_err"][c][keep][:, late][:, :, drones].astype(float), axis=(1, 2))
                nees = np.nanmean(r["nees"][c][keep][:, late][:, :, drones].astype(float), axis=(1, 2))
            row[f"hop{hop}_rmse_cm_median"] = 100 * _q(rmse, 50)
            row[f"hop{hop}_rmse_cm_p25"] = 100 * _q(rmse, 25)
            row[f"hop{hop}_rmse_cm_p75"] = 100 * _q(rmse, 75)
            row[f"hop{hop}_att_deg_median"] = _q(att, 50)
            row[f"hop{hop}_nees_median"] = _q(nees, 50)        # 9-dof NEES: consistent ~ 9
        rows.append(row)
    return rows


def graph_properties(name, n=4):
    """Edges, mean degree, largest hop distance from the anchor, diameter and algebraic connectivity lambda_2."""
    edges = TOPOLOGIES[name]
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    lam2 = np.sort(np.linalg.eigvalsh(np.diag(A.sum(1)) - A))[1]
    diameter = max(max(hops_from(edges, n, root=k)) for k in range(n))
    return {"edges": len(edges), "mean_degree": 2 * len(edges) / n, "max_hops": max(hops_from(edges, n)),
            "diameter": diameter, "lambda2": float(lam2)}


def topology(name="project_topology"):
    path = os.path.join(RES, "sweeps", f"{name}.npz")
    if not os.path.exists(path):
        return []
    configs, r, meta = load(path)
    rmse, _, nees, div = follower_metrics(r, r["t"][-1] / 2)
    late = r["t"] > r["t"][-1] / 2
    rows = []
    for c, cfg in enumerate(configs):
        keep = ~div[c]
        hops = hops_from(TOPOLOGIES[cfg["topology"]], 4)
        row = {"topology": cfg["topology"], **graph_properties(cfg["topology"]),
               "architecture": cfg.get("architecture", "distributed"), "filter": cfg["filter"],
               "strategy": cfg.get("strategy", "-") if cfg.get("architecture") != "centralized" else "-",
               "delay": cfg.get("delay", 0.0), "jitter": cfg.get("jitter", 0.0), "runs": int(keep.sum()),
               "diverged": int(div[c].sum()), "follower_rmse_cm_median": 100 * _q(rmse[c], 50),
               "follower_rmse_cm_p25": 100 * _q(rmse[c], 25), "follower_rmse_cm_p75": 100 * _q(rmse[c], 75),
               "follower_nees_median": _q(nees[c], 50)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for d in range(4):
                e = np.sqrt(np.nanmean(r["pos_err"][c][keep][:, late, d].astype(float) ** 2, axis=1))
                row[f"drone{d}_hops"] = hops[d]
                row[f"drone{d}_rmse_cm_median"] = 100 * _q(e, 50)
        delayed = np.nansum(r["delayed"][c])
        row["comm_bytes_per_s_per_drone"] = _q(r["comm_bytes_per_s"][c], 50)
        row["cpu_per_delayed_ms_median"] = _q(r["cpu_per_delayed_ms"][c], 50)
        row["transport_fallback_share"] = (float(np.nansum(r["oosm_replays"][c]) / delayed)
                                           if delayed and cfg.get("strategy") == "transport" else np.nan)
        rows.append(row)
    return rows


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()})


def main():
    os.makedirs(OUT, exist_ok=True)
    conv, hop, topo = convergence(), per_hop(), topology()
    write(os.path.join(OUT, "convergence.csv"), conv)
    write(os.path.join(OUT, "per_hop.csv"), hop)
    if topo:
        write(os.path.join(OUT, "topology.csv"), topo)
    print(f"wrote {len(conv)} + {len(hop)} + {len(topo)} rows to {OUT}")


if __name__ == "__main__":
    main()
