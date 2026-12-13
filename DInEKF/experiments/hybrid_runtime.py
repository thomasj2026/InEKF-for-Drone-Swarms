"""Runtime of the delay strategies as the filter actually runs them, message by message, in one process.

    python DInEKF/experiments/hybrid_runtime.py                       # PyBullet figure-8, 3 seeds, 30 s (about 20 min)

Transport (S4) is the hybrid policy: an in-order delayed message is transported (one Phi product), an out-of-order
one (older than a correction already transported) falls back to replay. Each delayed message is logged with the path
it took (transport / fallback replay / replay), the CPU time of its delay handling, the IMU steps re-propagated and
the positive semi-definiteness of the covariance afterwards (smallest eigenvalue over the largest, every split-CI
layer). Runs are sequential, so the CPU times are not inflated by parallel workers.

Network latency (200 ms mean): constant, log-normal sigma 0.5 and 1.0, and uniform +-200 ms jitter.
Results: results/hybrid_runtime/messages.csv (one row per delayed message) and summary.csv.
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))       # DInEKF/experiments/
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]           # sibling experiment scripts + the DInEKF library
from pybullet_experiment import ROOT, _truth_at, git_info, make_cfg, record_pybullet  # noqa: E402
from synthetic_experiment import Swarm  # noqa: E402
from transport_equivalence import psd_check  # noqa: E402

LATENCY = {"constant": {"latency": "lognormal", "latency_sigma": 0.0},
           "lognormal_0.5": {"latency": "lognormal", "latency_sigma": 0.5},
           "lognormal_1.0": {"latency": "lognormal", "latency_sigma": 1.0},
           "uniform_400": {"jitter": 0.4}}


def instrument(f, rows, meta):
    original = f.on_neighbour_message

    def logged(msg, t_now):
        st = f.stats
        n_del, n_oosm, n_fused = st["delayed"], st["oosm_replays"], st["fused"]
        original(msg, t_now)
        if st["delayed"] == n_del:                                # on time (or before any delay handling)
            return
        path = ("fallback_replay" if st["oosm_replays"] > n_oosm else
                "transport" if f.strategy == "transport" else "replay")
        eig, asym = psd_check(f.P)
        rows.append({**meta, "drone": f.id, "t": round(t_now, 6), "age_ms": 1e3 * (t_now - msg.t_send),
                     "path": path, "used": int(st["fused"] > n_fused),
                     "cpu_ms": 1e3 * st["delay_cpu_samples"][-1], "steps": st["delay_step_samples"][-1],
                     "min_eig_rel": eig, "asym_rel": asym})

    f.on_neighbour_message = logged


def run(filt, strategy, lat, seed, T, rec):
    cfg = make_cfg({"filter": filt, "strategy": strategy, "delay": 0.2, "trajectory": "figure8", "T": T,
                    **LATENCY[lat]}, seed)
    truth_at = _truth_at(rec)
    swarm = Swarm(cfg, truth_at(0))
    rows = []
    for f in swarm.filters[1:]:                                   # followers: the anchor fuses the same way
        instrument(f, rows, {"filter": filt, "strategy": strategy, "latency": lat, "seed": seed})
    t0 = time.process_time()
    for k in range(1, int(round(cfg.T / cfg.dt)) + 1):
        swarm.step(k * cfg.dt, truth_at(k))
    return rows, time.process_time() - t0


def summarize(rows, wall):
    out = []
    for key in sorted({(r["filter"], r["strategy"], r["latency"]) for r in rows}):
        sel = [r for r in rows if (r["filter"], r["strategy"], r["latency"]) == key]
        cpu = np.array([r["cpu_ms"] for r in sel])
        row = {"filter": key[0], "strategy": key[1], "latency": key[2], "messages": len(sel),
               "share_transport": np.mean([r["path"] == "transport" for r in sel]),
               "share_fallback": np.mean([r["path"] == "fallback_replay" for r in sel]),
               "cpu_mean_ms": cpu.mean(), "cpu_p50_ms": np.median(cpu), "cpu_p99_ms": np.percentile(cpu, 99),
               "cpu_max_ms": cpu.max(), "steps_mean": np.mean([r["steps"] for r in sel]),
               # delay handling per follower per second of flight: the load the strategy adds to the filter
               "delay_cpu_ms_per_s": cpu.sum() / (3 * wall[key]["T"] * wall[key]["seeds"]),
               "min_eig_rel": min(r["min_eig_rel"] for r in sel),
               "psd_violations": sum(r["min_eig_rel"] < -1e-9 for r in sel)}
        for path in ("transport", "fallback_replay", "replay"):
            c = np.array([r["cpu_ms"] for r in sel if r["path"] == path])
            row[f"cpu_p50_{path}_ms"] = float(np.median(c)) if len(c) else np.nan
        out.append(row)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--T", type=float, default=30.0)
    ap.add_argument("--latency", nargs="*", default=list(LATENCY), choices=list(LATENCY))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "hybrid_runtime"))
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    cfg0 = make_cfg({"trajectory": "figure8", "T": args.T}, 0)
    rec = record_pybullet(cfg0.T, cfg0.dt, cfg0.traj_period, cfg0.traj_radius, False, kind="figure8",
                          climb=cfg0.helix_climb)
    rows, wall = [], {}
    for filt in ("inekf", "ekf"):
        for strategy in ("replay", "transport"):
            for lat in args.latency:
                for seed in range(args.seeds):
                    r, cpu = run(filt, strategy, lat, seed, args.T, rec)
                    rows += r
                wall[(filt, strategy, lat)] = {"T": args.T, "seeds": args.seeds}
                print(f"{filt:5s} {strategy:9s} {lat:13s}: {len(rows)} messages so far", flush=True)
    write_csv(os.path.join(args.out, "messages.csv"), rows)
    summary = summarize(rows, wall)
    write_csv(os.path.join(args.out, "summary.csv"), summary)
    with open(os.path.join(args.out, "meta.txt"), "w") as fh:
        fh.write(f"{vars(args)}\n{git_info()}\n")
    print(f"wrote {len(rows)} messages, {len(summary)} summary rows to {args.out}")


if __name__ == "__main__":
    main()
