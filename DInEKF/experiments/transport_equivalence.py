"""Paired test of S4 transport against S3 replay, packet by packet, on identical filter state.

    python DInEKF/experiments/transport_equivalence.py                     # both cases, both filters, synthetic truth
    python DInEKF/experiments/transport_equivalence.py --seeds 5 --T 20 --truth pybullet
    (figure-8 by default, like the project sweeps; --trajectory circle | helix to change it)

For every delayed neighbour packet that reaches a filter:
  1. the filter (state, covariance and history buffer) is cloned just before the packet is processed;
  2. the original processes the packet with full replay (S3), the reference;
  3. the clone processes the same packet with transport (S4);
  4. both results are compared at the same current time t (state gap and covariance gap);
  5. the CPU time of each method is recorded (cloning excluded).
The run itself always continues with the replay result, so every packet is judged from the same exact history.

Two cases:
  propagation_only  nominal comms, constant delay. A message sent after t_s also arrives after t, so a follower's
                    window (t_s, t] holds propagation only: transport should reproduce replay for the DInEKF's state
                    (deterministic group-affine error propagation), up to the state-dependent process noise in P;
  full              the same with delay jitter equal to the delay (latency tau/2 .. 3tau/2), so messages overtake
                    each other and other neighbour fusions land inside the window (the anchor also has its GPS
                    fixes there): transport is then an approximation and the gap is measured, not assumed.
Each packet records the updates applied inside its window (n_gps GPS fixes, n_neighbour newer neighbour fusions),
and the summary splits on them: "clean" (none), "gps_between" (GPS fixes only: what the anchor's transport normally
crosses) and "newer_neighbour" (an out-of-sequence packet), so the regimes are separated exactly rather than by
configuration alone. Transport is forced
for every packet here, including out-of-sequence ones that the filter itself would replay instead.

Results: results/transport_equivalence/packets.csv (one row per packet) and summary.csv (per case / filter / delay /
window type: median and 95th-percentile gaps, CPU medians).
"""

import argparse
import copy
import csv
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))       # DInEKF/experiments/
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]           # sibling experiment scripts + the DInEKF library
import lie  # noqa: E402
from buffer import Event  # noqa: E402
from estimators.base import _total  # noqa: E402
from pybullet_experiment import ROOT, _truth_at, git_info, make_cfg, record_pybullet  # noqa: E402
from synthetic_experiment import DiamondTrajectory, Swarm  # noqa: E402

CASES = {"propagation_only": 0.0, "full": 1.0}                 # delay jitter as a fraction of the delay
DELAYS = [0.05, 0.1, 0.2, 0.3, 0.5]


def psd_check(P):
    """(smallest eigenvalue / largest eigenvalue of the total, relative asymmetry): < 0 means positive
    semi-definiteness is lost. A split-CI stack [P_total, P_ind] is checked in all three layers: the total, the
    independent part and the dependent part P_total - P_ind, each of which must be PSD."""
    P = np.asarray(P)
    layers = [P[0], P[1], P[0] - P[1]] if P.ndim == 3 else [P]
    scale = np.linalg.eigvalsh(0.5 * (layers[0] + layers[0].T))[-1]
    lo = min(np.linalg.eigvalsh(0.5 * (L + L.T))[0] for L in layers)
    asym = max(np.linalg.norm(L - L.T) for L in layers) / np.linalg.norm(layers[0])
    return float(lo / scale), float(asym)


def compare(f_ref, X_t, P_t):
    """Gap of the transport result (X_t, P_t) from the replay result held by f_ref."""
    X_r, P_r = f_ref.X, f_ref.cov
    eig_t, asym_t = psd_check(P_t)                                # all split-CI layers, before taking the total
    eig_r, _ = psd_check(f_ref.P)                                 # f.cov is only the total: check the full stack
    P_t, P_r = _total(P_t), _total(P_r)
    e = f_ref._error(X_r, X_t)                                    # transport relative to replay, filter coordinates
    return {
        "att_gap_deg": float(np.rad2deg(np.linalg.norm(lie.so3_log(X_t[:3, :3] @ X_r[:3, :3].T)))),
        "vel_gap": float(np.linalg.norm(X_t[:3, 3] - X_r[:3, 3])),
        "pos_gap": float(np.linalg.norm(X_t[:3, 4] - X_r[:3, 4])),
        "mahalanobis": float(np.sqrt(e @ np.linalg.solve(P_r, e))),  # gap in units of the replay filter's sigma
        "cov_rel_frob": float(np.linalg.norm(P_t - P_r) / np.linalg.norm(P_r)),
        "cov_rel_trace": float((np.trace(P_t) - np.trace(P_r)) / np.trace(P_r)),
        "transport_min_eig_rel": eig_t, "transport_asym_rel": asym_t, "replay_min_eig_rel": eig_r,
    }


def instrument(f, rows, meta, truth_now):
    """Wrap f.on_neighbour_message: clone, transport on the clone, replay on f, log the comparison."""
    original = f.on_neighbour_message

    def paired(msg, t_now):
        late = t_now - msg.t_send > 0.5 * f.dt
        z = f.buffer.find_relative(msg.sender, msg.t_send, f.rel_tol) if late else None
        if z is None or f.buffer.index_of(msg.t_send) is None:
            return original(msg, t_now)                           # on time, or nothing to compare
        between = f.buffer.events_between(msg.t_send, t_now)
        n_gps = sum(ev.kind == "gps" for ev in between)
        clone = copy.deepcopy(f)
        ev = Event("neighbour", msg.t_send, (msg, z), t_received=t_now)
        t0 = time.perf_counter()
        out = clone._transport(ev)                                # S4, forced (no out-of-sequence fallback)
        cpu_t = time.perf_counter() - t0
        steps0 = f.stats["replay_steps"]
        P_before = _total(f.cov).copy()
        t0 = time.perf_counter()
        original(msg, t_now)                                      # S3 on the real filter: the reference
        cpu_r = time.perf_counter() - t0
        if out is None:
            return
        rows.append({**meta, "drone": f.id, "t": round(t_now, 6), "n_intermediate": len(between),
                     "n_gps": n_gps, "n_neighbour": len(between) - n_gps,
                     **compare(f, *out), "cpu_replay_ms": 1e3 * cpu_r, "cpu_transport_ms": 1e3 * cpu_t,
                     "replay_steps": f.stats["replay_steps"] - steps0,
                     # scale references: the filter's own position error to truth, and the size of the update itself
                     "est_pos_err": float(np.linalg.norm(f.X[:3, 4] - truth_now[0][f.id][2])),
                     "update_rel_frob": float(np.linalg.norm(_total(f.cov) - P_before) / np.linalg.norm(_total(f.cov)))})

    f.on_neighbour_message = paired


def run(case, filt, delay, seed, T, truth, rec_cache, trajectory="figure8"):
    cfg = make_cfg({"filter": filt, "strategy": "replay", "delay": delay, "jitter": CASES[case] * delay, "T": T,
                    "trajectory": trajectory}, seed)
    if truth == "pybullet":
        key = (cfg.T, cfg.dt, cfg.trajectory)
        if key not in rec_cache:
            rec_cache[key] = record_pybullet(cfg.T, cfg.dt, cfg.traj_period, cfg.traj_radius, False,
                                             kind=cfg.trajectory, climb=cfg.helix_climb)
        truth_at = _truth_at(rec_cache[key])
    else:
        traj = DiamondTrajectory(radius=cfg.traj_radius, period=cfg.traj_period, kind=cfg.trajectory,
                                 climb=cfg.helix_climb)
        truth_at = lambda k: [traj.state(i, k * cfg.dt) for i in range(4)]       # noqa: E731
    swarm = Swarm(cfg, truth_at(0))
    rows, truth_now = [], [truth_at(0)]
    for f in swarm.filters:
        instrument(f, rows, {"case": case, "filter": filt, "delay": delay, "seed": seed}, truth_now)
    for k in range(1, int(round(cfg.T / cfg.dt)) + 1):
        truth_now[0] = truth_at(k)
        swarm.step(k * cfg.dt, truth_now[0])
    return rows


def summarize(rows):
    out = []
    keys = sorted({(r["case"], r["filter"], r["delay"]) for r in rows})
    for case, filt, delay in keys:
        sel = [r for r in rows if (r["case"], r["filter"], r["delay"]) == (case, filt, delay)]
        windows = (("clean", lambda r: r["n_intermediate"] == 0),                  # propagation only
                   ("gps_between", lambda r: r["n_gps"] > 0 and r["n_neighbour"] == 0),
                   ("newer_neighbour", lambda r: r["n_neighbour"] > 0))             # out of sequence
        for window, keep in windows:
            group = [r for r in sel if keep(r)]
            if not group:
                continue
            col = lambda k: np.array([r[k] for r in group])               # noqa: E731
            row = {"case": case, "filter": filt, "delay": delay, "window": window, "packets": len(group),
                   "median_n_intermediate": float(np.median(col("n_intermediate")))}
            for k in ("att_gap_deg", "pos_gap", "vel_gap", "mahalanobis", "cov_rel_frob"):
                row[f"{k}_median"] = float(np.median(col(k)))
                row[f"{k}_p95"] = float(np.percentile(col(k), 95))
                row[f"{k}_max"] = float(np.max(col(k)))
            row["cpu_replay_ms_median"] = float(np.median(col("cpu_replay_ms")))
            row["cpu_transport_ms_median"] = float(np.median(col("cpu_transport_ms")))
            out.append(row)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", default=list(CASES), choices=list(CASES))
    ap.add_argument("--filters", nargs="*", default=["inekf", "ekf"], choices=["inekf", "ekf"])
    ap.add_argument("--delays", nargs="*", type=float, default=DELAYS)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--truth", default="synthetic", choices=["synthetic", "pybullet"])
    ap.add_argument("--trajectory", default="figure8", choices=["circle", "figure8", "helix"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "transport_equivalence"))
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    rows, rec_cache = [], {}
    for case in args.cases:
        for filt in args.filters:
            for delay in args.delays:
                for seed in range(args.seeds):
                    rows += run(case, filt, delay, seed, args.T, args.truth, rec_cache, args.trajectory)
                print(f"{case:17s} {filt:5s} {delay * 1e3:4.0f} ms: {len(rows)} packets so far", flush=True)
    if not rows:
        sys.exit("no delayed packets were compared")
    write_csv(os.path.join(args.out, "packets.csv"), rows)
    summary = summarize(rows)
    write_csv(os.path.join(args.out, "summary.csv"), summary)
    with open(os.path.join(args.out, "meta.txt"), "w") as fh:
        fh.write(f"{vars(args)}\n{git_info()}\n")
    print(f"wrote {len(rows)} packets, {len(summary)} summary rows to {args.out}")


if __name__ == "__main__":
    main()
