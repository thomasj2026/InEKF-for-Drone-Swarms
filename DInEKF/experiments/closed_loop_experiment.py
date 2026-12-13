"""Closed-loop formation flight: the distributed filters' estimates drive the controllers in PyBullet.

The open-loop experiments (pybullet_experiment.py) fly the diamond on ground truth and replay that flight for every
filter, so they isolate estimation. Here every run flies its own flight and the estimates are fed back:

    control='truth'         every drone tracks its own reference p_i*(t) on its true state (the open-loop setup,
                            run live; the estimation-free baseline for formation error)
    control='absolute'      every drone tracks p_i*(t) on its own estimate (R_hat, v_hat, p_hat)
    control='displacement'  the anchor (drone 0, GPS) tracks p_0*(t) on its estimate; each follower holds the desired
                            displacements d_ij*(t) = p_j*(t) - p_i*(t) to its ring neighbours, measured with its own
                            relative sensor and rotated into the world frame by its estimated attitude:
                                target_i = p_hat_i + mean_j (R_hat_i z_ij - d_ij*),   z_ij = R_i^T (p_j - p_i) + noise
                            so the position the controller sees cancels and a yaw error rotates the formation command

d_ij* follows the formation heading psi(t), a plan shared by all drones. The anchor has the only absolute fix; the
followers are pulled into place through the ring. In the estimate-driven modes DSLPIDControl receives the estimated
state, and the yaw set-point is psi(t) for every drone. Two details keep the loop from flying on artefacts of the
controller rather than of the estimator:
  - DSLPIDControl differentiates successive attitudes for its rate term, so on an estimate every filter correction
    would look like a rotation; the difference it sees is made the gyro-measured rotation, as a rate loop would use.
  - DSLPIDControl has no tilt limit; the position set-point is kept within `max_step` of the estimated position (a
    carrot limit), which bounds the commanded acceleration while the filters converge from their initial errors.
Before the filters start, a `warmup` of ground-truth control lets take-off transients settle (as in the open-loop
runs); the reference keeps running through it. `handover` > 0 keeps ground-truth control for that long after the
filters start. A run ends as crashed when a drone drops below CRASH_Z or strays CRASH_TRACK_M from its reference.

    python DInEKF/experiments/closed_loop_experiment.py --sweep closed_smoke
    python DInEKF/experiments/closed_loop_experiment.py --sweep closed_loop --seeds 10
    python DInEKF/experiments/closed_loop_experiment.py --sweep closed_single --seeds 1 --set control=displacement delay=0.2

Results go to results/closed_loop/<sweep>.npz (same layout as the open-loop files, plus form_err and track_err) and
a figure to results/closed_loop/figures/.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import time
import warnings
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation

_HERE = os.path.dirname(os.path.abspath(__file__))       # DInEKF/experiments/
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]           # sibling experiment scripts + the DInEKF library
warnings.filterwarnings("ignore", message=".*precision lowered by casting.*")      # gymnasium, once per env

import lie
import pybullet_experiment as px
import sensors
from synthetic_experiment import DiamondTrajectory, SimConfig, Swarm

N = px.N
ROOT = px.ROOT
CONTROL_MODES = ("truth", "absolute", "displacement")
CRASH_Z = 0.1                     # m: a drone this low has hit the ground (flying height is ~1 m)
CRASH_TRACK_M = 10.0              # m from its reference: the drone has flown off
LOG_EVERY = 12                    # IMU ticks per logged sample (20 Hz at dt = 1/240, as in simulate())
NEIGHBOURS = {i: [j for (a, j) in sensors.CYCLE_PAIRS if a == i] for i in range(N)}
TIME_SERIES = px.TIME_SERIES + ("form_err", "track_err")
RUN_SCALARS = ("crashed", "crash_t", "wall_s", "fused", "delayed", "oosm_replays", "cpu_per_delayed_ms")


@dataclass
class ClosedLoopConfig(SimConfig):
    control: str = "displacement"     # 'truth' | 'absolute' | 'displacement'
    warmup: float = 3.0               # s of ground-truth control before the filters start
    physics: str = "PYB"              # gym-pybullet-drones Physics: PYB, DYN, PYB_GND_DRAG_DW, ...
    max_step: float = 0.3             # m: set-point at most this far from the estimated position (bounds the tilt)
    handover: float = 0.0             # s after the filters start before control switches to the estimates


def make_cfg(overrides, seed):
    cfg = ClosedLoopConfig(**{**overrides, "seed": int(seed)})
    if cfg.control not in CONTROL_MODES:
        raise ValueError(f"control must be one of {CONTROL_MODES}")
    if cfg.architecture != "distributed":
        raise ValueError("closed-loop runs use the distributed filters")
    if cfg.topology != "ring":
        raise ValueError("the closed-loop formation controller is built on the ring neighbours (NEIGHBOURS)")
    cfg.horizon = max(cfg.horizon, cfg.delay + cfg.jitter + 0.2)
    return cfg


def _truth_states(obs):
    """[(R, v, p)] per drone from CtrlAviary observations."""
    return [(sensors.quat_to_rot(obs[i, 3:7]), obs[i, 10:13].copy(), obs[i, 0:3].copy()) for i in range(N)]


def _formation_errors(truth, refs):
    """Per drone: mean over its ring neighbours of |(p_j - p_i) - d_ij*|, and |p_i - p_i*|."""
    p = [s[2] for s in truth]
    p_ref = [r[2] for r in refs]
    form = [np.mean([np.linalg.norm((p[j] - p[i]) - (p_ref[j] - p_ref[i])) for j in NEIGHBOURS[i]])
            for i in range(N)]
    track = [np.linalg.norm(p[i] - p_ref[i]) for i in range(N)]
    return form, track


def _targets(cfg, swarm, refs):
    """Position set-point per drone for the chosen control mode (velocity feed-forward is always v_i*)."""
    if cfg.control != "displacement":
        return [r[2] for r in refs]
    out = [refs[0][2]]                                    # the anchor tracks the path
    for i in range(1, N):
        R_hat, _, p_hat = lie.unpack(swarm.filters[i].X)
        errs = [R_hat @ swarm.latest_rel[(i, j)] - (refs[j][2] - refs[i][2])
                for j in NEIGHBOURS[i] if (i, j) in swarm.latest_rel]
        out.append(p_hat + np.mean(errs, axis=0) if errs else p_hat)    # hold until a neighbour is seen
    return out


def simulate_closed_loop(cfg: ClosedLoopConfig, gui=False):
    """Fly one closed-loop run. Returns dict of logged (K, N) series, the log times and crash info."""
    dt = cfg.dt
    traj = DiamondTrajectory(radius=cfg.traj_radius, period=cfg.traj_period, hover=cfg.hover,
                             kind=cfg.trajectory, climb=cfg.helix_climb)
    env, ctrls = px.make_env(traj, dt, cfg.physics, gui=gui)
    n_warm, K = int(round(cfg.warmup / dt)), int(round(cfg.T / dt))
    n_log = K // LOG_EVERY
    logs = {k: np.full((n_log, N), np.nan) for k in TIME_SERIES}
    log_t = LOG_EVERY * dt * np.arange(1, n_log + 1)
    crash_t = np.nan
    swarm = None
    try:
        obs, _ = env.reset(seed=0)
        action = np.zeros((N, 4))
        for step in range(n_warm + K + 1):
            tau = step * dt                                 # reference time (runs through the warm-up)
            k = step - n_warm                               # filter tick: the filters start at k = 0
            refs = [traj.state(i, tau) for i in range(N)]
            truth = _truth_states(obs)
            if k == 0:
                swarm = Swarm(cfg, truth)
                gyro = [R.T @ obs[i, 13:16] for i, (R, _, _) in enumerate(truth)]
            elif k > 0:
                gyro = [imu.gyro for _, imu in sorted(swarm.step(k * dt, truth).items())]
                if k % LOG_EVERY == 0:
                    row = k // LOG_EVERY - 1
                    m = swarm.metrics(truth)
                    for key, vals in zip(px.TIME_SERIES, m):
                        logs[key][row] = vals
                    logs["rel_err"][row] = swarm.rel_errors(truth)
                    logs["form_err"][row], logs["track_err"][row] = _formation_errors(truth, refs)
                if any(s[2][2] < CRASH_Z for s in truth) or \
                        max(np.linalg.norm(truth[i][2] - refs[i][2]) for i in range(N)) > CRASH_TRACK_M:
                    crash_t = k * dt
                    break
                if k == K:
                    break
            psi = traj.center(tau)[2]
            estimated = k >= 0 and k * dt >= cfg.handover and cfg.control != "truth"
            targets = _targets(cfg, swarm, refs) if estimated else [r[2] for r in refs]
            if estimated and cfg.max_step > 0:              # carrot limit: DSLPIDControl has no tilt limit
                for i in range(N):
                    p_hat = swarm.filters[i].X[:3, 4]
                    step_i = targets[i] - p_hat
                    n = np.linalg.norm(step_i)
                    if n > cfg.max_step:
                        targets[i] = p_hat + step_i * (cfg.max_step / n)
            for i in range(N):
                state = obs[i]
                if estimated:
                    state = swarm.filters[i].state_vector20(action[i])
                    # DSLPIDControl differentiates successive attitudes for its rate (D) term; on an estimate,
                    # every filter correction would look like a rotation. Make that difference the gyro-measured
                    # rotation instead, as a flight controller's rate loop uses the gyro.
                    R_hat = swarm.filters[i].X[:3, :3]
                    ctrls[i].last_rpy = Rotation.from_matrix(R_hat @ lie.so3_exp(-gyro[i] * dt)).as_euler("xyz")
                action[i], _, _ = ctrls[i].computeControlFromState(
                    control_timestep=dt, state=state, target_pos=targets[i],
                    target_vel=refs[i][1], target_rpy=np.array([0.0, 0.0, psi]))
            obs, *_ = env.step(action)
    finally:
        env.close()
    return {"t": log_t, **logs, "crash_t": crash_t, "stats": [f.stats for f in swarm.filters] if swarm else []}


def run_one(job):
    """One (config, seed) for px.run_jobs: compact outputs, or an error string if the run failed."""
    c, s, overrides, seed = job
    cfg = make_cfg(overrides, seed)
    t0 = time.perf_counter()
    try:
        with np.errstate(all="raise"):
            r = simulate_closed_loop(cfg)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as err:   # numerical divergence
        return c, s, None, f"{type(err).__name__}: {err}"
    except Exception:
        import traceback
        return c, s, None, "BUG " + traceback.format_exc(limit=-4)
    followers = r["stats"][1:]
    delayed = sum(st["delayed"] for st in followers)
    out = {k: r[k] for k in ("t",) + TIME_SERIES}
    out.update(crashed=float(np.isfinite(r["crash_t"])), crash_t=r["crash_t"], wall_s=time.perf_counter() - t0,
               fused=sum(st["fused"] for st in followers), delayed=delayed,
               oosm_replays=sum(st.get("oosm_replays", 0) for st in followers),
               cpu_per_delayed_ms=1e3 * sum(st["delay_cpu_s"] for st in followers) / delayed if delayed else 0.0)
    return c, s, out, None


# -- sweeps --
FILTERS = px.FILTERS
SWEEPS = {
    # one configuration, defined entirely by --set
    "closed_single": [{}],
    # pipeline check
    "closed_smoke": px.grid(control=["truth", "absolute", "displacement"], filter=FILTERS, delay=[0.2], T=[5.0]),
    # does the estimator matter for the formation? truth-controlled baseline (filter and strategy do not affect
    # the flight) + both estimate-driven modes x filter x strategy x delay x initial follower yaw error
    # (filters start unconverged: 0.3 m / 5 deg follower errors, plus the yaw offset; control is on them at once)
    "closed_loop": px.grid(control=["truth"], delay=[0.0, 0.2, 0.5], init_yaw_deg=[0.0, 90.0])
    + px.grid(control=["absolute", "displacement"], filter=FILTERS, strategy=["ignore", "replay", "transport"],
              delay=[0.0, 0.2, 0.5], init_yaw_deg=[0.0, 90.0]),
}


# -- summary --
def formation_metrics(result, t_from):
    """Per (config, seed): formation RMSE over all drones (m), follower estimation RMSE (m), anchor tracking
    RMSE (m) over t > t_from; NaN for crashed or failed runs."""
    late = result["t"] > t_from
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        form = np.sqrt(np.nanmean(result["form_err"][:, :, late].astype(float) ** 2, axis=(2, 3)))
        est = np.sqrt(np.nanmean(result["pos_err"][:, :, late, 1:].astype(float) ** 2, axis=(2, 3)))
        anchor = np.sqrt(np.nanmean(result["track_err"][:, :, late, 0].astype(float) ** 2, axis=2))
    lost = result["failed"] | (result["crashed"] > 0)
    for a in (form, est, anchor):
        a[lost] = np.nan
    return form, est, anchor, lost


def summarize(configs, result, T, log=print):
    form, est, anchor, lost = formation_metrics(result, T / 2)
    varying = [k for k in configs[0] if len({json.dumps(o.get(k)) for o in configs}) > 1]
    varying += [k for o in configs for k in o if k not in varying and k not in configs[0]]
    varying = list(dict.fromkeys(varying))
    log("\nsecond half of each run (mean ± s.e. over seeds; crashed runs excluded)")
    log("formation: mean |(p_j - p_i) - d_ij*| over ring edges (truth); est: follower position estimation RMSE")
    head = "  ".join(f"{k:>12s}" for k in varying)
    log(f"{head}  {'formation [m]':>15s}  {'est [m]':>7s}  {'anchor [m]':>10s}  crashed")
    for c, o in enumerate(configs):
        m, se = px._mean_se(form[c])
        cols = "  ".join(f"{str(o.get(k, '-')):>12s}" for k in varying)
        log(f"{cols}  {m:7.3f} ± {se:5.3f}  {np.nanmean(est[c]):7.3f}  {np.nanmean(anchor[c]):10.3f}  "
            f"{int(lost[c].sum()):3d}/{lost.shape[1]}")


# -- figure --
def plot(path, out_dir):
    """Formation RMSE (top) and crash rate (bottom) against delay: one column per initial yaw error,
    colour = filter, line style = strategy (dash-dot = absolute control)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.join(px.ROOT, "results", "project", "figures"))   # figure scripts (untracked)
    import project_figures as pf                                    # shared style (sets rcParams)

    configs, result, meta = px.load(path)
    T = float(meta["defaults"]["T"]) if not configs[0].get("T") else configs[0]["T"]
    form, _, _, lost = formation_metrics(result, T / 2)
    defaults = asdict(ClosedLoopConfig())

    def get(o, key):                                                # a field the sweep left at its default
        return o.get(key, defaults[key])

    yaws = sorted({get(o, "init_yaw_deg") for o in configs})
    delays = sorted({get(o, "delay") for o in configs})
    fig, ax = plt.subplots(2, len(yaws), figsize=(3.4 * len(yaws), 4.6), sharey="row", sharex=True,
                           squeeze=False, gridspec_kw={"height_ratios": [3, 2]})
    for a, b, yaw in zip(ax[0], ax[1], yaws):
        for mode, strategies in (("truth", [None]), ("absolute", ["replay"]),
                                 ("displacement", ["ignore", "replay", "transport"])):
            for flt in (["inekf"] if mode == "truth" else FILTERS):
                for st in strategies:
                    ys, lo, hi, crash = [], [], [], []
                    for d in delays:
                        c = next((c for c, o in enumerate(configs) if get(o, "control") == mode
                                  and get(o, "init_yaw_deg") == yaw and get(o, "delay") == d
                                  and (mode == "truth" or (get(o, "filter") == flt and get(o, "strategy") == st))),
                                 None)
                        m, se = px._mean_se(form[c]) if c is not None else (np.nan, np.nan)
                        ys.append(m); lo.append(m - 1.96 * se); hi.append(m + 1.96 * se)
                        crash.append(100 * lost[c].mean() if c is not None else np.nan)
                    x = 1e3 * np.array(delays)
                    if mode == "truth":
                        a.plot(x, ys, color="0.35", lw=1.2, ls=(0, (1, 2.5)), label="ground-truth control")
                        b.plot(x, crash, color="0.35", lw=1.2, ls=(0, (1, 2.5)))
                        continue
                    color = pf.COLOR[flt]
                    ls = "-." if mode == "absolute" else pf.LS[st]
                    marker = "D" if mode == "absolute" else pf.MK[st]
                    lab = (f"{pf.NAME[flt]}, absolute (S3)" if mode == "absolute"
                           else f"{pf.NAME[flt]}, displacement, {pf.STRAT[st]}")
                    a.fill_between(x, lo, hi, color=color, alpha=0.12, lw=0)
                    a.plot(x, ys, color=color, ls=ls, marker=marker, ms=4, lw=pf.LW[flt], zorder=pf.ZO[flt],
                           label=lab)
                    b.plot(x, crash, color=color, ls=ls, marker=marker, ms=4, lw=pf.LW[flt], zorder=pf.ZO[flt])
        a.set_title(f"initial follower yaw error {yaw:.0f}°")
        b.set_xlabel("communication delay [ms]")
        a.set_ylim(0, None)
        b.set_ylim(0, 100)
    ax[0, 0].set_ylabel("formation RMSE [m]\n(surviving runs)")
    ax[1, 0].set_ylabel("runs crashed [%]")
    h, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + "_formation")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return stem + ".png"


# -- CLI --
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", choices=sorted(SWEEPS), default="closed_smoke")
    ap.add_argument("--seeds", type=int, default=4, help="Monte Carlo seeds per configuration")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: all cores)")
    ap.add_argument("--set", nargs="*", metavar="FIELD=VALUE", help="override ClosedLoopConfig fields for all runs")
    ap.add_argument("--out", default=None, help="results file (default results/closed_loop/<sweep>.npz)")
    ap.add_argument("--plot-only", action="store_true", help="only redraw the figure from an existing --out file")
    args = ap.parse_args(argv)

    out = args.out or os.path.join(ROOT, "results", "closed_loop", f"{args.sweep}.npz")
    fig_dir = os.path.join(os.path.dirname(os.path.abspath(out)), "figures")
    if args.plot_only:
        print("wrote", plot(out, fig_dir))
        return

    base = px._parse_set(args.set, ClosedLoopConfig)
    configs = [{**o, **base} for o in SWEEPS[args.sweep]]          # --set wins over the sweep's own fields
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    for o in configs:
        make_cfg(o, 0)                                              # fail fast on an invalid configuration
    T = make_cfg(configs[0], 0).T
    jobs = [(c, s, o, seed) for c, o in enumerate(configs) for s, seed in enumerate(seeds)]
    print(f"sweep={args.sweep} (closed loop): {len(configs)} configs x {len(seeds)} seeds = {len(jobs)} runs on "
          f"{args.workers or os.cpu_count()} workers")

    t0 = time.time()
    result = px.run_jobs(jobs, run_one, len(configs), len(seeds), TIME_SERIES, RUN_SCALARS, args.workers)
    meta = {"sweep": args.sweep, "truth": "pybullet_closed_loop", "seeds": seeds,
            "defaults": asdict(ClosedLoopConfig()), "overrides": base, "wall_s": time.time() - t0,
            "git": px.git_info()}
    if meta["git"]["uncommitted_py"]:
        print(f"note: results produced with uncommitted changes in {meta['git']['uncommitted_py']}")
    px.save(out, configs, seeds, result, meta)
    summarize(configs, result, T)
    print(f"\nsaved {out}  ({time.time() - t0:.0f}s, {int(result['failed'].sum())} failed runs, "
          f"{int(np.nansum(result['crashed']))} crashed)")
    errors = json.loads(result["errors"])
    bugs = {k: e for k, e in errors.items() if e.startswith("BUG")}
    if bugs:
        print(f"\nWARNING: {len(bugs)} runs crashed with a code error; first one, "
              f"config {configs[int(next(iter(bugs)).split(',')[0])]}:\n{next(iter(bugs.values()))}")
    if len(configs) > 1:
        try:
            print("wrote", plot(out, fig_dir))
        except Exception as err:                                    # the results are saved; the figure is extra
            print(f"figure skipped: {type(err).__name__}: {err}")


if __name__ == "__main__":
    main()
