"""Parallel Monte Carlo runner: synthetic or PyBullet ground truth -> sensors -> comms -> filters -> results/*.npz.

With `--truth pybullet` the diamond formation is flown in gym-pybullet-drones by DSLPIDControl on ground truth;
since the controller never sees the estimates, each trajectory is recorded once and replayed for every
filter/strategy/seed (identical truth for all comparisons). Seeds give matched noise and comms realizations.

    python DInEKF/experiments/pybullet_experiment.py --sweep stress --seeds 20                  # synthetic truth
    python DInEKF/experiments/pybullet_experiment.py --sweep delay --truth pybullet --seeds 30
    python DInEKF/experiments/pybullet_experiment.py --sweep smoke --set T=5 gps_std=0.2       # override any SimConfig field
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one BLAS thread per worker process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, fields

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))       # DInEKF/experiments/
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]           # sibling experiment scripts + the DInEKF library

import sensors
from synthetic_experiment import DiamondTrajectory, SimConfig, simulate

N = 4
ROOT = os.path.dirname(os.path.dirname(_HERE))          # repository root
DIVERGED_M = 5.0                                     # follower position error that counts as divergence
TIME_SERIES = ("pos_err", "att_err", "vel_err", "nees", "nees_pos", "yaw_err", "yaw_std", "rel_err")    # (C, S, K, N)
RUN_SCALARS = ("cpu_per_delayed_ms", "filter_cpu_ms_per_s", "replay_steps", "fused", "wall_s", "delayed",
               "oosm_replays",  # (C, S)
               "comm_bytes_per_s", "msgs_sent", "msgs_dropped", "msgs_out_of_order",
               # worst-case cost and latency tail (followers; CPU is wall time, steps are deterministic)
               "cpu_delayed_p99_ms", "cpu_delayed_max_ms", "steps_delayed_p99", "steps_delayed_max",
               "latency_p99_ms", "latency_max_ms", "frac_latency_over_horizon", "msgs_received",
               "msgs_lost_in_filter")


def _comm_stats(net_stats, T):
    """Channel totals for one run; comm_bytes_per_s is the delivered payload per drone per second."""
    if net_stats is None:
        return {"comm_bytes_per_s": 0.0, "msgs_sent": 0, "msgs_dropped": 0, "msgs_out_of_order": 0}
    return {"comm_bytes_per_s": net_stats.bytes_delivered / (T * N), "msgs_sent": net_stats.sent,
            "msgs_dropped": net_stats.dropped, "msgs_out_of_order": net_stats.out_of_order}


def _tail_stats(followers, net_stats, horizon):
    """Worst-case cost per delayed message, the latency tail, and messages the filters could not use."""
    cpu = 1e3 * np.array([x for st in followers for x in st.get("delay_cpu_samples", [])], float)
    steps = np.array([x for st in followers for x in st.get("delay_step_samples", [])], float)
    lat = np.asarray(net_stats.delays if net_stats is not None else [], float)
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else 0.0         # noqa: E731
    return {"cpu_delayed_p99_ms": q(cpu, 99), "cpu_delayed_max_ms": q(cpu, 100),
            "steps_delayed_p99": q(steps, 99), "steps_delayed_max": q(steps, 100),
            "latency_p99_ms": 1e3 * q(lat, 99), "latency_max_ms": 1e3 * q(lat, 100),
            "frac_latency_over_horizon": float(np.mean(lat > horizon)) if len(lat) else 0.0,
            "msgs_received": sum(st["msgs"] for st in followers),
            # delivered but unusable: past the history horizon (no z or state at t_s left), or S2 too old
            "msgs_lost_in_filter": sum(st["dropped_stale"] + st["dropped_nomeas"] for st in followers)}


def git_info():
    """Commit hash of the code that produced a results file, and any uncommitted tracked source files."""
    import subprocess

    def git(*args):
        return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True).stdout

    dirty = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()
             if line[3:].endswith(".py")]
    return {"commit": git("rev-parse", "HEAD").strip() or None,
            "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "uncommitted_py": dirty}


# -- sweeps --
def grid(**axes):
    """Cartesian product of the given SimConfig fields -> list of override dicts."""
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(axes[k] for k in keys))]


FILTERS = ["inekf", "ekf"]
# -- project sweeps (final settings: split CI, det weight, chi-square gating) --
DELAYS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
TRAJECTORIES = ["circle", "figure8", "helix"]
STRATEGY_ALL = ["ignore", "discard", "replay", "transport"]
# x the default (BMI088 datasheet) IMU noise densities; the pre-COTS default was ~12x (gyro) / ~17x (accel)
NOISE_SCALES = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
GYRO_ND, ACCEL_ND = SimConfig.gyro_nd, SimConfig.accel_nd
PROJECT_SWEEPS = {
    # E4 (headline): RMSE / NEES / cost vs delay, every strategy, both filters, three trajectories
    "project_delay": grid(trajectory=TRAJECTORIES, filter=FILTERS, strategy=STRATEGY_ALL, delay=DELAYS),
    # E2: initial follower yaw error, ideal comms and 200 ms (S3 vs S4)
    "project_init": grid(filter=FILTERS, init_yaw_deg=[0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 170.0],
                         strategy=["replay"], delay=[0.0])
    + grid(filter=FILTERS, init_yaw_deg=[0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 170.0],
           strategy=["replay", "transport"], delay=[0.2]),
    # E5: delay jitter (out-of-order arrival), symmetric about a 200 ms mean delay (latency 0-400 ms at most)
    "project_jitter": grid(filter=FILTERS, strategy=["ignore", "replay", "transport"], delay=[0.2],
                           jitter=[0.0, 0.1, 0.2, 0.3, 0.4]),
    # E6: packet loss at 200 ms
    "project_drop": grid(filter=FILTERS, strategy=["ignore", "replay", "transport"], delay=[0.2],
                         p_drop=[0.0, 0.1, 0.2, 0.3, 0.5]),
    # E8: IMU noise (gyro and accelerometer densities scaled together) at 200 ms
    "project_noise": [{"filter": f, "strategy": st, "delay": 0.2, "gyro_nd": GYRO_ND * k, "accel_nd": ACCEL_ND * k}
                      for f in FILTERS for st in ["replay", "transport"] for k in NOISE_SCALES],
    # where the invariant structure should matter: large initial attitude errors x long delays, every trajectory
    "project_stress": grid(trajectory=TRAJECTORIES, filter=FILTERS, strategy=["replay", "transport"],
                           delay=[0.2, 0.5], init_yaw_deg=[0.0, 90.0, 150.0, 170.0]),
    # CPU cost per delayed message: run with --workers 1 so timings are not inflated by contention
    "project_timing": grid(filter=FILTERS, strategy=["ignore", "replay", "transport"], delay=DELAYS, T=[10.0]),
    # reference: one joint filter with exact cross-correlations and no communication (delay does not apply)
    "project_central": grid(trajectory=TRAJECTORIES, filter=FILTERS, architecture=["centralized"]),
    # reference: non-cooperative localization (no relative measurements, no messages; followers dead-reckon)
    "project_isolated": grid(trajectory=TRAJECTORIES, filter=FILTERS, architecture=["isolated"]),
    # total estimator CPU per drone per second (distributed strategies + centralized); run with --workers 1
    "project_cost": grid(filter=FILTERS, strategy=["ignore", "replay", "transport"], delay=DELAYS, T=[10.0])
                    + grid(filter=FILTERS, architecture=["centralized"], T=[10.0]),
    # delay x initial-yaw map on the hardest trajectory (heatmaps of settling time / divergence)
    "project_heatmap": grid(trajectory=["figure8"], filter=FILTERS, strategy=["replay", "transport"],
                            delay=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
                            init_yaw_deg=[0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 170.0]),
}
# heavy-tailed (log-normal) latency with a 200 ms mean on the figure-8, against the uniform-jitter extreme; the
# history horizon stays at its 0.8 s default, so the tail can outlive the buffer (those messages are lost)
PROJECT_SWEEPS["project_latency"] = (
    grid(trajectory=["figure8"], filter=FILTERS, strategy=["ignore", "replay", "transport"], delay=[0.2],
         latency=["lognormal"], latency_sigma=[0.0, 0.5, 0.75, 1.0])
    + grid(trajectory=["figure8"], filter=FILTERS, strategy=["ignore", "replay", "transport"], delay=[0.2],
           jitter=[0.4]))

# communication / sensing topology on the 4-drone diamond (figure-8): chain, ring, star, complete graph. Delay 0
# (strategies coincide: Replay only), 200 and 500 ms, plus 200 ms with +-200 ms jitter (out-of-order fallback rate
# against node degree) and the centralized filter on each graph (exact cross-correlations, same measurements)
_TOPO = ["chain", "ring", "star", "complete"]
PROJECT_SWEEPS["project_topology"] = (
    grid(trajectory=["figure8"], topology=_TOPO, filter=FILTERS, strategy=["replay"], delay=[0.0])
    + grid(trajectory=["figure8"], topology=_TOPO, filter=FILTERS, strategy=["ignore", "replay", "transport"],
           delay=[0.2, 0.5])
    + grid(trajectory=["figure8"], topology=_TOPO, filter=FILTERS, strategy=["replay", "transport"], delay=[0.2],
           jitter=[0.4])
    + grid(trajectory=["figure8"], topology=_TOPO, filter=FILTERS, architecture=["centralized"]))

# -- sensor-quality sweeps at 200 ms on the figure-8: every sensor on the same grid, SENSOR_SCALES x its COTS default,
# so they can share one axis (equal multiples), plus realistic extremes outside that grid for each sensor's own plot.
# The IMU counterpart is project_noise_figure8 / project_noise_yaw150 (NOISE_SCALES includes the same grid).
SENSOR_SCALES = [0.5, 1.0, 2.0, 4.0, 8.0]
_SENSE = dict(trajectory=["figure8"], filter=FILTERS, strategy=["replay", "transport"], delay=[0.2])
# anchor GNSS (u-blox ZED-F9P RTK, 2 cm): grid 1-16 cm; extremes 1 m and 3 m white, then a standalone receiver
# (no RTK, 1.5-3 m) as slowly drifting Gauss-Markov error (60 s) plus 0.3 m white noise
PROJECT_SWEEPS["project_gps"] = (
    grid(**_SENSE, gps_std=[SimConfig.gps_std * k for k in SENSOR_SCALES] + [1.0, 3.0])
    + grid(**_SENSE, gps_std=[0.3], gps_gm_std=[0.5, 1.0, 2.0, 3.0]))
# UWB range (Qorvo DW3000, 10 cm): grid 5-80 cm (above ~50 cm, worse than non-line-of-sight UWB: stress test only,
# neighbours are ~0.71 m apart); extreme 2 cm (good line of sight)
PROJECT_SWEEPS["project_range"] = grid(**_SENSE, range_std=[0.02] + [SimConfig.range_std * k for k in SENSOR_SCALES])
# camera bearing (OpenMV H7 at QVGA, 0.01 rad = 0.57 deg ~ 2.3 px): grid 0.29-4.6 deg; extremes 0.1 deg (sub-pixel)
# and 10 deg (no camera: UWB angle-of-arrival class)
PROJECT_SWEEPS["project_bearing"] = grid(**_SENSE, bearing_std=sorted(
    [SimConfig.bearing_std * k for k in SENSOR_SCALES] + [float(np.deg2rad(0.1)), float(np.deg2rad(10.0))]))
for _n in ("gps", "range", "bearing"):
    PROJECT_SWEEPS[f"project_{_n}_yaw150"] = [{**o, "init_yaw_deg": 150.0} for o in PROJECT_SWEEPS[f"project_{_n}"]]

# communication blackout mid-flight: every link down for outage_dur s from t = 10 s, then recovery
PROJECT_SWEEPS["project_outage"] = grid(trajectory=["figure8"], filter=FILTERS, strategy=["replay", "transport"],
                                        delay=[0.2], outage_start=[10.0], outage_dur=[0.0, 5.0, 10.0, 20.0],
                                        T=[50.0])
# the one-factor robustness sweeps repeated on the figure-8 (fast turns: delayed messages are staler)
for _n in ("init", "jitter", "drop", "noise"):
    PROJECT_SWEEPS[f"project_{_n}_figure8"] = [{**o, "trajectory": "figure8"} for o in PROJECT_SWEEPS[f"project_{_n}"]]
# ... and with a large initial follower yaw error, where the two filters' linearizations differ
for _n in ("jitter", "drop", "noise"):
    PROJECT_SWEEPS[f"project_{_n}_yaw150"] = [{**o, "trajectory": "figure8", "init_yaw_deg": 150.0}
                                              for o in PROJECT_SWEEPS[f"project_{_n}"]]
# jitter about a 250 ms mean, so the widest window spans latencies 0-500 ms, the same range as the delay sweeps
PROJECT_SWEEPS["project_jitter250_yaw150"] = grid(trajectory=["figure8"], filter=FILTERS, init_yaw_deg=[150.0],
                                                  strategy=["ignore", "replay", "transport"], delay=[0.25],
                                                  jitter=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])

SWEEPS = {
    **PROJECT_SWEEPS,
    # one configuration, defined entirely by --set (SimConfig defaults otherwise)
    "single": [{}],
    # pipeline check: a few seconds
    "smoke": grid(filter=FILTERS, strategy=["replay", "transport"], delay=[0.2], T=[5.0]),
    # E4: delay sweep x S1-S4 x filter
    "delay": grid(filter=FILTERS, strategy=["ignore", "discard", "replay", "transport"],
                  delay=[0.0, 0.05, 0.1, 0.2, 0.5]),
    # conditions where the S4-S3 gap should separate the filters: long delays, large initial
    # attitude errors, fast manoeuvres
    "stress": grid(filter=FILTERS, strategy=["ignore", "replay", "transport"], delay=[0.2, 0.5],
                   init_yaw_deg=[0.0, 90.0, 170.0], traj_period=[8.0, 4.0]),
    # yaw consistency: in hover the swarm's common yaw (rotation about the anchor) is unobservable, so a
    # consistent filter's yaw sigma must not shrink; the moving circle is the observable control case.
    # anchor_att_deg = 5 gives the common yaw a real prior uncertainty (the 0.5 deg default hides it).
    # 'centralized' isolates the error definition (exact cross-correlations, no CI inflation),
    # 'anchor_only' is the single-agent GPS + IMU case, 'distributed' is the deployed CI filter
    # distributed runs compare CI with split CI; fusion is unused by the other two architectures
    "hover": grid(filter=FILTERS, architecture=["centralized", "anchor_only"], fusion=["ci"],
                  hover=[True, False], T=[120.0], anchor_att_deg=[5.0])
    + grid(filter=FILTERS, architecture=["distributed"], fusion=["ci", "split_ci"],
           hover=[True, False], T=[120.0], anchor_att_deg=[5.0]),
}


def make_cfg(overrides, seed):
    cfg = SimConfig(**{**overrides, "seed": int(seed)})
    need = cfg.delay + cfg.jitter + 0.2              # history must cover the largest delay
    if cfg.horizon < need:
        cfg.horizon = need
    return cfg


# -- PyBullet truth --
def truth_key(cfg):
    return (round(cfg.T, 6), round(cfg.dt, 9), cfg.traj_period, cfg.traj_radius, cfg.hover, cfg.trajectory,
            cfg.helix_climb)


def make_env(traj, dt, physics="PYB", pyb_freq=480, gui=False):
    """CtrlAviary with N CF2X drones at the trajectory's start poses, and one DSLPIDControl per drone."""
    from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
    from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
    from gym_pybullet_drones.utils.enums import DroneModel, Physics

    psi0 = traj.center(0.0)[2]
    start = np.array([traj.state(i, 0.0)[2] for i in range(N)])
    env = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=N, initial_xyzs=start,
                     initial_rpys=np.tile([0.0, 0.0, psi0], (N, 1)), physics=Physics[physics],
                     pyb_freq=pyb_freq, ctrl_freq=int(round(1.0 / dt)), gui=gui, record=False,
                     user_debug_gui=False)
    return env, [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(N)]


def record_pybullet(T, dt, traj_period, traj_radius, hover, warmup=3.0, pyb_freq=480,
                    physics="PYB", gui=False, kind="circle", climb=0.05):
    """Fly the diamond with DSLPIDControl on ground truth; return truth after `warmup` s.

    Returns dict with R (K+1, N, 3, 3), v and p (K+1, N, 3), and the reference-tracking error (K+1, N).
    The warm-up lets take-off transients settle before the filters start (README: filters start after take-off).
    """
    traj = DiamondTrajectory(radius=traj_radius, period=traj_period, hover=hover, kind=kind, climb=climb)
    env, ctrls = make_env(traj, dt, physics, pyb_freq, gui)
    try:
        obs, _ = env.reset(seed=0)
        n_warm, K = int(round(warmup / dt)), int(round(T / dt))
        R = np.empty((K + 1, N, 3, 3))
        v = np.empty((K + 1, N, 3))
        p = np.empty((K + 1, N, 3))
        track = np.empty((K + 1, N))
        action = np.zeros((N, 4))
        for step in range(n_warm + K + 1):
            tau = step * dt
            refs = [traj.state(i, tau) for i in range(N)]
            k = step - n_warm
            if k >= 0:
                for i in range(N):
                    R[k, i] = sensors.quat_to_rot(obs[i, 3:7])
                    v[k, i], p[k, i] = obs[i, 10:13], obs[i, 0:3]
                    track[k, i] = np.linalg.norm(obs[i, 0:3] - refs[i][2])
                if k == K:
                    break
            psi = traj.center(tau)[2]
            for i in range(N):
                action[i], _, _ = ctrls[i].computeControlFromState(
                    control_timestep=dt, state=obs[i], target_pos=refs[i][2],
                    target_vel=refs[i][1], target_rpy=np.array([0.0, 0.0, psi]))
            obs, *_ = env.step(action)
    finally:
        env.close()
    if not np.all(np.isfinite(p)) or track.max() > 1.0:
        raise RuntimeError(f"PyBullet flight failed to track the diamond (max error {track.max():.2f} m)")
    return {"R": R, "v": v, "p": p, "track": track}


_TRUTH = {}                                          # truth_key -> recorded flight (inherited by workers)


def _truth_at(rec):
    R, v, p = rec["R"], rec["v"], rec["p"]
    return lambda k: [(R[k, i], v[k, i], p[k, i]) for i in range(N)]


# -- one run --
def run_one(job):
    """Simulate one (config, seed); return compact arrays, or an error string if the filter failed."""
    c, s, overrides, seed, truth = job
    cfg = make_cfg(overrides, seed)
    truth_at = _truth_at(_TRUTH[truth_key(cfg)]) if truth == "pybullet" else None
    t0 = time.perf_counter()
    try:
        with np.errstate(all="raise"):
            r = simulate(cfg, truth_at)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as err:   # numerical divergence
        return c, s, None, f"{type(err).__name__}: {err}"
    except Exception:                                  # a code bug: keep the sweep alive, report loudly
        import traceback
        return c, s, None, "BUG " + traceback.format_exc(limit=-4)
    followers = r.stats[1:]
    delayed = sum(st["delayed"] for st in followers)
    out = {
        "t": r.t, "pos_err": r.pos_err, "att_err": r.att_err, "nees": r.nees, "nees_pos": r.nees_pos,
        "yaw_err": r.yaw_err, "yaw_std": r.yaw_std, "vel_err": r.vel_err, "rel_err": r.rel_err,
        **_comm_stats(r.net_stats, cfg.T),
        "cpu_per_delayed_ms": 1e3 * sum(st["delay_cpu_s"] for st in followers) / delayed if delayed else 0.0,
        "replay_steps": sum(st["replay_steps"] for st in followers),
        "fused": sum(st["fused"] for st in followers),
        "delayed": delayed,                            # delayed messages handled by S3/S4
        "oosm_replays": sum(st.get("oosm_replays", 0) for st in followers),   # S4: out-of-order -> replayed
        "wall_s": time.perf_counter() - t0,
        **_tail_stats(followers, r.net_stats, cfg.horizon),
        # all estimator work (propagation, updates, fusion, delay handling) per drone per second of flight
        "filter_cpu_ms_per_s": 1e3 * r.filter_cpu_s / (cfg.T * len(r.stats)),
    }
    return c, s, out, None


# -- runner --
def run_sweep(configs, seeds, truth="synthetic", workers=None, physics="PYB", log=print):
    """Run every (config, seed) in parallel; return a dict of stacked arrays (NaN where a run failed)."""
    if truth == "pybullet":
        keys = sorted({truth_key(make_cfg(o, 0)) for o in configs})
        for key in keys:
            T, dt, period, radius, hover, kind, climb = key
            log(f"recording PyBullet flight: {kind} T={T}s dt={dt:.5f} period={period}s radius={radius}m "
                f"hover={hover}")
            _TRUTH[key] = record_pybullet(T, dt, period, radius, hover, physics=physics, kind=kind, climb=climb)
            log(f"  max tracking error {_TRUTH[key]['track'].max():.3f} m")

    jobs = [(c, s, o, seed, truth) for c, o in enumerate(configs) for s, seed in enumerate(seeds)]
    return run_jobs(jobs, run_one, len(configs), len(seeds), TIME_SERIES, RUN_SCALARS, workers, log)


def run_jobs(jobs, run_fn, C, S, series, scalar_keys, workers=None, log=print):
    """Run run_fn(job) -> (c, s, out | None, error | None) over a process pool and stack the outputs into
    (C, S, K, N) time series and (C, S) scalars, NaN where a run failed."""
    res, errors = {}, {}
    workers = workers or os.cpu_count()
    t_start = time.time()
    ctx = mp.get_context("fork")                       # workers inherit _TRUTH without pickling
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(run_fn, j) for j in jobs]
        for n, fut in enumerate(as_completed(futures), 1):
            c, s, out, err = fut.result()
            if err:
                errors[(c, s)] = err
            else:
                res[(c, s)] = out
            if n % max(1, len(jobs) // 20) == 0 or n == len(jobs):
                el = time.time() - t_start
                log(f"  {n}/{len(jobs)} runs  {el:6.0f}s elapsed  ~{el / n * (len(jobs) - n):5.0f}s left")

    if not res:
        raise RuntimeError(f"all {len(jobs)} runs failed; first error:\n{next(iter(errors.values()))}")
    any_out = next(iter(res.values()))
    Kl = len(any_out["t"])
    arrays = {k: np.full((C, S, Kl, N), np.nan, np.float32)
              for k in series}
    scalars = {k: np.full((C, S), np.nan) for k in scalar_keys}
    failed = np.zeros((C, S), bool)
    for (c, s), out in res.items():
        for k in arrays:
            arrays[k][c, s] = out[k]
        for k in scalars:
            scalars[k][c, s] = out[k]
    for (c, s) in errors:
        failed[c, s] = True
    return {"t": any_out["t"], **arrays, **scalars, "failed": failed,
            "errors": json.dumps({f"{c},{s}": e for (c, s), e in errors.items()})}


def save(path, configs, seeds, result, meta):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, configs=json.dumps(configs), seeds=np.asarray(seeds),
                        meta=json.dumps(meta), **result)


def load(path):
    """Load a results file: (configs list, dict of arrays, meta dict)."""
    d = np.load(path, allow_pickle=False)
    arrays = {k: d[k] for k in d.files if k not in ("configs", "meta")}
    return json.loads(str(d["configs"])), arrays, json.loads(str(d["meta"]))


# -- summary --
def follower_metrics(result, t_from):
    """Per (config, seed): follower position RMSE (m), mean attitude error (deg), mean NEES, diverged flag."""
    late = result["t"] > t_from
    pe = result["pos_err"][:, :, late, 1:].astype(float)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN slices: drones a run did not estimate
        present = np.isfinite(pe).any(axis=2, keepdims=True)      # anchor_only runs have no followers
        diverged = (result["failed"] | (~np.isfinite(pe) & present).any(axis=(2, 3))
                    | (np.nanmax(pe, axis=(2, 3)) > DIVERGED_M))
        rmse = np.sqrt(np.nanmean(pe ** 2, axis=(2, 3)))
        att = np.nanmean(result["att_err"][:, :, late, 1:], axis=(2, 3))
        nees = np.nanmean(result["nees"][:, :, late, 1:], axis=(2, 3))
    for a in (rmse, att, nees):
        a[diverged] = np.nan
    return rmse, att, nees, diverged


def velocity_rmse(result, t_from, diverged):
    """Per (config, seed) follower velocity RMSE (m/s) over t > t_from; NaN for diverged runs."""
    if "vel_err" not in result:                                   # results files from before vel_err was logged
        return np.full(diverged.shape, np.nan)
    ve = result["vel_err"][:, :, result["t"] > t_from, 1:].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = np.sqrt(np.nanmean(ve ** 2, axis=(2, 3)))
    v[diverged] = np.nan
    return v


def anees(result, c, key="nees", dof=9, alpha=0.05, exclude=None):
    """Average NEES over Monte Carlo runs for config c, with its two-sided chi-square confidence band.

    Returns (anees (K, N), lo, hi): for M runs, M * ANEES ~ chi2(M * dof) when the filter is consistent, so
    the band is chi2.ppf([alpha/2, 1 - alpha/2], M * dof) / M. Above `hi` the filter is overconfident, below
    `lo` conservative (expected with CI). Runs flagged in `exclude` (e.g. diverged) and failed runs are left out.
    """
    from scipy.stats import chi2
    x = result[key][c].astype(float)                               # (S, K, N)
    keep = ~result["failed"][c] if exclude is None else ~(result["failed"][c] | exclude)
    x = x[keep]
    M = len(x)
    if M == 0:
        return np.full(x.shape[1:], np.nan), np.nan, np.nan
    lo, hi = chi2.ppf([alpha / 2, 1 - alpha / 2], M * dof) / M
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=0), lo, hi


def anees_summary(result, t_from, diverged, key="nees", dof=9):
    """Per config: follower ANEES averaged over t > t_from, and the fraction of (time, follower) samples
    whose ANEES lies inside the 95% band. Returns arrays (C,), (C,), plus the band per config."""
    late = result["t"] > t_from
    C = result[key].shape[0]
    mean, inside, lo, hi = (np.full(C, np.nan) for _ in range(4))
    for c in range(C):
        a, lo[c], hi[c] = anees(result, c, key, dof, exclude=diverged[c])
        a = a[late, 1:]
        if np.isfinite(a).any():
            mean[c] = np.nanmean(a)
            inside[c] = np.mean((a >= lo[c]) & (a <= hi[c]))
    return mean, inside, lo, hi


def convergence_time(result, c, key="att_err", factor=2.0, floor=0.0, diverged=None, smooth_s=2.0):
    """Per (seed, follower) settling time: when the error enters, and then stays within, `factor` x its
    steady-state level.

    The error is first passed through a centred moving median of `smooth_s` seconds, which removes brief
    spikes (shorter than about smooth_s / 2) that a converged filter still shows, without shifting when the
    error actually settles. The steady-state level is the per-drone median, over the non-diverged seeds of
    config c, of each run's smoothed error in the last third of the run, so a run that settles at a worse
    level counts as not converged. Runs that never settle, or that diverged, give NaN.
    Returns (S, N-1) seconds since the filters started.
    """
    from scipy.ndimage import median_filter
    t = result["t"]
    e = result[key][c][:, :, 1:].astype(float)                     # (S, K, F)
    e = np.where(np.isfinite(e), e, np.inf)                        # NaN never counts as settled
    win = max(1, int(round(smooth_s / (t[1] - t[0])))) | 1          # odd number of samples
    e = median_filter(e, size=(1, win, 1), mode="nearest")
    bad = result["failed"][c] | (diverged if diverged is not None else False)
    tail = e[:, t > t[-1] * 2 / 3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        level = np.nanmedian(np.nanmedian(np.where(np.isfinite(tail), tail, np.nan)[~bad], axis=1), axis=0)
    thr = np.maximum(factor * level, floor)
    out = np.full(e.shape[0::2], np.nan)
    for s in range(e.shape[0]):
        if bad[s]:
            continue
        for f in range(e.shape[2]):
            above = np.where(~(e[s, :, f] <= thr[f]))[0]
            if len(above) == 0:
                out[s, f] = 0.0
            elif above[-1] + 1 < len(t):
                out[s, f] = t[above[-1] + 1]
    return out


def _mean_se(x):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def summarize(configs, result, T, log=print):
    rmse, att, nees, div = follower_metrics(result, T / 2)
    vel = velocity_rmse(result, T / 2, div)
    an, an_in, an_lo, an_hi = anees_summary(result, T / 2, div)
    keys = list(dict.fromkeys(k for o in configs for k in o))           # union: centralized configs lack strategy
    varying = [k for k in keys if len({json.dumps(o.get(k)) for o in configs}) > 1]
    log("\nfollower metrics over the second half of each run (mean ± s.e. over seeds; diverged runs excluded)")
    log("ANEES: 9-dof NEES averaged over runs, [in band] = share of samples inside the 95% chi-square band")
    head = "  ".join(f"{k:>12s}" for k in varying)
    log(f"{head}  {'pos RMSE [m]':>16s}  {'vel [m/s]':>9s}  {'att [deg]':>9s}  {'ANEES [in band]':>16s}  "
        f"{'CPU/msg [ms]':>12s}  {'comm [B/s]':>10s}  diverged")
    for c, o in enumerate(configs):
        m, se = _mean_se(rmse[c])
        cpu = np.nanmean(result["cpu_per_delayed_ms"][c])
        comm = np.nanmean(result["comm_bytes_per_s"][c]) if "comm_bytes_per_s" in result else np.nan
        cols = "  ".join(f"{str(o.get(k, '-')):>12s}" for k in varying)
        log(f"{cols}  {m:9.3f} ± {se:5.3f}  {np.nanmean(vel[c]):9.3f}  {np.nanmean(att[c]):9.2f}  "
            f"{an[c]:8.2f} [{100 * an_in[c]:3.0f}%]  {cpu:12.2f}  {comm:10.0f}  {int(div[c].sum()):3d}/{div.shape[1]}")

    # S4 - S3 gap with matched seeds, per filter and condition (the headline comparison)
    others = [k for k in varying if k not in ("filter", "strategy")]
    idx = {json.dumps(o, sort_keys=True): c for c, o in enumerate(configs)}
    rows = []
    for c, o in enumerate(configs):
        if o.get("strategy") != "replay":
            continue
        c4 = idx.get(json.dumps({**o, "strategy": "transport"}, sort_keys=True))
        if c4 is None:
            continue
        gap = rmse[c4] - rmse[c]
        rel = gap / rmse[c]
        rows.append((o, _mean_se(gap), _mean_se(100 * rel)))
    if rows:
        log("\nTransport - Replay, follower pos RMSE (matched seeds; > 0 means Transport is worse)")
        log("  ".join(f"{k:>12s}" for k in ["filter"] + others) + f"  {'gap [mm]':>16s}  {'gap [%]':>14s}")
        for o, (g, gse), (r, rse) in rows:
            cols = "  ".join(f"{str(o.get(k, "-")):>12s}" for k in ["filter"] + others)
            log(f"{cols}  {1e3 * g:8.1f} ± {1e3 * gse:5.1f}  {r:6.1f} ± {rse:5.1f}")


# -- CLI --
def _parse_set(items, cls=SimConfig):
    types = {f.name: f.type for f in fields(cls)}
    out = {}
    for item in items or []:
        k, v = item.split("=", 1)
        if k not in types:
            raise SystemExit(f"unknown {cls.__name__} field {k!r}")
        typ = {"float": float, "int": int, "str": str, "bool": lambda x: x.lower() in ("1", "true", "yes")}[
            types[k] if isinstance(types[k], str) else types[k].__name__]
        out[k] = typ(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", choices=sorted(SWEEPS), default="smoke")
    ap.add_argument("--truth", choices=["synthetic", "pybullet"], default="synthetic")
    ap.add_argument("--seeds", type=int, default=4, help="Monte Carlo seeds per configuration")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: all cores)")
    ap.add_argument("--physics", default="PYB", help="PyBullet physics: PYB, DYN, PYB_GND_DRAG_DW, ...")
    ap.add_argument("--set", nargs="*", metavar="FIELD=VALUE", help="override SimConfig fields for all runs")
    ap.add_argument("--out", default=None, help="results file (default results/sweeps/<sweep>_<truth>.npz)")
    args = ap.parse_args(argv)

    base = _parse_set(args.set)
    configs = [{**base, **o} for o in SWEEPS[args.sweep]]
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    out = args.out or os.path.join(ROOT, "results", "sweeps", f"{args.sweep}_{args.truth}.npz")
    T = make_cfg(configs[0], 0).T
    print(f"sweep={args.sweep} truth={args.truth}: {len(configs)} configs x {len(seeds)} seeds "
          f"= {len(configs) * len(seeds)} runs on {args.workers or os.cpu_count()} workers")

    t0 = time.time()
    result = run_sweep(configs, seeds, args.truth, args.workers, args.physics)
    meta = {"sweep": args.sweep, "truth": args.truth, "physics": args.physics, "seeds": seeds,
            "defaults": asdict(SimConfig()), "overrides": base, "wall_s": time.time() - t0, "git": git_info()}
    if meta["git"]["uncommitted_py"]:
        print(f"note: results produced with uncommitted changes in {meta['git']['uncommitted_py']}")
    save(out, configs, seeds, result, meta)
    summarize(configs, result, T)
    n_fail = int(result["failed"].sum())
    print(f"\nsaved {out}  ({time.time() - t0:.0f}s, {n_fail} failed runs)")
    errors = json.loads(result["errors"])
    bugs = {k: e for k, e in errors.items() if e.startswith("BUG")}
    if bugs:
        print(f"\nWARNING: {len(bugs)} runs crashed with a code error (not divergence); first one, "
              f"config {configs[int(next(iter(bugs)).split(',')[0])]}:\n{next(iter(bugs.values()))}")


if __name__ == "__main__":
    main()
