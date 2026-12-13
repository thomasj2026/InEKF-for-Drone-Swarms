"""
Fast synthetic harness without PyBullet: analytic diamond-formation truth (center on a circle with vertical
oscillation, yaw along travel, small roll/pitch wobble) driving the same sensors, comms and filters.
Use it for filter unit tests and quick Monte Carlo sweeps; pybullet_experiment.py runs the same loop on PyBullet truth
by passing recorded states to `simulate(cfg, truth_at)`.
"""

import time
from dataclasses import dataclass, field

import numpy as np

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the DInEKF library
import lie  # noqa: E402
from comms import Network, TOPOLOGIES, directed_pairs
from estimators import DInEKF, DEKF, CentralizedFilter
from sensors import IMU, GPS, PoseSensor, RangeBearingSensor, CYCLE_PAIRS, rot_to_quat


def _rot_xyz(a, b, c):
    """scipy Rotation.from_euler"""
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class DiamondTrajectory:
    """Analytic truth for N=4 drones in a diamond of half-size d (drone 0 = anchor).

    kind: 'circle' (radius r, vertical +-dz wobble), 'figure8' (lemniscate 2r x r, same wobble) or 'helix'
    (the circle climbing at `climb` m/s). One lap takes `period` s; the formation yaw follows the travel direction.
    """

    OFFSETS = np.array([[1.0, 0, 0], [0, -1.0, 0], [-1.0, 0, 0], [0, 1.0, 0]])
    KINDS = ("circle", "figure8", "helix")

    def __init__(self, d=0.5, radius=1.0, period=8.0, z0=1.0, dz=0.1, hover=False, kind="circle", climb=0.05):
        if kind not in self.KINDS:
            raise ValueError(f"trajectory must be one of {self.KINDS}")
        self.d, self.r, self.W, self.z0, self.dz = d, radius, 2 * np.pi / period, z0, dz
        self.hover, self.kind, self.climb = hover, kind, climb

    def _path(self, t):
        """Centre position, velocity and acceleration for the figure-8 and helix."""
        W, r = self.W, self.r
        if self.kind == "figure8":
            s1, c1, s2, c2 = np.sin(W * t), np.cos(W * t), np.sin(2 * W * t), np.cos(2 * W * t)
            c = np.array([r * s1, 0.5 * r * s2, self.z0 + self.dz * s2])
            cd = np.array([r * W * c1, r * W * c2, 2 * W * self.dz * c2])
            cdd = np.array([-r * W**2 * s1, -2 * r * W**2 * s2, 0.0])
        else:                                       # helix: circle + steady climb
            s1, c1 = np.sin(W * t), np.cos(W * t)
            c = np.array([r * c1, r * s1, self.z0 + self.climb * t])
            cd = np.array([-r * W * s1, r * W * c1, self.climb])
            cdd = np.array([-r * W**2 * c1, -r * W**2 * s1, 0.0])
        return c, cd, cdd

    def center(self, t):
        if self.hover:
            return np.array([0.0, 0.0, self.z0]), np.zeros(3), 0.0, 0.0
        if self.kind != "circle":
            c, cd, cdd = self._path(t)
            sp2 = cd[0] ** 2 + cd[1] ** 2              # > 0 everywhere on both paths
            psi = np.arctan2(cd[1], cd[0])
            psid = (cd[0] * cdd[1] - cd[1] * cdd[0]) / sp2
            return c, cd, psi, psid
        W, r = self.W, self.r
        c = np.array([r * np.cos(W * t), r * np.sin(W * t), self.z0 + self.dz * np.sin(2 * W * t)])
        cd = np.array([-r * W * np.sin(W * t), r * W * np.cos(W * t), 2 * W * self.dz * np.cos(2 * W * t)])
        return c, cd, W * t + np.pi / 2, W          # yaw along travel direction, yaw rate

    def state(self, i, t):
        """(R, v, p) of drone i at time t."""
        c, cd, psi, psid = self.center(t)
        Rz = _rot_xyz(0.0, 0.0, psi)
        dRz = psid * lie.hat3([0, 0, 1]) @ Rz
        off = self.d * self.OFFSETS[i]
        p = c + Rz @ off
        v = cd + dRz @ off
        ph = 0.7 * i
        R = _rot_xyz(0.05 * np.sin(2.1 * t + ph), 0.05 * np.cos(1.7 * t + ph), psi)
        return R, v, p

    def X(self, i, t):
        return lie.make(*self.state(i, t))


@dataclass
class SimConfig:
    filter: str = "inekf"              # 'inekf' | 'ekf'
    # 'distributed' (per-drone filters + comms), 'centralized' (one joint filter, exact cross-correlations,
    # no comms: the consistency baseline), 'anchor_only' (drone 0 with IMU + GPS alone; followers not run) or
    # 'isolated' (non-cooperative baseline: every filter runs, but no relative measurements and no messages)
    architecture: str = "distributed"
    strategy: str = "replay"           # 'ignore' | 'discard' | 'replay' | 'transport'
    fusion: str = "split_ci"           # 'split_ci' | 'ci' | 'naive'
    gate_prob: float = 0.999           # chi-square innovation gate (0 disables)
    gate_mode: str = "inflate"         # 'inflate' (down-weight outliers) | 'reject' (skip; locks out at large errors)
    ci_criterion: str = "det"          # CI weight: 'det' (coordinate-invariant) or 'trace' (ablation)
    T: float = 30.0
    dt: float = 1 / 240
    # sensors
    # defaults are commercial off-the-shelf sensors (typical datasheet values):
    gyro_nd: float = 2.44e-4           # rad/s/sqrt(Hz): Bosch BMI088 gyroscope, 0.014 deg/s/sqrt(Hz)
    accel_nd: float = 1.72e-3          # m/s^2/sqrt(Hz): Bosch BMI088 accelerometer, 175 ug/sqrt(Hz)
    gps_rate: float = 10.0
    gps_std: float = 0.02              # m, white: u-blox ZED-F9P with RTK (1 cm + 1 ppm CEP spec, ~2 cm in practice)
    gps_gm_std: float = 0.0            # m, slowly drifting (Gauss-Markov) GNSS error; ~1.5-3 m for a standalone F9P
    gps_gm_tau: float = 60.0           # s, its correlation time
    gps_delay: float = 0.0             # latency of the anchor fix (GPS or pose)
    # anchor absolute sensor: 'gps' (position only) or 'pose' (motion capture such as Vicon: position + attitude,
    # so the anchor's heading is observed directly, also at hover)
    anchor_sensor: str = "gps"
    pose_rate: float = 100.0
    pose_pos_std: float = 0.002        # m
    pose_att_deg: float = 0.5          # deg, isotropic world-frame attitude noise
    rel_rate: float = 20.0
    range_std: float = 0.10            # m: UWB two-way ranging, Qorvo DW3000 (+-10 cm)
    # rad (0.57 deg): OpenMV Cam H7 detecting the neighbour at QVGA (320 x 240, 2.8 mm f/2.0 lens, HFOV 68.8 deg,
    # f_x = 233.7 px, so 1 px = 4.3 mrad = 0.25 deg); 0.01 rad ~ 2.3 px: detection centroid error plus residual
    # calibration error (sub-pixel after intrinsic calibration); 60-150 fps covers the 20 Hz measurement rate
    bearing_std: float = 0.01
    rel_outlier_prob: float = 0.0      # fraction of relative measurements corrupted by an outlier
    rel_outlier_m: float = 2.0         # outlier size: a random offset of this norm added to z, m
    # comms
    comm_rate: float = 10.0
    delay: float = 0.0
    jitter: float = 0.0
    topology: str = "ring"             # communication = relative-sensing graph: 'chain' | 'ring' | 'star' | 'complete'
    latency: str = "uniform"           # 'uniform' (delay +- jitter/2) | 'lognormal' (mean delay, heavy right tail)
    latency_sigma: float = 0.0         # log-normal shape (log-std); 0 = constant delay
    p_drop: float = 0.0
    outage_start: float = 0.0          # communication blackout: every link down for outage_dur seconds
    outage_dur: float = 0.0            # (0 = none); followers dead-reckon on their IMU meanwhile
    # initialization: std of the initial error drawn for followers
    init_att_deg: float = 5.0
    init_pos: float = 0.3
    init_vel: float = 0.1
    init_yaw_deg: float = 0.0          # deterministic extra yaw error on followers
    anchor_att_deg: float = 0.5        # anchor (GPS drone) initial error std
    anchor_pos: float = 0.05
    anchor_vel: float = 0.05
    hover: bool = False
    trajectory: str = "circle"         # 'circle' | 'figure8' | 'helix'
    helix_climb: float = 0.05          # m/s climb rate of the helix
    traj_period: float = 8.0           # s per lap of the formation centre (smaller = faster manoeuvre)
    traj_radius: float = 1.0           # m
    max_age: float = 0.1
    horizon: float = 0.8
    seed: int = 0


@dataclass
class SimResult:
    t: np.ndarray
    pos_err: np.ndarray                # (K, N) position error norm, m
    att_err: np.ndarray                # (K, N) attitude error, deg
    nees: np.ndarray                   # (K, N) full 9-dof NEES
    nees_pos: np.ndarray               # (K, N) 3-dof position-block NEES
    yaw_err: np.ndarray                # (K, N) signed world-frame yaw error, rad
    yaw_std: np.ndarray                # (K, N) the filter's own 1-sigma yaw uncertainty, rad
    vel_err: np.ndarray                # (K, N) velocity error norm, m/s
    rel_err: np.ndarray = None         # (K, N) error of the position relative to the anchor (drone 0), m
    stats: list = field(default_factory=list)
    net_stats: object = None
    filter_cpu_s: float = 0.0          # time spent inside the estimators (all drones), excluding sensors and comms
    # only with simulate(..., record=True): for trajectory / uncertainty plots
    est_pos: np.ndarray = None         # (K, N, 3) estimated position, world frame, m
    true_pos: np.ndarray = None        # (K, N, 3) true position
    pos_cov: np.ndarray = None         # (K, N, 3, 3) the filter's world-frame position covariance, m^2


def _initial_estimate(cfg, X_true, rng, is_anchor):
    s_att = np.deg2rad(cfg.anchor_att_deg if is_anchor else cfg.init_att_deg)
    s_pos = cfg.anchor_pos if is_anchor else cfg.init_pos
    s_vel = cfg.anchor_vel if is_anchor else cfg.init_vel
    R, v, p = lie.unpack(X_true)
    dth = rng.normal(0, s_att, 3)
    if not is_anchor:
        dth[2] += np.deg2rad(cfg.init_yaw_deg)
    R_hat = R @ lie.so3_exp(-dth)
    X_hat = lie.make(R_hat, v + rng.normal(0, s_vel, 3), p + rng.normal(0, s_pos, 3))
    yaw_var = s_att**2 + np.deg2rad(cfg.init_yaw_deg) ** 2 if not is_anchor else s_att**2
    floor = 1e-8                                   # keep P0 invertible when errors are zero
    P0 = np.diag([s_att**2 + floor, s_att**2 + floor, yaw_var + floor]
                 + [s_vel**2 + floor] * 3 + [s_pos**2 + floor] * 3)
    if cfg.filter == "inekf":
        # the errors above are drawn in DEKF coordinates (body attitude, world vel/pos); express the same
        # uncertainty in right-invariant coordinates: phi = R dth, nu = dv + [v]x R dth, rho = dp + [p]x R dth
        R_h, v_h, p_h = lie.unpack(X_hat)
        J = np.eye(9)
        J[0:3, 0:3] = R_h
        J[3:6, 0:3] = lie.hat3(v_h) @ R_h
        J[6:9, 0:3] = lie.hat3(p_h) @ R_h
        P0 = J @ P0 @ J.T
    return X_hat, P0


class Swarm:
    """Sensors, comms and the four drones' filters for one run: everything between the truth and the estimates.

    simulate() drives it with recorded or analytic truth; closed_loop_experiment.py drives it with live PyBullet
    states and feeds the estimates back to the controllers. Call step(t, truth) once per IMU tick (k >= 1).
    """

    def __init__(self, cfg: SimConfig, truth0):
        N = 4
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        seeds = rng.integers(0, 2**31, size=10)
        self.imus = [IMU(cfg.dt, cfg.gyro_nd, cfg.accel_nd, seed=int(seeds[0]) + i) for i in range(N)]
        if cfg.anchor_sensor == "gps":
            self.gps = GPS(cfg.gps_rate, cfg.gps_std, delay=cfg.gps_delay, seed=int(seeds[1]),
                           gm_std=cfg.gps_gm_std, gm_tau=cfg.gps_gm_tau)
        elif cfg.anchor_sensor == "pose":
            self.gps = PoseSensor(cfg.pose_rate, cfg.pose_pos_std, np.deg2rad(cfg.pose_att_deg),
                                  delay=cfg.gps_delay, seed=int(seeds[1]))
        else:
            raise ValueError(f"unknown anchor_sensor {cfg.anchor_sensor!r}")
        if cfg.topology not in TOPOLOGIES:
            raise ValueError(f"topology must be one of {sorted(TOPOLOGIES)}")
        edges = TOPOLOGIES[cfg.topology]               # each drone measures exactly the drones it talks to
        self.rel = RangeBearingSensor(cfg.rel_rate, cfg.range_std, cfg.bearing_std, max_range=3.0,
                                      pairs=directed_pairs(edges), seed=int(seeds[2]))
        self.net = Network(N, edges, rate=cfg.comm_rate, delay=cfg.delay, jitter=cfg.jitter,
                           p_drop=cfg.p_drop, seed=int(seeds[3]), latency=cfg.latency,
                           latency_sigma=cfg.latency_sigma)
        if cfg.outage_dur > 0:
            self.net.outage = (cfg.outage_start, cfg.outage_start + cfg.outage_dur)
        init_rng = np.random.default_rng(int(seeds[4]))
        self.outlier_rng = np.random.default_rng(int(seeds[5]))

        # 'isolated': every drone runs its own filter on its IMU, but no relative measurements are fused and no
        # messages are sent (non-cooperative baseline: drone 0 still has GPS, the followers dead-reckon)
        if cfg.architecture not in ("distributed", "centralized", "anchor_only", "isolated"):
            raise ValueError(f"unknown architecture {cfg.architecture!r}")
        if cfg.architecture == "centralized" and cfg.gps_delay > 0:
            raise ValueError("the centralized baseline processes measurements when taken: use gps_delay = 0")
        self.active = [0] if cfg.architecture == "anchor_only" else list(range(N))
        cls = DInEKF if cfg.filter == "inekf" else DEKF
        self.filters = [None] * N
        for i in self.active:
            X_hat, P0 = _initial_estimate(cfg, lie.make(*truth0[i]), init_rng, i == 0)
            f = cls(i, X_hat, P0, cfg.dt, self.imus[i].noise_psd(),
                    gps_cov=self.gps.covariance() if i == 0 else None, rel_cov_fn=self.rel.covariance,
                    strategy=cfg.strategy, max_age=cfg.max_age, horizon=cfg.horizon,
                    fusion=cfg.fusion, ci_criterion=cfg.ci_criterion, gate_prob=cfg.gate_prob,
                    gate_mode=cfg.gate_mode)
            f.initialize(0.0)
            self.filters[i] = f
        self.central = CentralizedFilter(self.filters) if cfg.architecture == "centralized" else None
        for i in self.active:                   # prime the IMUs with the state at t = 0
            R, v, _ = truth0[i]
            self.imus[i].measure(rot_to_quat(R), v)
        self.latest_rel = {}                    # (i, j) -> newest (possibly outlier-corrupted) relative z
        self.filter_cpu_s = 0.0                 # estimator time only (propagate / update / fuse)

    def step(self, t, truth):
        """One tick: IMU propagation, relative measurements, GPS, comms. Returns this tick's IMU samples."""
        cfg, central = self.cfg, self.central
        samples = {i: self.imus[i].measure(rot_to_quat(truth[i][0]), truth[i][1]) for i in self.active}
        clock = time.perf_counter
        t0 = clock()
        if central is not None:
            central.propagate([samples[i] for i in self.active])
        else:
            for i in self.active:
                self.filters[i].propagate(samples[i], t)
        self.filter_cpu_s += clock() - t0
        positions = np.array([s[2] for s in truth])
        quats = np.array([rot_to_quat(s[0]) for s in truth])
        for m in self.rel.step(positions, quats, t):
            if cfg.rel_outlier_prob > 0 and self.outlier_rng.random() < cfg.rel_outlier_prob:
                u = self.outlier_rng.normal(size=3)
                m.z = m.z + cfg.rel_outlier_m * u / np.linalg.norm(u)
            self.latest_rel[(m.i, m.j)] = m.z
            t0 = clock()
            if central is not None:
                central.update_relative(m)
            elif cfg.architecture == "distributed":
                self.filters[m.i].store_relative(m)
            self.filter_cpu_s += clock() - t0
        for fix in self.gps.step(positions[0], t, truth[0][0]):
            t0 = clock()
            if central is not None:
                central.update_gps(0, fix.data())
            else:
                self.filters[0].update_gps(fix, t)
            self.filter_cpu_s += clock() - t0
        if cfg.architecture == "distributed":
            def message(j):                     # building the outgoing message is estimator work too
                t1 = clock()
                msg = self.filters[j].message()
                self.filter_cpu_s += clock() - t1
                return msg
            self.net.broadcast_due(t, message)
            for msg in self.net.deliver(t):
                t0 = clock()
                self.filters[msg.receiver].on_neighbour_message(msg, t)
                self.filter_cpu_s += clock() - t0
        return samples

    def sync(self):
        """Bring the per-drone filters up to date with the centralized filter (no-op when distributed)."""
        if self.central is not None:
            self.central.sync()

    def metrics(self, truth):
        """Per-drone (pos err, att err deg, NEES, position NEES, yaw err, yaw std, vel err); NaN if not estimated."""
        rows = []
        for i, f in enumerate(self.filters):
            if f is None:                       # drone not estimated (anchor_only followers)
                rows.append((np.nan,) * 7)
                continue
            Xt = lie.make(*truth[i])
            R_h, v_h, p_h = lie.unpack(f.X)
            y_e, y_s = f.yaw_error_std(truth[i][0])
            rows.append((np.linalg.norm(p_h - truth[i][2]),
                         np.degrees(np.linalg.norm(lie.so3_log(truth[i][0].T @ R_h))),
                         f.nees(Xt), f.nees(Xt, slice(6, 9)), y_e, y_s,
                         np.linalg.norm(v_h - truth[i][1])))
        return [list(col) for col in zip(*rows)]

    def rel_errors(self, truth):
        """Per drone: || (p_hat_i - p_hat_0) - (p_i - p_0) ||, the error in the formation geometry, which GPS
        error common to the whole swarm does not affect; NaN if the drone or the anchor is not estimated."""
        f0 = self.filters[0]
        if f0 is None:
            return [np.nan] * len(self.filters)
        d0 = f0.X[:3, 4] - truth[0][2]
        return [np.nan if f is None else float(np.linalg.norm((f.X[:3, 4] - truth[i][2]) - d0))
                for i, f in enumerate(self.filters)]


def simulate(cfg: SimConfig, truth_at=None, record=False) -> SimResult:
    """Run sensors, comms and filters for cfg.T seconds; truth_at(k) -> [(R, v, p)] * 4 at t = k * dt.

    Without truth_at the analytic DiamondTrajectory is used; pybullet_experiment.py passes recorded PyBullet states.
    """
    N = 4
    if truth_at is None:
        traj = DiamondTrajectory(radius=cfg.traj_radius, period=cfg.traj_period, hover=cfg.hover,
                                 kind=cfg.trajectory, climb=cfg.helix_climb)

        def truth_at(k):
            return [traj.state(i, k * cfg.dt) for i in range(N)]
    swarm = Swarm(cfg, truth_at(0))
    filters = swarm.filters

    K = int(round(cfg.T / cfg.dt))
    out_t = []
    pe, ae, ne, npos, ye, ys, ve, re_ = [], [], [], [], [], [], [], []
    rec_est, rec_true, rec_cov = [], [], []
    for k in range(1, K + 1):
        t = k * cfg.dt
        truth = truth_at(k)
        swarm.step(t, truth)
        if k % 12 == 0:                     # log at 20 Hz
            out_t.append(t)
            swarm.sync()
            row_p, row_a, row_n, row_np, row_ye, row_ys, row_v = swarm.metrics(truth)
            pe.append(row_p); ae.append(row_a); ne.append(row_n); npos.append(row_np)
            ye.append(row_ye); ys.append(row_ys); ve.append(row_v)
            re_.append(swarm.rel_errors(truth))
            if record:
                rec_true.append([truth[i][2] for i in range(len(filters))])
                rec_est.append([f.X[:3, 4] if f is not None else np.full(3, np.nan) for f in filters])
                # world-frame position covariance: H P H^T with H the filter's own d(position)/d(error)
                rec_cov.append([(lambda H: H @ f.cov @ H.T)(f._gps_model(f.X)[1]) if f is not None
                                else np.full((3, 3), np.nan) for f in filters])
    res = SimResult(np.array(out_t), np.array(pe), np.array(ae), np.array(ne), np.array(npos),
                    np.array(ye), np.array(ys), np.array(ve), np.array(re_),
                    [f.stats for f in filters if f is not None], swarm.net.stats, swarm.filter_cpu_s)
    if record:
        res.est_pos, res.true_pos, res.pos_cov = np.array(rec_est), np.array(rec_true), np.array(rec_cov)
    return res
