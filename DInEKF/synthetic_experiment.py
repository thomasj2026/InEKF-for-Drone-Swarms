"""
Fast synthetic harness without PyBullet: analytic diamond-formation truth (center on a circle with vertical
oscillation, yaw along travel, small roll/pitch wobble) driving the same sensors, comms and filters.
Use it for filter unit tests and quick Monte Carlo sweeps; pybullet_experiment.py runs the same loop on PyBullet truth
by passing recorded states to `simulate(cfg, truth_at)`.
"""

from dataclasses import dataclass, field

import numpy as np

import lie
from comms import Network, CYCLE_EDGES
from estimators import DInEKF, DEKF, CentralizedFilter
from sensors import IMU, GPS, RangeBearingSensor, CYCLE_PAIRS, rot_to_quat


def _rot_xyz(a, b, c):
    """scipy Rotation.from_euler"""
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class DiamondTrajectory:
    """Analytic truth for N=4 drones in a diamond of half-size d (drone 0 = anchor)."""

    OFFSETS = np.array([[1.0, 0, 0], [0, -1.0, 0], [-1.0, 0, 0], [0, 1.0, 0]])

    def __init__(self, d=0.5, radius=1.0, period=8.0, z0=1.0, dz=0.1, hover=False):
        self.d, self.r, self.W, self.z0, self.dz = d, radius, 2 * np.pi / period, z0, dz
        self.hover = hover

    def center(self, t):
        if self.hover:
            return np.array([0.0, 0.0, self.z0]), np.zeros(3), 0.0, 0.0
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
    # no comms: the consistency baseline) or 'anchor_only' (drone 0 with IMU + GPS alone; followers not run)
    architecture: str = "distributed"
    strategy: str = "replay"           # 'ignore' | 'discard' | 'replay' | 'transport'
    fusion: str = "split_ci"           # 'split_ci' | 'ci' | 'naive'
    gate_prob: float = 0.999           # chi-square innovation gate (0 disables)
    gate_mode: str = "inflate"         # 'inflate' (down-weight outliers) | 'reject' (skip; locks out at large errors)
    ci_criterion: str = "det"          # CI weight: 'det' (coordinate-invariant) or 'trace' (ablation)
    T: float = 30.0
    dt: float = 1 / 240
    # sensors
    gyro_nd: float = 0.003             # rad/s/sqrt(Hz)
    accel_nd: float = 0.03             # m/s^2/sqrt(Hz)
    gps_rate: float = 10.0
    gps_std: float = 0.1
    gps_delay: float = 0.0
    rel_rate: float = 20.0
    range_std: float = 0.05
    bearing_std: float = 0.01
    rel_outlier_prob: float = 0.0      # fraction of relative measurements corrupted by an outlier
    rel_outlier_m: float = 2.0         # outlier size: a random offset of this norm added to z, m
    # comms
    comm_rate: float = 10.0
    delay: float = 0.0
    jitter: float = 0.0
    p_drop: float = 0.0
    # initialization: std of the initial error drawn for followers
    init_att_deg: float = 5.0
    init_pos: float = 0.3
    init_vel: float = 0.1
    init_yaw_deg: float = 0.0          # deterministic extra yaw error on followers
    anchor_att_deg: float = 0.5        # anchor (GPS drone) initial error std
    anchor_pos: float = 0.05
    anchor_vel: float = 0.05
    hover: bool = False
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
    stats: list = field(default_factory=list)
    net_stats: object = None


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


def simulate(cfg: SimConfig, truth_at=None) -> SimResult:
    """Run sensors, comms and filters for cfg.T seconds; truth_at(k) -> [(R, v, p)] * 4 at t = k * dt.

    Without truth_at the analytic DiamondTrajectory is used; pybullet_experiment.py passes recorded PyBullet states.
    """
    N = 4
    if truth_at is None:
        traj = DiamondTrajectory(radius=cfg.traj_radius, period=cfg.traj_period, hover=cfg.hover)

        def truth_at(k):
            return [traj.state(i, k * cfg.dt) for i in range(N)]
    rng = np.random.default_rng(cfg.seed)
    seeds = rng.integers(0, 2**31, size=10)
    imus = [IMU(cfg.dt, cfg.gyro_nd, cfg.accel_nd, seed=int(seeds[0]) + i) for i in range(N)]
    gps = GPS(cfg.gps_rate, cfg.gps_std, delay=cfg.gps_delay, seed=int(seeds[1]))
    rel = RangeBearingSensor(cfg.rel_rate, cfg.range_std, cfg.bearing_std, max_range=3.0,
                             pairs=CYCLE_PAIRS, seed=int(seeds[2]))
    net = Network(N, CYCLE_EDGES, rate=cfg.comm_rate, delay=cfg.delay, jitter=cfg.jitter,
                  p_drop=cfg.p_drop, seed=int(seeds[3]))
    init_rng = np.random.default_rng(int(seeds[4]))
    outlier_rng = np.random.default_rng(int(seeds[5]))

    if cfg.architecture not in ("distributed", "centralized", "anchor_only"):
        raise ValueError(f"unknown architecture {cfg.architecture!r}")
    if cfg.architecture == "centralized" and cfg.gps_delay > 0:
        raise ValueError("the centralized baseline processes measurements when taken: use gps_delay = 0")
    active = [0] if cfg.architecture == "anchor_only" else list(range(N))
    cls = DInEKF if cfg.filter == "inekf" else DEKF
    truth0 = truth_at(0)
    filters = [None] * N
    for i in active:
        X_hat, P0 = _initial_estimate(cfg, lie.make(*truth0[i]), init_rng, i == 0)
        f = cls(i, X_hat, P0, cfg.dt, imus[i].noise_psd(),
                gps_cov=gps.covariance() if i == 0 else None, rel_cov_fn=rel.covariance,
                strategy=cfg.strategy, max_age=cfg.max_age, horizon=cfg.horizon,
                fusion=cfg.fusion, ci_criterion=cfg.ci_criterion, gate_prob=cfg.gate_prob,
                gate_mode=cfg.gate_mode)
        f.initialize(0.0)
        filters[i] = f
    central = CentralizedFilter(filters) if cfg.architecture == "centralized" else None
    for i in active:                        # prime the IMUs with the state at t = 0
        R, v, _ = truth0[i]
        imus[i].measure(rot_to_quat(R), v)

    K = int(round(cfg.T / cfg.dt))
    out_t = []
    pe, ae, ne, npos, ye, ys, ve = [], [], [], [], [], [], []
    for k in range(1, K + 1):
        t = k * cfg.dt
        truth = truth_at(k)
        samples = {i: imus[i].measure(rot_to_quat(truth[i][0]), truth[i][1]) for i in active}
        if central is not None:
            central.propagate([samples[i] for i in active])
        else:
            for i in active:
                filters[i].propagate(samples[i], t)
        positions = np.array([s[2] for s in truth])
        quats = np.array([rot_to_quat(s[0]) for s in truth])
        for m in rel.step(positions, quats, t):
            if cfg.rel_outlier_prob > 0 and outlier_rng.random() < cfg.rel_outlier_prob:
                u = outlier_rng.normal(size=3)
                m.z = m.z + cfg.rel_outlier_m * u / np.linalg.norm(u)
            if central is not None:
                central.update_relative(m)
            elif cfg.architecture == "distributed":
                filters[m.i].store_relative(m)
        for fix in gps.step(positions[0], t):
            if central is not None:
                central.update_gps(0, fix.pos)
            else:
                filters[0].update_gps(fix, t)
        if cfg.architecture == "distributed":
            net.broadcast_due(t, lambda j: filters[j].message())
            for msg in net.deliver(t):
                filters[msg.receiver].on_neighbour_message(msg, t)
        if k % 12 == 0:                     # log at 20 Hz
            out_t.append(t)
            if central is not None:
                central.sync()
            row_p, row_a, row_n, row_np, row_ye, row_ys, row_v = [], [], [], [], [], [], []
            for i, f in enumerate(filters):
                if f is None:                   # drone not estimated (anchor_only followers)
                    for row in (row_p, row_a, row_n, row_np, row_ye, row_ys, row_v):
                        row.append(np.nan)
                    continue
                Xt = lie.make(*truth[i])
                R_h, v_h, p_h = lie.unpack(f.X)
                row_p.append(np.linalg.norm(p_h - truth[i][2]))
                row_v.append(np.linalg.norm(v_h - truth[i][1]))
                row_a.append(np.degrees(np.linalg.norm(lie.so3_log(truth[i][0].T @ R_h))))
                row_n.append(f.nees(Xt))
                row_np.append(f.nees(Xt, slice(6, 9)))
                y_e, y_s = f.yaw_error_std(truth[i][0])
                row_ye.append(y_e); row_ys.append(y_s)
            pe.append(row_p); ae.append(row_a); ne.append(row_n); npos.append(row_np)
            ye.append(row_ye); ys.append(row_ys); ve.append(row_v)
    return SimResult(np.array(out_t), np.array(pe), np.array(ae), np.array(ne), np.array(npos),
                     np.array(ye), np.array(ys), np.array(ve),
                     [f.stats for f in filters if f is not None], net.stats)
