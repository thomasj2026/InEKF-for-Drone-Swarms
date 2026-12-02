"""
Fast synthetic harness without PyBullet: analytic diamond-formation truth (center on a circle with vertical
oscillation, yaw along travel, small roll/pitch wobble) driving the same sensors, comms and filters.
Use it for filter unit tests and quick Monte Carlo sweeps; simulation.py will run the same loop on PyBullet truth.
"""

from dataclasses import dataclass, field

import numpy as np

import lie
from comms import Network, CYCLE_EDGES
from estimators import DInEKF, DEKF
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
    strategy: str = "replay"           # 'ignore' | 'discard' | 'replay' | 'transport'
    fusion: str = "ci"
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
    return X_hat, P0


def simulate(cfg: SimConfig) -> SimResult:
    N = 4
    traj = DiamondTrajectory(hover=cfg.hover)
    rng = np.random.default_rng(cfg.seed)
    seeds = rng.integers(0, 2**31, size=10)
    imus = [IMU(cfg.dt, cfg.gyro_nd, cfg.accel_nd, seed=int(seeds[0]) + i) for i in range(N)]
    gps = GPS(cfg.gps_rate, cfg.gps_std, delay=cfg.gps_delay, seed=int(seeds[1]))
    rel = RangeBearingSensor(cfg.rel_rate, cfg.range_std, cfg.bearing_std, max_range=3.0,
                             pairs=CYCLE_PAIRS, seed=int(seeds[2]))
    net = Network(N, CYCLE_EDGES, rate=cfg.comm_rate, delay=cfg.delay, jitter=cfg.jitter,
                  p_drop=cfg.p_drop, seed=int(seeds[3]))
    init_rng = np.random.default_rng(int(seeds[4]))

    cls = DInEKF if cfg.filter == "inekf" else DEKF
    filters = []
    for i in range(N):
        X_hat, P0 = _initial_estimate(cfg, traj.X(i, 0.0), init_rng, i == 0)
        f = cls(i, X_hat, P0, cfg.dt, imus[i].noise_psd(),
                gps_cov=gps.covariance() if i == 0 else None, rel_cov_fn=rel.covariance,
                strategy=cfg.strategy, max_age=cfg.max_age, horizon=cfg.horizon,
                fusion=cfg.fusion)
        f.initialize(0.0)
        filters.append(f)
    for i in range(N):                      # prime the IMUs with the state at t = 0
        R, v, _ = traj.state(i, 0.0)
        imus[i].measure(rot_to_quat(R), v)

    K = int(round(cfg.T / cfg.dt))
    out_t = []
    pe, ae, ne, npos = [], [], [], []
    for k in range(1, K + 1):
        t = k * cfg.dt
        truth = [traj.state(i, t) for i in range(N)]
        for i, (R, v, p) in enumerate(truth):
            filters[i].propagate(imus[i].measure(rot_to_quat(R), v), t)
        positions = np.array([s[2] for s in truth])
        quats = np.array([rot_to_quat(s[0]) for s in truth])
        for m in rel.step(positions, quats, t):
            filters[m.i].store_relative(m)
        for fix in gps.step(positions[0], t):
            filters[0].update_gps(fix, t)
        net.broadcast_due(t, lambda j: filters[j].message())
        for msg in net.deliver(t):
            filters[msg.receiver].on_neighbour_message(msg, t)
        if k % 12 == 0:                     # log at 20 Hz
            out_t.append(t)
            row_p, row_a, row_n, row_np = [], [], [], []
            for i, f in enumerate(filters):
                Xt = lie.make(*truth[i])
                R_h, _, p_h = lie.unpack(f.X)
                row_p.append(np.linalg.norm(p_h - truth[i][2]))
                row_a.append(np.degrees(np.linalg.norm(lie.so3_log(truth[i][0].T @ R_h))))
                row_n.append(f.nees(Xt))
                row_np.append(f.nees(Xt, slice(6, 9)))
            pe.append(row_p); ae.append(row_a); ne.append(row_n); npos.append(row_np)
    return SimResult(np.array(out_t), np.array(pe), np.array(ae), np.array(ne), np.array(npos),
                     [f.stats for f in filters], net.stats)
