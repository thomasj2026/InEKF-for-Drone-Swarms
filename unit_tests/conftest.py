"""Shared fixtures: puts DInEKF/ and DInEKF/experiments/ on the path and records one PyBullet flight.

The flight is a 4-drone diamond (drone 0 = GPS anchor) where every drone flies
a small circle with the stock DSLPIDControl controller, so the recorded ground
truth has non-trivial rotation, velocity and acceleration. It is recorded once
per test session and shared by all integration tests.
"""

import os
import sys
from dataclasses import dataclass

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "DInEKF"), os.path.join(ROOT, "DInEKF", "experiments")]

NUM_DRONES = 4
CTRL_FREQ = 48
PYB_FREQ = 240
DURATION = 4.0  # s
DIAMOND = np.array([[1.0, 0.0, 1.0],
                    [0.0, 1.0, 1.0],
                    [-1.0, 0.0, 1.0],
                    [0.0, -1.0, 1.0]])


@dataclass
class Flight:
    dt: float
    t: np.ndarray        # (K,)
    states: np.ndarray   # (K, NUM_DRONES, 20) gym-pybullet-drones state vectors
    gravity: float       # env.G


@pytest.fixture(scope="session")
def flight():
    pytest.importorskip("pybullet")
    pytest.importorskip("gym_pybullet_drones")
    from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
    from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
    from gym_pybullet_drones.utils.enums import DroneModel, Physics

    env = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=NUM_DRONES,
                     initial_xyzs=DIAMOND, physics=Physics.PYB,
                     pyb_freq=PYB_FREQ, ctrl_freq=CTRL_FREQ,
                     gui=False, record=False, user_debug_gui=False)
    try:
        ctrls = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(NUM_DRONES)]
        dt = 1.0 / env.CTRL_FREQ
        obs, _ = env.reset(seed=0)
        ts, states = [0.0], [obs.copy()]
        action = np.zeros((NUM_DRONES, 4))
        radius, omega = 0.3, 2 * np.pi / DURATION
        for k in range(1, int(DURATION * CTRL_FREQ) + 1):
            tk = k * dt
            for i in range(NUM_DRONES):
                offset = radius * np.array([np.cos(omega * tk) - 1, np.sin(omega * tk), 0.1 * tk])
                action[i], _, _ = ctrls[i].computeControlFromState(
                    control_timestep=dt, state=obs[i],
                    target_pos=DIAMOND[i] + offset,
                    target_rpy=np.array([0.0, 0.0, 0.3 * np.sin(omega * tk)]))
            obs, *_ = env.step(action)
            ts.append(tk)
            states.append(obs.copy())
        return Flight(dt=dt, t=np.array(ts), states=np.array(states), gravity=env.G)
    finally:
        env.close()
