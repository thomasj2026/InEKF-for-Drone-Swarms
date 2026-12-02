# Distributed Invariant EKF for Cooperative Localization of Drone Swarms

<!-- TODO: replace badges/links once available -->
[![Paper](https://img.shields.io/badge/paper-TODO-b31b1b.svg)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

Official implementation of **"TODO: Paper Title"**, submitted to *TODO: Conference Year*.

**Authors:** Thomas Istvan, TODO

> **Status:** under active development. The Lie-group core (`lie.py`), the
> sensor models (`sensors.py`) and the communication model (`comms.py`) are
> complete and tested. The distributed estimators and experiment scripts are
> in progress.

---

## Overview

This repository estimates the full state (attitude, velocity, position) of each
drone in a swarm with a **right-invariant extended Kalman filter (InEKF)** on
the extended pose group SE<sub>2</sub>(3). Only one drone (the *anchor*) has GPS. The other
drones localize themselves through **relative range–bearing measurements** to
their neighbours and through **neighbour state estimates sent over a
communication graph** that may be delayed.

Key properties of the formulation:

- **Estimate-independent error dynamics.** With zero-bias IMU propagation, the
  right-invariant error evolves *exactly* as `e⁺ = Φ(dt) e`, where `Φ` depends
  only on `dt` and gravity.
- **Right-invariant observations.** For GPS, relative position and
  magnetometer, the world-frame Jacobians depend only on neighbour positions,
  not on the observer's own attitude estimate.
- **Realistic sensing.** The IMU uses PSD-specified white noise. GPS fixes
  arrive with a delay and can drop out. Relative measurements combine UWB-like
  range noise with camera-like bearing noise.

The simulation is built on [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones).

<!-- TODO: add a figure, e.g. docs/overview.png (swarm topology + estimation pipeline) -->

## Repository Structure

```
.
├── DInEKF/
│   ├── lie.py           # SO(3)/SE_2(3) maps, Jacobians, adjoint; right-invariant
│   │                    # propagation, process noise, measurement models
│   ├── sensors.py       # IMU, GPS (delay/dropout), range-bearing sensor
│   ├── buffer.py        # per-drone history for delayed fusion (S3 replay, S4 transport)
│   ├── estimators/      # (WIP) centralized / distributed InEKF
│   ├── comms.py         # delayed/lossy neighbour-estimate network (jitter, drops, FIFO)
│   └── simulation.py    # (WIP) experiment driver
├── unit_tests/          # math + PyBullet integration tests
├── gym-pybullet-drones/ # simulator (git submodule)
└── LICENSE
```

### Conventions

| Quantity | Convention |
|---|---|
| State | `X = [[R, v, p], [0, 1, 0], [0, 0, 1]] ∈ SE₂(3)`, with `v` and `p` in the world frame |
| Tangent ordering | `ξ = [φ; ν; ρ]` (rotation, velocity, position) |
| Error | right-invariant: `X = Exp(e) X̂`, correction `X̂⁺ = Exp(K z) X̂` |
| Gravity | `g = [0, 0, -9.8]` m/s² (matches `BaseAviary.G`) |
| Quaternions | PyBullet `(x, y, z, w)`, body-to-world |

## Requirements

- Linux (tested on Ubuntu under WSL2), Python 3.12
- `numpy`, `scipy`, `pybullet`, `gymnasium`, and `gym-pybullet-drones` (installed below)
- No GPU needed

## Installation

```bash
git clone --recurse-submodules <REPO_URL> InEKF-for-Drone-Swarms
cd InEKF-for-Drone-Swarms

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e gym-pybullet-drones   # installs the simulator and its dependencies
```

If you cloned without `--recurse-submodules`, run `git submodule update --init` first.

## Quick Start

Noise-free IMU dead reckoning on PyBullet ground truth:

```python
import sys; sys.path.insert(0, "DInEKF")
import numpy as np
import lie, sensors
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary

env = CtrlAviary(num_drones=1, initial_xyzs=np.array([[0, 0, 1.0]]), ctrl_freq=48, gui=False)
obs, _ = env.reset()
dt = 1 / env.CTRL_FREQ

imu = sensors.IMU(dt, gyro_noise_density=0.0, accel_noise_density=0.0)
imu.measure_from_state(obs[0])                       # initialization sample
X = lie.make(sensors.quat_to_rot(obs[0][3:7]), obs[0][10:13], obs[0][0:3])

for k in range(48):
    obs, *_ = env.step(np.full((1, 4), env.HOVER_RPM))
    m = imu.measure_from_state(obs[0], t=(k + 1) * dt)
    X = lie.propagate(X, m.gyro, m.accel, dt)
env.close()
print("position error [m]:", np.linalg.norm(X[:3, 4] - obs[0][0:3]))
```

## Reproducing the Paper Results

> **TODO:** experiment scripts are not yet released. This section will list
> one command per table/figure, for example:
>
> ```bash
> python DInEKF/simulation.py --config configs/diamond_cycle.yaml --seeds 0-49
> ```

Planned experimental setup: a 4-drone diamond formation with drone 0 as the GPS
anchor, cycle communication graph `0–1–2–3–0` (`sensors.CYCLE_PAIRS`), and a
sweep over communication delay, comparing filters by RMSE and NEES.

## Results

> **TODO:** add the main results table and figures once experiments are final.

| Method | Pos. RMSE [m] | Att. RMSE [deg] | Avg. NEES |
|---|---|---|---|
| TODO | – | – | – |

## Testing

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest unit_tests -q
```

The tests cover the Lie-group identities and analytic-vs-numerical Jacobians.
They also check that the sensor models, driven by a recorded multi-drone
PyBullet flight, reproduce ground truth through the filter's propagation and
measurement models. `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is only needed if other
pytest plugins are installed system-wide (e.g. by ROS).

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{TODO_key,
  title     = {TODO: Paper Title},
  author    = {Istvan, Thomas and TODO},
  booktitle = {TODO: Conference},
  year      = {TODO}
}
```

## License

Released under the [MIT License](LICENSE). The `gym-pybullet-drones` submodule
is distributed under its own license.

## Acknowledgments

The simulation environment is
[gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones)
(Panerati et al., IROS 2021). The InEKF formulation follows Barrau &
Bonnabel, *"The Invariant Extended Kalman Filter as a Stable Observer"*
(IEEE TAC, 2017).
