# Delay-Compensated Distributed Invariant Kalman Filtering for Multi-Quadrotor Cooperative Localization

<!-- TODO: replace badges/links once available -->
[![Paper](https://img.shields.io/badge/paper-TODO-b31b1b.svg)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

Official implementation of **"Delay-Compensated Distributed Invariant Kalman Filtering for Multi-Quadrotor Cooperative Localization"**, submitted to *TODO: Conference Year*.

**Authors:** Thomas Istvan, TODO

> **Status:** under active development. The Lie-group core, sensor models,
> communication channel, history buffer, and both distributed filters (DInEKF
> and DEKF) are complete and tested. The PyBullet experiment driver
> (`simulation.py`) is in progress.

---

## Overview

Each drone in a four-quadrotor swarm estimates its attitude, velocity and
position on the extended pose group SE<sub>2</sub>(3) with a **distributed
right-invariant EKF (DInEKF)**. Only one drone (the *anchor*) has GPS. The
others localize through **body-frame relative measurements** of their
neighbours, fused with **neighbour estimates sent over a delayed, lossy
communication channel**.

We compare the DInEKF with a **distributed error-state EKF (DEKF)** that shares
the same code and differs only in the error definition, under four
delayed-fusion strategies:

| Strategy | What it does |
|---|---|
| **S1 Ignore** | Fuse the delayed estimate as if it were current |
| **S2 Discard** | Drop messages older than a threshold; otherwise S1 |
| **S3 Replay** | Roll back to the send time, fuse, then re-propagate and re-apply later updates |
| **S4 Transport** | Compute the correction at the send time and carry it forward in closed form, with no replay |

Key properties of the formulation:

- **Estimate-independent error dynamics.** With zero-bias IMU propagation, the
  right-invariant error evolves *exactly* as `e⁺ = Φ(dt) e`, where `Φ` depends
  only on `dt` and gravity. This is what makes S4 cheap for the DInEKF.
- **Right-invariant relative observations.** The relative-measurement
  Jacobian depends only on the neighbour's position estimate, not on the
  observer's own attitude estimate.
- **Consistent fusion.** Neighbour estimates are fused with covariance
  intersection (CI), since cross-correlations between drones are unknown.
- **Realistic sensing.** The IMU uses PSD-specified white noise. GPS fixes
  arrive with a delay and can drop out. Relative measurements combine UWB-like
  range noise with camera-like bearing noise.

The simulation is built on [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones).

<!-- TODO: add a figure, e.g. docs/overview.png (swarm topology + estimation pipeline) -->

## Repository Structure

```
.
├── DInEKF/
│   ├── lie.py             # SO(3)/SE_2(3) maps, Jacobians, adjoint; right-invariant
│   │                      # propagation, process noise, measurement models
│   ├── sensors.py         # IMU, GPS (delay/dropout), range-bearing sensor
│   ├── comms.py           # delayed/lossy neighbour-estimate network (jitter, drops, FIFO)
│   ├── buffer.py          # per-drone history for delayed fusion (S3 replay, S4 transport)
│   ├── estimators/
│   │   ├── base.py        # shared filter logic: GPS, CI fusion, S1–S4, NEES
│   │   ├── inekf.py       # DInEKF (right-invariant error, closed-form Φ)
│   │   └── ekf.py         # DEKF baseline (error-state EKF, stored-F transport)
│   ├── synthetic.py       # analytic diamond-formation harness (no PyBullet)
│   └── simulation.py      # (WIP) PyBullet experiment driver
├── unit_tests/            # math, sensor, comms, buffer and filter tests
├── gym-pybullet-drones/   # simulator (git submodule)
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
| Drones | 0-indexed; drone 0 is the GPS anchor; communication graph is the cycle `0–1–2–3–0` |

## Requirements

- Linux (tested on Ubuntu under WSL2), Python 3.12
- `numpy`, `scipy`, `pybullet`, `gymnasium`, and `gym-pybullet-drones` (installed below)
- No GPU needed

## Installation

```bash
git clone --recurse-submodules https://github.com/thomasj2026/InEKF-for-Drone-Swarms.git
cd InEKF-for-Drone-Swarms

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e gym-pybullet-drones   # installs the simulator and its dependencies
```

If you cloned without `--recurse-submodules`, run `git submodule update --init` first.

## Quick Start

Run both filters on the synthetic 4-drone diamond with a 200 ms communication
delay, and compare the delay strategies (about 12 s):

```python
import sys; sys.path.insert(0, "DInEKF")
import numpy as np
from synthetic import SimConfig, simulate

for flt in ("inekf", "ekf"):
    for strat in ("ignore", "replay", "transport"):
        r = simulate(SimConfig(filter=flt, strategy=strat, delay=0.2, T=10, seed=0))
        late = r.t > 5
        rmse = np.sqrt((r.pos_err[late, 1:] ** 2).mean())
        print(f"{flt:5s} {strat:9s} follower position RMSE = {rmse:.3f} m")
```

`SimConfig` also sets noise levels, packet loss (`p_drop`), jitter, the fusion
rule (`fusion="ci"` or `"naive"`) and the initial errors. `simulate` returns
per-drone position and attitude errors and NEES over time.

## Reproducing the Paper Results

> **TODO:** experiment scripts are not yet released. This section will list
> one command per table/figure, for example:
>
> ```bash
> python DInEKF/simulation.py --config configs/diamond_cycle.yaml --seeds 0-49
> ```

Planned experimental setup: a 4-drone diamond formation following a circular
trajectory, drone 0 as the GPS anchor, and the cycle communication graph. The
main experiment sweeps the communication delay τ ∈ {0, 50, 100, 200, 500} ms
over S1–S4 for both filters, with 20–50 Monte Carlo seeds per configuration.
Secondary experiments vary packet loss, IMU noise, initial attitude error and
hop distance from the anchor.

## Results

> **TODO:** add the main results table and figures once experiments are final.

| Method | Delay | Strategy | Pos. RMSE [m] | Att. RMSE [deg] | Avg. NEES | CPU / delayed msg |
|---|---|---|---|---|---|---|
| DInEKF | TODO | TODO | – | – | – | – |
| DEKF | TODO | TODO | – | – | – | – |

## Testing

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest unit_tests -q
```

The 75 tests (about 25 s) cover:
- the Lie-group identities, and the analytic Jacobians of both filters against
  finite differences;
- the sensor models on a recorded multi-drone PyBullet flight;
- the communication channel's timing, drops and matched random realizations;
- S3 replay and S4 transport, checked against on-time fusion with both a
  linear Kalman filter and the SE₂(3) filter;
- the full sensors → comms → filters loop, on synthetic and PyBullet ground
  truth.

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is only needed if other pytest plugins are
installed system-wide (e.g. by ROS).

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{TODO_key,
  title     = {Delay-Compensated Distributed Invariant Kalman Filtering for Multi-Quadrotor Cooperative Localization},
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
(IEEE TAC, 2017). The delayed-update transport builds on Larsen et al.
(CDC 1998), Alexander (SPIE 1991), and the stored-transition re-propagation of
D-GVIO (Luo et al., 2026).
