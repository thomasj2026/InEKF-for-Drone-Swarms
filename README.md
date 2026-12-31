# Delay-Compensated Distributed Invariant Kalman Filtering for Multi-Quadrotor Cooperative Localization

**Author:** Thomas Istvan · [MIT License](LICENSE)

## Scope

A swarm of four quadrotors in which only one drone (the anchor) has GPS. The other drones localize through
range–bearing measurements of their neighbours, fused with the neighbours' estimates, which arrive over a delayed,
lossy link. The question: **can the log-linear error dynamics of an invariant filter make delayed-measurement
handling cheap without losing accuracy or consistency?**

## What was done

- **Filters:** a distributed right-invariant EKF on SE₂(3) (**DInEKF**), and an error-state EKF (**DEKF**) that shares
  all of its code except the error definition.
- **Fusion:** neighbour estimates are fused with split covariance intersection, and outliers are down-weighted with
  χ² gating.
- **Four delay strategies:** S1 Ignore, S2 Discard, S3 Replay (roll back and re-propagate) and S4 Transport (carry
  the correction forward with one matrix). For the DInEKF that matrix is closed-form and does not depend on the
  estimate, so S4 is exact.
- **Baselines:** a centralized joint filter and a non-cooperative one (each drone on its own IMU).
- **Simulation:** gym-pybullet-drones (Crazyflie CF2X), with sensor noise from off-the-shelf datasheets: BMI088 IMU,
  ZED-F9P RTK GPS, DW3000 UWB range and camera bearing.
- **Experiments:** Monte Carlo sweeps over delay, jitter, packet loss, initial heading error, sensor quality,
  communication topology and trajectory, plus closed-loop formation flight.

## Results

Figure-8 trajectory, follower position RMSE, 30 runs per point:

| Delay | Ignore | Replay (S3) | Transport (S4) |
|---|---|---|---|
| 0 ms   | 2.6 cm | 2.6 cm | 2.6 cm |
| 100 ms | 11 cm  | 2.7 cm | 2.7 cm |
| 300 ms | 44 cm  | 3.0 cm | 3.1 cm |
| 500 ms | 134 cm | 3.3 cm | 3.5 cm |

- **Transport is exact for the DInEKF.** With no other update inside the delay window, it reproduces Replay to
  10⁻¹⁴ m. For the DEKF the gap reaches up to 7 mm.
- **Transport costs a constant amount per delayed message.** It takes 0.7–0.9 ms per message; Replay grows from
  1.4 to 5.6 ms between 50 and 500 ms of delay.
- **The DInEKF converges from large heading errors.** With a 150–170° initial yaw error it diverged in 0 of 720 runs;
  the DEKF diverged in 309. Near the truth the two filters behave the same.
- **Distribution costs a little accuracy.** The centralized filter reaches 1.3 cm against 2.6 cm for the distributed
  ones. Without cooperation the followers drift by hundreds of metres.
- **Closed loop:** at 200 ms delay, the formation error is 4.6 cm with Transport and 20 cm with Ignore. The
  truth-controlled baseline is 3.0 cm.

## Setup

```bash
git clone --recurse-submodules https://github.com/thomasj2026/InEKF-for-Drone-Swarms.git
cd InEKF-for-Drone-Swarms
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e gym-pybullet-drones
```

## Running

```bash
# tests (125, about 1.5 min)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest unit_tests -q

# quick smoke run
python DInEKF/experiments/pybullet_experiment.py --sweep smoke

# delay sweep on PyBullet truth (other sweeps: --help)
python DInEKF/experiments/pybullet_experiment.py --sweep project_delay --truth pybullet --seeds 30

# Transport vs Replay from identical filter state
python DInEKF/experiments/transport_equivalence.py --truth pybullet --seeds 3

# closed-loop formation flight
python DInEKF/experiments/closed_loop_experiment.py --sweep closed_reduced --seeds 10
```

Results are written to `results/` as `.npz` files and logs.

## Code

| Path | Contents |
|---|---|
| `DInEKF/lie.py` | SO(3) and SE₂(3) maps, Jacobians, Φ, measurement models |
| `DInEKF/sensors.py`, `comms.py`, `buffer.py` | Sensor noise models, network channel, history buffer for S3 and S4 |
| `DInEKF/estimators/` | DInEKF, DEKF, shared delay logic, centralized baseline |
| `DInEKF/experiments/` | Monte Carlo, transport-equivalence and closed-loop runners |
| `unit_tests/` | Tests for the math, sensors, comms, buffer, filters and experiments |

Built on [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) (Panerati et al., IROS 2021). The
InEKF follows Barrau & Bonnabel, *The Invariant Extended Kalman Filter as a Stable Observer* (IEEE TAC, 2017).
