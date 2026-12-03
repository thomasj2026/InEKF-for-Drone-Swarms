# Delay-Compensated Distributed Invariant Kalman Filtering for Multi-Quadrotor Cooperative Localization

MAE 6870 — Embodied Collective Intelligence · Final Project

## Research Overview

This project investigates **Distributed Invariant Extended Kalman Filtering (DInEKF)** for cooperative localization of a four-quadrotor swarm under **inter-agent communication delay**. Each quadrotor estimates its attitude, velocity, and position on the Lie group $SE_2(3)$ from simulated inertial measurements, relative observations of neighboring drones, and GPS position fixes available to a single anchor drone. Neighbor estimates are exchanged over a lossy, delayed communication channel.

Most distributed invariant filters assume neighbor information arrives synchronously. The one decentralized invariant system we found that handles delay (D-GVIO, Luo et al. 2026) argues the invariant filter's advantage under delay from theory but does not test it experimentally. This project:

1. **Reproduces** the known accuracy and consistency advantage of a DInEKF over a comparably implemented **Distributed EKF (DEKF)** under ideal communication.
2. **Studies how communication delay affects** both filters, using standard delayed-fusion strategies.
3. **Provides the first controlled delay sweep** (to our knowledge) comparing DInEKF and DEKF under four delayed-fusion strategies: ignore, discard, buffer-and-replay, and closed-form invariant transport. The transport exploits the InEKF's state-independent error dynamics, building on the stored-transition-matrix re-propagation of D-GVIO. The question is whether it matches full buffer-and-replay for the DInEKF but not for the DEKF.

A secondary closed-loop study examines whether differences in estimation quality produce measurable differences in diamond-formation tracking.

## Related Work and Research Gap

| Work | Contribution | Communication assumption |
| --- | --- | --- |
| Xu et al., *IEEE TCST* 2023 | DIEKF with covariance intersection (CI) extended to matrix Lie groups; more accurate and consistent than a quaternion-based DEKF | One-hop neighbors, synchronous |
| Zhou et al., arXiv 2405.04000, 2024 | DInEKF for 3-D cooperative localization; demonstrated on four Crazyflie 2.1 drones; outperforms a standard DEKF | Synchronous |
| Li et al., arXiv 2409.07933, 2024; *ICRA* 2025 | CI-based distributed invariant KF for pose estimation and object-level multi-robot SLAM | Static graph, synchronous |
| Zhou, Liu, Wang, *IEEE RA-L* 2026 | Distributed 3-D CL on $SE_{2+l}(3)$ with CI; consistency analysis | Neighbor estimates assumed available at the current timestep; delay, loss, and out-of-sequence data not modeled |
| Ruan & Zhou, arXiv 2409.17997, 2024 | Distributed invariant UKF with inverse CI | Intermittent measurements, time-varying topology; no delay |
| Luo et al., D-GVIO, arXiv 2603.01404, 2026 | Decentralized GNSS-visual-inertial estimation with a left-invariant EKF and CI. Collaboration happens through **co-observed landmarks**, not inter-agent relative measurements. Delayed updates are re-propagated with stored transition matrices (Alexander 1991), $\xi_m = (\prod F)\,\xi_k$, which stay valid because the L-IEKF's matrices depend only on IMU data | Communication and computational delay handled, but **delay magnitudes never reported or varied, no EKF-vs-InEKF comparison under delay, and no comparison with full recomputation**; the benefit is argued from theory |
| Tasooji & Marquez, *IEEE/ASME TMech* 2023 | Decentralized event-triggered cooperative localization under random delays, using state augmentation | EKF-based; no Lie-group structure |
| Delayed EKFs for cooperative localization (AUV/USV literature) | Delay compensation for vector-space EKFs | Delay modeled, but no Lie-group or invariant structure |
| Khosravian et al., *Automatica* 2016 | Observer–predictor for invariant systems on Lie groups with delayed outputs | Single agent; sensor delay |
| Delama et al., *RSS* 2026 | Equivariant filter on Gal(3) estimating an unknown GNSS delay online; the EqF stays consistent at 100–500 ms while an online-delay EKF becomes inconsistent and diverges at 500 ms | Single agent; sensor delay only |

**Gap:** sensor delay on Lie groups is well studied for a **single agent**: Khosravian et al. 2016, and Delama et al. 2026, whose single-vehicle result (geometric filter consistent, EKF not) motivates our hypothesis. Communication delay in cooperative localization has been studied for **vector-space EKFs**. For **distributed invariant filters**, D-GVIO already uses invariant re-propagation to handle delayed updates, so the *mechanism* is not new. What is missing is **evidence**: no study we found systematically sweeps inter-agent delay and measures whether, and by how much, the invariant structure improves accuracy, consistency, and compensation cost compared with an EKF. This project fills that gap with a controlled simulation study on a quadrotor swarm with body-frame relative measurements. *(To verify: complete a citation search of works citing Xu et al. 2023 and Zhou et al. 2024 before final submission.)*

## Research Questions

1. **RQ1 (reproduction):** Under ideal communication, does the DInEKF outperform the DEKF in accuracy, consistency (NEES), and convergence from large initial attitude errors?
2. **RQ2 (delay sensitivity):** How do accuracy and consistency of each filter degrade as inter-agent communication delay increases?
3. **RQ3 (compensation):** How do delayed-fusion strategies (ignore, discard, buffer-and-replay, invariant transport) compare in accuracy, consistency, and computational cost?
4. **RQ4 (invariance benefit):** Does invariant transport match buffer-and-replay for the DInEKF but not for the DEKF?
5. **RQ5 (robustness):** How do packet loss, IMU noise, and hop distance from the GPS anchor interact with delay?
6. **RQ6 (closed loop, optional):** Do differences in estimation quality produce measurable differences in formation tracking?

## Simulation Design

### Simulator

The simulation is built on [`gym-pybullet-drones`](https://github.com/learnsyslab/gym-pybullet-drones) (`CtrlAviary`, `DroneModel.CF2X`), which supplies quadrotor dynamics and ground truth. The repository has no sensors, noise, estimators, or communication model. All of these are implemented in this project as separate layers, and the filters never see ground truth.

Implementation notes:

- **IMU synthesis (interval-consistent):** each IMU sample describes the interval $[t_{k-1}, t_k]$ and is built from consecutive ground-truth states,
  $\boldsymbol\omega_{m} = \operatorname{Log}(R_{k-1}^\top R_k)/\Delta t + \mathbf n_\omega$ and $\mathbf a_{m} = R_{k-1}^\top\bigl((\mathbf v_k-\mathbf v_{k-1})/\Delta t - \mathbf g\bigr) + \mathbf n_a$.
  With zero noise, the filter's discrete propagation ($\hat R\leftarrow\hat R\,\operatorname{Exp}(\boldsymbol\omega_m\Delta t)$, $\hat{\mathbf v}\leftarrow\hat{\mathbf v}+(\hat R\mathbf a_m+\mathbf g)\Delta t$, with $\hat R$ at the start of the interval) then reproduces the truth exactly. Verified: about $4\times10^{-6}$ m drift after 10 s, compared with 0.63 m for a naive end-of-interval implementation. The sample is generated after `env.step()` and propagates the filter from $t_{k-1}$ to $t_k$. The filter's process noise uses the continuous-time PSD (`IMU.noise_psd()`), discretized as $Q_d = G Q_c G^\top\Delta t$.
- **Rates:** `pyb_freq = 480`, `ctrl_freq = 240` (one IMU sample per environment step). The controller, GPS, relative sensing, and communication run at decimated rates.
- **Physics:** `Physics.DYN` (exact accelerations, so IMU synthesis can be checked) during development. `Physics.PYB` for reported results, and optionally `Physics.PYB_GND_DRAG_DW` to test robustness to unmodeled forces.
- **Conventions:** PyBullet quaternions are $(x,y,z,w)$. Convert once at the boundary.
- Filters start after takeoff to avoid ground-contact transients in the synthesized accelerometer.

### Formation scenario

Four quadrotors fly in a horizontal diamond formation while following a shared three-dimensional reference trajectory. The nominal formation offsets, expressed in the formation frame, are

$$
\begin{aligned}
\mathbf{r}_1 &= [d,\;0,\;0]^\top, \\
\mathbf{r}_2 &= [0,\;-d,\;0]^\top, \\
\mathbf{r}_3 &= [-d,\;0,\;0]^\top, \\
\mathbf{r}_4 &= [0,\;d,\;0]^\top.
\end{aligned}
$$

The desired position of drone $i$ is

$$
\mathbf{p}_i^d(t)
= \mathbf{p}_c^d(t) + R_z\bigl(\psi_c(t)\bigr)\mathbf{r}_i,
$$

where $\mathbf{p}_c^d(t)$ is the desired formation center, $\psi_c(t)$ is the reference formation yaw, and $d$ sets the formation spacing. The reference trajectory includes sustained horizontal acceleration, such as a circle or helix, because attitude (in particular yaw) is observable from position information only under non-zero horizontal specific force. A hover segment is included as a weak-observability case.

**Controls:** All tests use the same trajectory-tracking and inner-loop controllers (`DSLPIDControl`), reference trajectory, gains, and nominal communication topology. In Stages 1–3 the controller runs on ground truth, so that estimation errors do not feed back into the trajectory. The controller is not a research contribution.

## Navigation Model

### State on the Lie group

For drone $i$, the navigation state belongs to the extended special Euclidean group $SE_2(3)$:

$$
X_i =
\begin{bmatrix}
R_i & \mathbf{v}_i & \mathbf{p}_i \\
\mathbf{0}_{1\times 3} & 1 & 0 \\
\mathbf{0}_{1\times 3} & 0 & 1
\end{bmatrix}
\in SE_2(3).
$$

Here, $R_i\in SO(3)$ is the world-frame attitude, and $\mathbf{v}_i, \mathbf{p}_i\in\mathbb{R}^3$ are the world-frame velocity and position. The $5\times5$ matrix represents a nine-dimensional navigation state.

### Inertial dynamics and measurements

$$
\dot R_i = R_i[\boldsymbol{\omega}_i]_\times, \qquad
\dot{\mathbf{v}}_i = \mathbf{g} + R_i\mathbf{a}_i, \qquad
\dot{\mathbf{p}}_i = \mathbf{v}_i,
$$

where $\boldsymbol{\omega}_i$ is the body angular velocity and $\mathbf{a}_i$ is the body-frame specific force. The simulated zero-bias 6-axis IMU reports

$$
\boldsymbol{\omega}_{m,i} = \boldsymbol{\omega}_i + \mathbf{n}_{\omega,i}, \qquad
\mathbf{a}_{m,i} = \mathbf{a}_i + \mathbf{n}_{a,i},
$$

and the estimator propagates with the measured values. Gyroscope and accelerometer noise enter the process-noise covariance. Bias estimation is a possible extension; it breaks exact invariance. A magnetometer is deliberately left out of the baseline, because it would make yaw observable for every drone and remove the dependence on the anchor. It may be added as an ablation.

### Invariant estimation error

The DInEKF uses the **right-invariant** formulation (errors expressed in the shared world frame; corrections applied on the left, $\hat X^+ = \operatorname{Exp}(\delta)\hat X$):

$$
\eta_i = \hat X_i X_i^{-1}, \qquad
\xi_i = \bigl(\operatorname{Log}(\eta_i)\bigr)^\vee \in \mathbb{R}^9,
\qquad \xi = [\xi_R^\top,\ \xi_v^\top,\ \xi_p^\top]^\top .
$$

For the noise-free, bias-free group-affine inertial model, the error obeys the exact log-linear dynamics $\dot\xi_i = A\,\xi_i$, with the **constant** matrix

$$
A =
\begin{bmatrix}
0 & 0 & 0\\
[\mathbf g]_\times & 0 & 0\\
0 & I & 0
\end{bmatrix},
\qquad
\Phi(\Delta) = e^{A\Delta} =
\begin{bmatrix}
I & 0 & 0\\
\Delta[\mathbf g]_\times & I & 0\\
\tfrac{\Delta^2}{2}[\mathbf g]_\times & \Delta I & I
\end{bmatrix}.
$$

The closed form follows because $A^3 = 0$. $\Phi$ depends only on the elapsed time, not on the state estimate or the IMU inputs. This property underlies the delay compensation. The DEKF's transition matrix, by contrast, depends on $\hat R$ and $\mathbf a_m$. Process noise enters through the Adjoint ($\dot\xi = A\xi - \operatorname{Ad}_{\hat X}\mathbf w$), so $Q_d$ does depend on $\hat X$; only the mean error transport is estimate-free.

**Why right- rather than left-invariant.** (i) Without biases, $A$ is constant, so $\Phi(\tau)$ is closed-form. (ii) The relative measurement is a right-invariant observation (below). (iii) World-frame errors are shared by all drones, so CI between agents needs no frame conversion. The cost is that GPS becomes estimate-dependent (below). If IMU biases are added, the right-invariant $A$ becomes state-dependent and the left-invariant form (as used by D-GVIO) should be adopted instead.

### DEKF baseline

The baseline is a quaternion error-state (multiplicative) EKF with error $[\delta\boldsymbol\theta,\ \delta\mathbf v = \mathbf v - \hat{\mathbf v},\ \delta\mathbf p = \mathbf p - \hat{\mathbf p}]$. Both filters share one code base: the same sensor inputs, noise parameters, update scheduling, CI fusion, and delay handling. They differ **only** in the error definition and the corresponding Jacobians.

### Relative-position measurements

Drone $i$ measures neighbor $j$ as a **3-D vector** in its own body frame:

$$
\mathbf{z}_{ij}
= R_i^\top(\mathbf{p}_j-\mathbf{p}_i)
+ \mathbf{n}_{ij}.
$$

**Sensor model.** An abstract range-plus-bearing sensor (`RangeBearingSensor`): UWB-like range noise ($\sigma_r \approx 5$–$10$ cm) combined with camera-like bearing noise ($\sigma_\theta \approx 0.005$–$0.02$ rad per perpendicular axis). The resulting noise is anisotropic,

$$
\Sigma_{ij} = \sigma_r^2\,\mathbf u\mathbf u^\top + (r\,\sigma_\theta)^2\,(I-\mathbf u\mathbf u^\top),
\qquad \mathbf u = \mathbf z_{ij}/\|\mathbf z_{ij}\|,
$$

evaluated at the predicted vector $\hat{\mathbf z}_{ij}$ (verified against 200,000 samples). A vector is used rather than scalar range because it carries bearing information, keeps relative position and follower attitude observable (two non-collinear neighbours constrain all three rotational DOF, so **no magnetometer is needed**), and preserves the invariant structure. UWB range plus a magnetometer would **not** give a vector: a bearing sensor is required. Range-only sensing is an optional ablation.

**Invariant structure.** With $\mathbf b_j = [\mathbf p_j^\top, 0, 1]^\top$, $X_i^{-1}\mathbf b_j = [\,\mathbf z_{ij}^\top, 0, 1]^\top$, a right-invariant observation. To first order (signs to be verified numerically),

$$
\mathbf z \approx H_i\,\xi_i + H_j\,\xi_j + \hat R_i\mathbf n,
\qquad
H_i = \begin{bmatrix}-[\hat{\mathbf p}_j]_\times & 0 & I\end{bmatrix},\quad H_j = -H_i .
$$

The innovation depends on the **difference** of the two drones' world-frame errors. $H_i$ depends on the neighbour estimate $\hat{\mathbf p}_j$ but **not** on the observer's own attitude $\hat R_i$ or position $\hat{\mathbf p}_i$. The DEKF's Jacobian ($[\hat R_i^\top(\hat{\mathbf p}_j-\hat{\mathbf p}_i)]_\times$, $\mp\hat R_i^\top$) depends on $\hat R_i$, $\hat{\mathbf p}_i$, and $\hat{\mathbf p}_j$, so an attitude error distorts the DEKF update but not the DInEKF update. The filter uses the rotated noise $\hat R_i\Sigma_{ij}\hat R_i^\top$.

**Neighbour uncertainty and correlation.** Because $\mathbf p_j$ is known only through $(\hat X_j, P_j)$, the update is not purely invariant. The neighbour is not treated as a perfect landmark. A CI-style update inflates both priors with unknown cross-correlation:

$$
S = H_i\frac{P_i}{\omega}H_i^\top + H_j\frac{P_j}{1-\omega}H_j^\top + \hat R_i\Sigma_{ij}\hat R_i^\top,
\qquad K = \frac{P_i}{\omega}H_i^\top S^{-1},
$$

with $\omega$ chosen to minimize $\operatorname{tr}(P_i^+)$, and only drone $i$'s state is updated.

**Timing.** Relative measurements are **taken locally and without delay**. Only the neighbour's *estimate* $(\hat X_j, P_j)$ needed to use $\mathbf z_{ij}$ arrives over the delayed channel. This mismatch is what the delay strategies S1–S4 address. Measured pairs are restricted to communication edges (`CYCLE_PAIRS`), because a measurement of $j$ is unusable unless drone $i$ also receives $j$'s estimate.

### GPS (anchor drone only)

Drone 1 (the anchor) receives

$$
\mathbf{z}^{\mathrm{GPS}}_{1,k}
= \mathbf{p}_1(t_k) + \mathbf{n}^{\mathrm{GPS}}_{1,k},
$$

which fixes the global gauge (absolute position and yaw) for the swarm. GPS noise is scaled to the Crazyflie workspace, $\sigma \approx 5$–$20$ cm, comparable to motion capture or a UWB anchor. GPS has a **fixed** latency $\tau_{\mathrm{GPS}}$, handled identically in both filters by buffer-and-replay. GPS delay is not a swept variable and is not claimed as a contribution: single-agent delayed-GNSS fusion on Lie groups is covered by Khosravian et al. (2016) and Delama et al. (2026).

**GPS in the right-invariant filter.** GPS is a *left*-invariant observation ($Y = X\mathbf b$), so its Jacobian is estimate-dependent, $H_{\mathrm{GPS}} \approx [\,[\hat{\mathbf p}]_\times,\ 0,\ -I\,]$. It depends on $\hat{\mathbf p}$ but **not** on $\hat R$, so robustness to attitude error is preserved. The world origin is placed at the anchor's start position to keep $\|\hat{\mathbf p}\|$, and hence the coupling, small. In the DEKF the same measurement is linear ($H = [0,0,I]$), so this choice does **not** favour the DInEKF. If GPS fixes fall inside a delay window, S4 transport is slightly approximate for the anchor; the S4–S3 comparison measures this.

**Magnetometer (ablation only).** $\mathbf y = R^\top\mathbf m$ is a right-invariant observation with a constant Jacobian. It is excluded from the baseline because it would give every drone absolute yaw and reduce the swarm's dependence on the anchor, and because it is unreliable indoors and near motors.

## Distributed Communication

### Graph

The baseline neighbor graph is the diamond's four-edge cycle:

$$
\mathcal{E}=\{(1,2),(2,3),(3,4),(4,1)\}.
$$

Drone 3 is two hops from the GPS anchor. Drones 2 and 4 are one hop away.

### Messages

At rate $f_c$, each drone broadcasts to its neighbors

$$
m_j(t_s) = \bigl(j,\ t_s,\ \hat X_j(t_s),\ P_j(t_s)\bigr),
$$

which is about 60 floats (roughly 240 bytes).

### Channel model

A message sent at $t_s$ is delivered at $t_s + \tau$, or dropped with probability $p_{\mathrm{drop}}$. The delay $\tau$ is either fixed or drawn as $\tau \sim \tau_0 + \mathcal U[0, \tau_j]$, so that out-of-order arrival is possible. The channel is implemented as a priority queue keyed on delivery time. All clocks are assumed synchronized.

### Fusion

Both filters use the same procedure. Each drone performs a relative-measurement update that includes the neighbor's covariance, followed by **covariance intersection** for consistency under unknown correlations,

$$
P^{-1} = \omega P_a^{-1} + (1-\omega) P_b^{-1},
$$

with $\omega$ chosen online to minimize $\operatorname{tr}(P)$. For the DInEKF, fusion is carried out in the Lie algebra about a common linearization point, with covariances transported by the adjoint. Naive fusion, which ignores correlations, is included as an ablation to show overconfidence.

## Delay Compensation

When drone $i$ receives $m_j(t_s)$ at time $t = t_s + \tau$, its relative measurement $\mathbf z_{ij}(t_s)$ and the neighbor estimate refer to $t_s$, but its own filter is at $t$. Every drone keeps a ring buffer of its own $(\hat X_i, P_i, \text{IMU}, \mathbf z_{ij}, \text{updates})$ covering the maximum expected delay.

| Strategy | Procedure | Expected behavior |
| --- | --- | --- |
| **S1 Ignore** | Fuse $m_j(t_s)$ with the current state and the current $\mathbf z_{ij}(t)$ as if $\tau = 0$ | Biased; degrades with $\tau$ (lower bound) |
| **S2 Discard** | Drop messages with $\tau > \tau_{\max}$; otherwise S1 | Loses information |
| **S3 Buffer-and-replay** | Roll back to $t_s$, fuse with the stored $\mathbf z_{ij}(t_s)$, then re-propagate the stored IMU data and re-apply later updates up to $t$ | Accuracy reference; cost grows with $\tau \times$ IMU rate |
| **S4 Invariant transport** (D-GVIO's re-propagation, Eq. 9, in closed form) | Compute the correction at $t_s$ from the stored state, then transport it to $t$ in closed form (below), with no replay | Aims to match S3 for the DInEKF at near-S1 cost |

**S4 for the DInEKF.** Let the CI and relative-measurement update at the stored time $t_s$ produce the right-invariant correction $\delta \in \mathbb R^9$, so that $\hat X_i^+(t_s) = \exp(\delta^\wedge)\hat X_i(t_s)$, with posterior covariance $P_i^+(t_s)$. Two estimates propagated with the same IMU inputs differ by an error that evolves log-linearly, so the corrected current estimate is

$$
\hat X_i^+(t) = \exp\!\bigl((\Phi(\tau)\,\delta)^\wedge\bigr)\,\hat X_i(t),
\qquad
P_i^+(t) = P_i(t) - \Phi(\tau)\bigl(P_i(t_s) - P_i^+(t_s)\bigr)\Phi(\tau)^\top .
$$

This is a Larsen/Alexander-type delayed update and is **not a new mechanism**: D-GVIO (Eq. 9) transports the error-state correction and covariance with the product of stored transition matrices. The only difference here is that in our bias-free right-invariant formulation that product collapses to the closed-form $\Phi(\tau)$. **Note on biases:** D-GVIO shows that once IMU biases are added, the *right*-invariant transition matrix becomes state-dependent while the *left*-invariant one depends only on the IMU data. If the bias extension is pursued, switch to the left-invariant formulation to keep S4 valid. For a linear system it is exact when no other update occurs in $(t_s, t]$. **Working hypothesis:** in the invariant setting the state transport is exact for the deterministic error dynamics, whereas the DEKF version is only approximate, because its $\Phi$ depends on the estimate and must be evaluated about a stale linearization point. When other updates occur inside the window, such as GPS or other neighbors, the exponentials do not commute and S4 becomes approximate. Its error relative to S3 is measured directly. *(The derivation must be completed and checked numerically against S3 before any exactness claim is made.)*

**S4 for the DEKF.** The same procedure, using the DEKF's estimate-dependent transition matrix evaluated along the stored trajectory.

## Experimental Investigation

Both filters run on matched ground-truth trajectories and matched noise and communication realizations (shared random seeds), with 20–50 Monte Carlo trials per configuration. One variable changes at a time.

### Stage 1 — Baseline validation (ideal communication, $\tau = 0$)

| Experiment | Independent variable | Primary evaluation |
| --- | --- | --- |
| E1 Single-agent check | — (anchor drone alone, with GPS) | Both filters track truth; NEES within bounds |
| E2 Initialization | Initial attitude error, 0–180° on followers | Convergence time, divergence rate (RQ1) |
| E3 Fusion | CI vs naive fusion | NEES, overconfidence |

### Stage 2 — Communication delay (primary contribution)

| Experiment | Independent variable | Primary evaluation |
| --- | --- | --- |
| E4 Delay sweep | $\tau \in \{0, 50, 100, 200, 500\}$ ms × {S1, S2, S3, S4} × {DEKF, DInEKF} | RMSE, NEES, CPU time per message (RQ2–RQ4) |
| E5 Delay jitter | Random $\tau$ with out-of-order arrival | Same as E4 |

The headline result is the S4–S3 gap for each filter as a function of $\tau$.

### Stage 3 — Robustness (secondary)

| Experiment | Independent variable | Primary evaluation |
| --- | --- | --- |
| E6 Packet loss | $p_{\mathrm{drop}} \in [0, 0.5]$ at a fixed delay | Robustness, divergence |
| E7 Hop distance | Error of drone 3 (two hops) vs drones 2 and 4 (one hop) | Information degradation with graph distance |
| E8 IMU noise | Gyro and accelerometer noise level | Accuracy, consistency |

### Stage 4 — Closed loop

| Experiment | Independent variable | Primary evaluation |
| --- | --- | --- |
| E9 Estimate-in-the-loop control | Controller fed DEKF vs DInEKF estimates, with and without delay | Formation shape and tracking error |

### Priority

1. Synthetic IMU plus single-agent InEKF and EKF for the anchor drone, with the controller on truth (E1).
2. Four drones with relative measurements and CI, under ideal communication (E2, E3).
3. Delayed channel with S1–S3, for both filters (E4).
4. S4 invariant transport: derive, implement, validate against S3 (E4, E5).
5. Packet loss and hop distance (E6, E7).
6. IMU noise sweep and closed-loop control, only if time allows (E8, E9).

If time runs short, cut in this order: delay jitter (E5), S4 for the DEKF, the number of delay levels and Monte Carlo seeds. The DInEKF with S1–S4 and at least one DEKF comparison row must remain.

## Evaluation Metrics

### Position root-mean-square error

With $N$ drones and $K$ sampled times,

$$
\mathrm{RMSE}_p
= \sqrt{
\frac{1}{NK}
\sum_{i=1}^{N}\sum_{k=1}^{K}
\left\|\hat{\mathbf{p}}_{i,k}-\mathbf{p}_{i,k}\right\|^2
}.
$$

Velocity RMSE is defined analogously. Per-drone RMSE is also reported to show hop-distance effects.

### Orientation error

$$
e_{R,i,k}
= \left\|
\bigl(\operatorname{Log}(R_{i,k}^\top\hat R_{i,k})\bigr)^\vee
\right\|,
$$

reported in degrees. Euler-angle differences are not used.

### Normalized estimation error squared (NEES)

$$
\epsilon_{i,k}
= \mathbf{e}_{i,k}^\top P_{i,k}^{-1}\mathbf{e}_{i,k},
$$

with $\mathbf e$ expressed in the same coordinates as $P$: the invariant tangent coordinates for the DInEKF, and error-state coordinates for the DEKF. Average NEES over Monte Carlo trials is compared with $\chi^2$ confidence bounds. Values above the upper bound indicate overconfidence; values below the lower bound indicate conservatism, which is expected with CI.

### Delay-compensation cost

Wall-clock time and floating-point operations per delayed message, and buffer memory, for S1–S4.

### Formation metrics (Stage 4 only, computed from ground truth)

**Shape error.** With $\mathcal E_f$ the set of all six unordered pairs and $d^*_{ij}$ their prescribed distances,

$$
E_{\mathrm{shape}}(k)
= \sqrt{
\frac{1}{|\mathcal{E}_f|}
\sum_{(i,j)\in\mathcal{E}_f}
\left(
\|\mathbf{p}_{i,k}-\mathbf{p}_{j,k}\|-d_{ij}^*
\right)^2
}.
$$

**Tracking error.**

$$
E_{\mathrm{track}}(k)
= \sqrt{
\frac{1}{N}
\sum_{i=1}^{N}
\left\|\mathbf{p}_{i,k}-\mathbf{p}_{i,k}^d\right\|^2
}.
$$

**Centroid error (optional).** $E_{\mathrm{centroid}}(k) = \bigl\|\tfrac1N\sum_i \mathbf p_{i,k} - \mathbf p_c^d(t_k)\bigr\|$.

Additional measures: convergence time, divergence frequency, and communication overhead (bytes/s per drone).

## Repository Layout

The project lives **outside** the simulator package. `gym-pybullet-drones` is installed with `pip install -e`, and `CtrlAviary` is subclassed where hooks are needed.

```
MAE6870_project/
├── gym-pybullet-drones/        # simulator (unmodified; git submodule)
└── dinekf/
    ├── lie.py                  # SO(3), SE_2(3): exp, log, hat, vee, Adjoint, Jacobians
    ├── sensors.py              # IMU (interval-consistent), GPS (anchor), RangeBearingSensor
    ├── comms.py                # delayed/lossy channel (priority queue)
    ├── buffer.py               # state/IMU/measurement ring buffer
    ├── estimators/
    │   ├── base.py             # shared propagate / update / fuse / delay handling
    │   ├── inekf.py            # right-invariant EKF on SE_2(3)
    │   └── ekf.py              # multiplicative error-state EKF baseline
    ├── delay.py                # S1–S4 strategies
    ├── run_experiment.py       # config → simulation → results/*.npz
    └── analysis.py             # RMSE, NEES, cost, plots
```

## Scope and Non-goals

**Main focus:** distributed cooperative **localization under communication delay**, not designing a new quadrotor or formation controller. The diamond formation provides a repeatable motion and sensing scenario.

**Initial scope:** four drones; a fixed four-edge communication graph; simulated noisy zero-bias 6-axis IMUs; body-frame relative-position measurements; GPS on one anchor drone with fixed latency; a delayed and lossy communication channel; reproducible seeded trials.

**Optional extensions:** IMU bias estimation, magnetometer ablation, alternative topologies (e.g. a line graph for longer hop distances), range-only relative sensing, and geometric control.

## Limitations and Future Work

**Hover is out of scope for the distributed filter.** In hover, the swarm's common yaw is unobservable. It is held only by the correlations between the drones' estimates, which the distributed filter does not track. With synthetic truth (50 seeds, 120 s), the distributed filter loses 60–90° of follower yaw and 0.8–1.1 m of follower position, with both CI and split CI. The centralized filter loses only about 4° and 0.09 m. CI stays conservative there. Split CI becomes overconfident, because on the cycle graph a drone's "independent" errors return to it through its neighbours, and 4 of 50 DInEKF runs diverge. The delay study therefore uses moving trajectories, where yaw is observable.

Hover remains the right test of the consistency hypothesis (RQ1), and the centralized filter shows the expected behaviour. The DEKF's yaw σ collapses to 0.7° against a 4.6° error (yaw NEES 40). The DInEKF holds its σ at the common-yaw floor of about 2.5° (yaw NEES 2.9, or 1.4 when the GPS Jacobian is evaluated at a fixed point). Its residual inconsistency comes from the GPS observation. GPS is left-invariant, so its right-invariant Jacobian $[-[\hat{\mathbf p}]_\times,\ 0,\ I]$ depends on the estimate. In the anchor-only case, the yaw NEES is 6.0 with the current Jacobian and 1.1 with a fixed linearization point.

**Future work:**

- Decentralized fusion that tracks the correlations between drones (pairwise cross-covariance factors), extended to S3 replay and S4 transport, so that the distributed filter approaches centralized performance in hover.
- A conservative split CI that reclassifies a drone's independent covariance as dependent when it is broadcast.
- A consistent treatment of GPS on the anchor: first-estimates linearization, or a left-invariant anchor filter whose covariance is converted at the communication step.

## References

1. J. Xu, P. Zhu, Y. Zhou, W. Ren, "Distributed Invariant Extended Kalman Filter Using Lie Groups: Algorithm and Experiments," *IEEE TCST*, 31(6):2777–2789, 2023.
2. Y. Zhou, Y. Liu, P. Zhu, X. Wang, "Distributed Invariant Kalman Filter for Cooperative Localization using Matrix Lie Groups," arXiv:2405.04000, 2024.
3. H. Li, Q. Zeng, H. Li, Y. Zhang, J. Wu, "Distributed Invariant Kalman Filter for Object-Level Multi-Robot Pose SLAM," *ICRA*, 2025.
4. H. Li et al., "Covariance Intersection-based Invariant Kalman Filtering for Distributed Pose Estimation," arXiv:2409.07933, 2024.
5. Y. Zhou, Y. Liu, X. Wang, "Distributed 3-D Multi-Robot Cooperative Localization: An Efficient and Consistent Approach," *IEEE RA-L*, 11(2):2306, 2026.
6. Z. Ruan, Y. Zhou, "Distributed Invariant Unscented Kalman Filter based on Inverse Covariance Intersection with Intermittent Measurements," arXiv:2409.17997, 2024.
7. A. Barrau, S. Bonnabel, "The Invariant Extended Kalman Filter as a Stable Observer," *IEEE TAC*, 62(4), 2017.
8. T. D. Larsen, N. A. Andersen, O. Ravn, N. K. Poulsen, "Incorporation of Time Delayed Measurements in a Discrete-Time Kalman Filter," *IEEE CDC*, 1998.
9. Y. Bar-Shalom, "Update with Out-of-Sequence Measurements in Tracking: Exact Solution," *IEEE TAES*, 38(3), 2002.
10. A. Khosravian, J. Trumpf, R. Mahony, T. Hamel, "State Estimation for Invariant Systems on Lie Groups with Delayed Output Measurements," *Automatica*, 68:254–265, 2016.
11. J. Panerati et al., "Learning to Fly — a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-agent Quadcopter Control," *IROS*, 2021.
12. G. Delama, T. Hamel, M. Scheiber, S. Weiss, Y. Ge, R. Mahony, "Galilean State Estimation for Inertial Navigation Systems with Unknown Time Delay," *RSS*, 2026 (arXiv:2605.13266).
13. Y. Luo, W. Lu, C. Guo, M. Li, "D-GVIO: A Buffer-Driven and Efficient Decentralized GNSS-Visual-Inertial State Estimator for Multi-Agent Systems," arXiv:2603.01404, 2026.
14. H. L. Alexander, "State Estimation for Distributed Systems with Sensing Delay," *Proc. SPIE* 1470, 1991.
15. T. K. Tasooji, H. J. Marquez, "Decentralized Event-Triggered Cooperative Localization in Multirobot Systems Under Random Delays: With/Without Timestamps Mechanism," *IEEE/ASME Trans. Mechatronics*, 28(1):555–567, 2023.