# GPU-Accelerated Monte Carlo Localization for a LiDAR-Equipped Mobile Robot

**Final Year Project Report (draft)**

Nicole Gesare Onyiego
BSc Mechatronic Engineering, Dedan Kimathi University of Technology
Supervisor: _(name)_

> Status of this draft: Chapters 1 to 5 are complete. Chapter 6 holds all results measured so far on a CPU. Sections marked **[GPU]** are filled in by running `notebooks/nuruloc_colab.ipynb` on a GPU. Sections marked **[HW]** belong to the hardware phase.

---

## Abstract

Indoor mobile robots commonly estimate their pose with Monte Carlo Localization (MCL), a particle filter that compares each LiDAR scan with scans simulated from thousands of pose hypotheses. Its robustness grows with the number of particles, but on a CPU the cost of simulating one laser ray per beam per particle limits the filter to a few thousand particles at real-time rates. This project designs and implements **NuruLoc**, an open-source MCL system whose entire update (motion sampling, ray casting, sensor likelihood, normalisation, resampling and pose estimation) runs as CUDA kernels on an NVIDIA GPU, with CPU backends that share the same numerical core. Ray casting uses sphere tracing on a Euclidean distance field, fused with the beam sensor model in one kernel. In simulation on a 24 m x 16 m map with RPLIDAR-A1-like noise, the filter localizes a robot from an unknown start, tracks it with a mean position error of 1.2 cm, and recovers from a kidnapping in 2.3 s of robot time. On a 4-thread CPU the multi-core backend processes about 13 million rays per second, enough for about 16,000 particles at 10 Hz. Correctness of all GPU kernels was verified against the CPU implementation using Numba's CUDA simulator; GPU speed is measured with the provided notebook **[GPU]**. A ROS 2 node is provided for deployment on a physical robot **[HW]**.

**Keywords:** mobile robot localization, particle filter, Monte Carlo Localization, GPU, CUDA, LiDAR, ROS 2.

---

## Chapter 1: Introduction

### 1.1 Background

A mobile robot that moves through a building must answer three questions: where am I, where am I going, and how do I get there. The first, localization, comes first because path planning and control both depend on it. Wheel odometry alone drifts without bound, so robots correct it by matching an exteroceptive sensor, usually a 2-D laser scanner (LiDAR), against a map.

Monte Carlo Localization (Fox et al., 1999) represents the belief about the robot's pose as a set of weighted samples ("particles"). It handles the non-Gaussian, multi-modal beliefs that arise when a robot does not know where it started, or when similar-looking corridors make several poses plausible. It is the default localizer in ROS 2 Navigation (`nav2_amcl`) and is used on commercial warehouse, hospital and service robots.

### 1.2 Problem statement

The cost of MCL is dominated by the sensor update: for each particle, the expected range of every laser beam is computed by casting a ray through the map. With N particles and B beams, that is N x B ray casts per scan. Typical CPU deployments therefore use 500 to 5,000 particles and subsample beams. Too few particles cause two failures:

1. **Global localization fails**: when the robot starts with no prior, the particles are too sparse for any of them to land near the true pose, and the filter locks onto a wrong but similar-looking place.
2. **Kidnapped robot recovery fails**: when the robot is moved, slips, or is picked up, a sparse filter cannot re-discover the true pose.

Each ray cast is independent, which matches the parallel architecture of GPUs, now available on robots through boards such as the NVIDIA Jetson. A localizer that runs the whole filter on the GPU can raise the particle count by one to two orders of magnitude at the same scan rate.

### 1.3 Objectives

**Main objective:** to design, implement and evaluate a GPU-accelerated Monte Carlo Localization system for a mobile robot with a 2-D LiDAR.

**Specific objectives:**

1. To implement the MCL pipeline (motion model, beam sensor model, resampling, kidnapped-robot recovery) with interchangeable CPU and GPU backends sharing one verified numerical core.
2. To design CUDA kernels for ray casting and particle weighting that run at 10 Hz or faster with at least 100,000 particles on a commodity GPU.
3. To evaluate accuracy, robustness and speed against CPU baselines in simulation.
4. To integrate the localizer with ROS 2 and validate it on a physical robot fitted with an RPLIDAR A1.

### 1.4 Justification

The project combines the core areas of mechatronic engineering: sensing (LiDAR, encoders), probabilistic estimation, embedded computing and software. Reliable, low-cost localization makes autonomous robots more practical in Kenyan logistics, agriculture and healthcare settings, where robots must run on modest hardware. The code is open source, so other students can build on it.

### 1.5 Scope and limitations

In scope: 2-D localization on a known occupancy-grid map; planar LiDAR; differential-drive (unicycle) odometry; NVIDIA GPUs; ROS 2 integration.

Out of scope: building the map (SLAM; `slam_toolbox` is used), 3-D LiDAR, path planning and control.

Limitations of the current results: all accuracy results are in simulation with a perfect map, and GPU speed has not yet been measured on hardware (Section 6.3).

### 1.6 Report organisation

Chapter 2 reviews the literature. Chapter 3 describes the methodology and the mathematical models. Chapter 4 describes the system design and implementation. Chapter 5 describes how the system was tested. Chapter 6 presents and discusses the results. Chapter 7 describes the hardware phase. Chapter 8 concludes.

---

## Chapter 2: Literature Review

### 2.1 Probabilistic localization

Localization is a state estimation problem: estimate the pose x_t = (x, y, theta) given controls u_1:t (odometry) and measurements z_1:t (scans). The Bayes filter recursively computes the belief bel(x_t) in two steps: prediction with the motion model p(x_t | x_t-1, u_t) and correction with the measurement model p(z_t | x_t, m) (Thrun, Burgard and Fox, 2005).

The Kalman filter family (EKF, UKF) represents the belief as a single Gaussian. It is efficient and accurate for tracking, but cannot represent several hypotheses, so it cannot solve global localization. Grid-based Markov localization (Burgard et al., 1996) represents any belief but costs memory and computation proportional to the map size times the angular resolution.

### 2.2 Monte Carlo Localization

MCL (Dellaert et al., 1999; Fox et al., 1999) represents the belief by particles drawn from it. Each step samples the motion model for every particle, weights each particle by the measurement likelihood, and resamples in proportion to the weights. MCL concentrates computation where the probability is high, handles multi-modal beliefs, and is simple to implement.

Two improvements matter for this project:

- **KLD-sampling** (Fox, 2003) adapts the number of particles to the spread of the belief, using many while lost and few while tracking. `nav2_amcl` uses it.
- **Augmented MCL** (Thrun et al., 2005, Table 8.3) keeps short-term and long-term averages of the measurement likelihood (w_fast, w_slow). When the short-term average drops below the long-term average, the robot is probably lost, and random particles are injected in proportion to 1 - w_fast / w_slow. This provides kidnapped-robot recovery.

### 2.3 Measurement models for range finders

The **beam model** (Thrun et al., 2005, Section 6.3) computes the expected range z* of each beam by ray casting, then mixes four densities: a Gaussian around z* (correct measurement), an exponential for unexpected short readings (people, clutter), a point mass at maximum range (no return), and a uniform for random noise. It is physically grounded but requires a ray cast per beam per particle.

The **likelihood field model** (Thrun et al., 2005, Section 6.4) avoids ray casting by projecting each beam endpoint into a precomputed distance field and scoring the distance to the nearest obstacle. It is cheap and smooth, but ignores occlusion: it does not penalise a beam that passes through a wall. `nav2_amcl` offers both, with the likelihood field as default because the beam model is too slow on a CPU. Moving the beam model to the GPU removes that trade-off, which is one motivation for this project.

### 2.4 Accelerating ray casting

Bresenham-style grid traversal (Amanatides and Woo, 1987) visits every cell along the ray, so the cost grows with range. Several accelerations exist:

- **Ray marching / sphere tracing** (Hart, 1996): with a distance field, the ray can safely advance by the distance to the nearest obstacle, so long rays in open space take few steps.
- **Lookup tables** precompute ranges for every discretised pose; they are fast but need gigabytes for large maps.
- **CDDT** (Walsh and Karaman, 2018) compresses directional distance transforms. Their library `range_libc`, developed for the MIT RACECAR, compared Bresenham, ray marching, CDDT and lookup tables on CPU and GPU, and showed that GPU ray marching allows particle filters with tens of thousands of particles at 40 Hz on a Jetson TX2.

The exact Euclidean distance transform of a grid can be computed in linear time with the lower-envelope-of-parabolas algorithm of Felzenszwalb and Huttenlocher (2012).

### 2.5 Particle filters on GPUs

The weighting step is embarrassingly parallel, but resampling is not: systematic and multinomial resampling need a prefix sum (cumulative sum) of the weights, a collective operation. Murray, Lee and Jacob (2016) proposed **Metropolis** and **rejection** resampling, which need no collective operations and suit GPUs, at the cost of a small, controllable bias. Previous GPU localization work includes GPU-accelerated AMCL variants and the RACECAR particle filter, which keeps resampling on the CPU.

### 2.6 Gap addressed

Existing open-source localizers either run on the CPU (`nav2_amcl`) or accelerate only the ray casting (`range_libc`) while keeping the rest of the filter on the CPU. NuruLoc runs the full filter, including resampling and kidnapped-robot recovery, on the GPU, compares two GPU resampling strategies, keeps one numerical core shared by CPU and GPU, and verifies the GPU kernels automatically even on machines without a GPU.

---

## Chapter 3: Methodology

### 3.1 Approach

Development followed a simulation-first approach:

1. Build a robot simulator with exact ground truth.
2. Implement and verify a CPU reference filter.
3. Port each step to the GPU and check it against the reference with automated tests.
4. Measure accuracy, robustness and speed.
5. Deploy on hardware with ROS 2 **[HW]**.

Simulation makes the true pose known exactly, so errors can be measured, and makes experiments repeatable with fixed random seeds.

### 3.2 Map and distance field

The map is an occupancy grid (free, occupied, unknown) at 5 cm resolution, in the ROS `map_server` format (PGM image + YAML metadata). An exact Euclidean distance transform gives, for every cell, the distance in metres to the nearest occupied cell. Unknown cells are treated as free for ray casting but are excluded when sampling random particles.

### 3.3 Motion model

The odometry motion model (Thrun et al., 2005, Table 5.6) decomposes the odometry change between two scans into rotation delta_rot1, translation delta_trans and rotation delta_rot2, adds zero-mean Gaussian noise with standard deviations

- sigma_rot1 = alpha1 |delta_rot1| + alpha2 delta_trans
- sigma_trans = alpha3 delta_trans + alpha4 (|delta_rot1| + |delta_rot2|)
- sigma_rot2 = alpha1 |delta_rot2| + alpha2 delta_trans

and applies the noisy motion to each particle. Default alphas are (0.05, 0.02, 0.05, 0.02).

### 3.4 Ray casting by sphere tracing

For a particle at (x, y, theta) and beam angle phi, the ray starts at the particle and advances along direction theta + phi. At each step the distance field d at the current point is read; the ray advances by max(d - r, 0.5 r), where r is the grid resolution, and stops when d = 0 (hit), when it leaves the map, or at the sensor's maximum range. The step bound guarantees the ray never skips over an obstacle, and the minimum step guarantees termination.

### 3.5 Beam sensor model

For measured range z and expected range z*, the likelihood is

p(z | z*) = z_hit N(z; z*, sigma_hit^2) + z_short lambda e^(-lambda z) [z < z*] + z_max [z = z_max] + z_rand / z_max

with weights (0.80, 0.05, 0.05, 0.10), sigma_hit = 0.10 m and lambda = 0.10, following the `nav2_amcl` parameter names. Beams are subsampled (every 4th of 360, giving 90 beams). Because beams are not truly independent, the summed log-likelihood is divided by a temperature (6) before exponentiation; without this "tempering" the weights collapse onto a single particle and the filter becomes overconfident.

### 3.6 Weights, resampling and recovery

Log-weights are normalised by subtracting the maximum before exponentiation (log-sum-exp) to avoid underflow. The effective sample size ESS = 1 / sum(w_i^2) decides when to resample: only when ESS falls below half the particle count, which reduces loss of diversity. Two resamplers are implemented:

- **Systematic resampling**: one random offset, evenly spaced pointers over the cumulative weights. Exact and low-variance; needs a prefix sum.
- **Metropolis resampling** (Murray et al., 2016): each output slot runs a short Markov chain that proposes random particles and accepts with probability w_proposal / w_current. No collective operations. The number of iterations is chosen from the weight ratio to keep the bias small.

For recovery, w_slow and w_fast are updated in the log domain (log-add-exp) with alpha_slow = 0.001 and alpha_fast = 0.1. During resampling, each new particle is replaced by a uniformly random free-space pose with probability min(max(0, 1 - w_fast / w_slow), 0.05).

### 3.7 Pose estimate

The estimate is the weighted mean of x and y, and the circular mean of theta (from weighted sums of sin and cos), computed before resampling. The weighted standard deviations of x and y report the filter's confidence.

### 3.8 Evaluation methodology

| Experiment | Measure | Tool |
|---|---|---|
| Ray casting accuracy | difference vs exact grid traversal | `tests/test_raycast.py` |
| Tracking accuracy | position and heading error vs ground truth | `demo.py`, tests |
| Global localization | steps to converge; success rate vs particle count | `benchmarks/convergence.py` |
| Kidnapped robot | steps to recover after teleport | `demo.py` |
| Speed | update time, rays per second, achievable rate (Hz) per backend and particle count | `benchmarks/bench.py`, `cpp/nuruloc_bench` |
| GPU correctness | GPU output vs CPU reference | `tests/test_cuda_kernels.py` |

In the demo, a run is called converged when the position error stays below 0.5 m and the heading error below 0.3 rad. In the success-rate experiment, a trial succeeds when the position error stays below 0.3 m for the last 30 of 200 steps.

---

## Chapter 4: System Design and Implementation

### 4.1 Requirements

| ID | Requirement |
|---|---|
| F1 | Estimate the 2-D pose from LiDAR scans, odometry and a known map. |
| F2 | Localize from an unknown start (global localization). |
| F3 | Recover from kidnapping without restarting. |
| F4 | Read maps produced by standard ROS tools. |
| F5 | Publish pose and particle cloud in ROS 2. |
| N1 | Update at 10 Hz or faster with at least 100,000 particles on a commodity GPU. |
| N2 | Run (more slowly) on machines without a GPU. |
| N3 | Produce identical results on CPU and GPU for the same inputs (up to floating-point rounding). |
| N4 | Be testable automatically, including the GPU code, on machines without a GPU. |

### 4.2 Architecture

The system has five layers:

1. **Core numerics** (`nuruloc/core.py`): ray marching, beam likelihood and angle wrapping, written once as scalar functions.
2. **Backends** (`nuruloc/backends.py`): NumPy reference, multi-core Numba CPU, and CUDA. Each exposes the same operations: set particles, motion update, log-likelihood, normalise, resample, estimate.
3. **Filter** (`nuruloc/filter.py`): the MCL algorithm, independent of the backend.
4. **Support** (`maps.py`, `sensor.py`, `sim.py`): maps, sensor description, simulator.
5. **Interfaces**: `demo.py`, benchmarks, ROS 2 node, Colab notebook, standalone CUDA C++ benchmark.

Because the core functions are plain scalar Python with type-stable float32 arithmetic, the same source is compiled by `numba.njit` for the CPU and `numba.cuda.jit(device=True)` for the GPU. This satisfies N3 by construction.

### 4.3 GPU design

The particle state (x, y, theta), weights and random-number generator states stay on the GPU for the whole run; only the 6-number pose estimate returns to the host each scan. The kernels are:

| Kernel | Parallel over | Purpose |
|---|---|---|
| `k_motion` | particles | sample the odometry motion model (xoroshiro128+ RNG per thread) |
| `k_loglik` | one block per particle, threads over beams | ray march each beam, beam likelihood, shared-memory tree reduction to one log-weight |
| `k_max` | particles | maximum log-weight (atomic max) |
| `k_exp_sum` | particles | exponentiate shifted log-weights, accumulate sums for normalisation and ESS (atomic add) |
| `k_scale` | particles | normalise weights |
| `k_metropolis` | particles | Metropolis resampling indices |
| `k_gather` | particles | copy resampled particles, inject random particles for recovery |
| `k_estimate` | particles | weighted sums for mean pose and spread |

Design choices:

- **Fusion**: ray casting and likelihood run in the same kernel, so the N x B matrix of expected ranges is never written to memory.
- **Block per particle**: threads in a block share one particle's pose, read it once, and reduce in fast shared memory; this avoids atomic operations in the hot loop.
- **float32 throughout**: consumer GPUs run float64 at 1/32 to 1/64 of float32 speed. A test inspects the compiled LLVM IR to ensure no float64 operations appear.
- **Systematic resampling** uses a host-side cumulative sum over N floats (small compared with N x B ray casts); **Metropolis resampling** keeps everything on the GPU. Both are selectable.

### 4.4 CUDA C++ implementation

`cpp/nuruloc_bench.cu` re-implements the core (EDT, ray marching, beam model) and the fused likelihood kernel in CUDA C++, with a `__host__ __device__` core shared by an OpenMP CPU reference and the GPU kernel, templated block size, and timing with CUDA events. It builds with `nvcc` (GPU) or `g++ -x c++` (CPU only), through either a Makefile or CMake, and checks that the particle placed at the true pose receives the highest weight. This shows the design does not depend on Numba and gives a lower-level performance reference.

### 4.5 ROS 2 integration

`ros2/nuruloc_node.py` subscribes to `/scan` (LaserScan), `/odom` (Odometry) and `/map` (OccupancyGrid), and publishes `/nuruloc/pose` (PoseWithCovarianceStamped), `/nuruloc/particles` (PoseArray) and the `map -> odom` transform, mirroring `nav2_amcl`. It reads the laser geometry from the first scan and accepts `/initialpose` from RViz. Parameters: particle count, backend, beam stride, update thresholds.

### 4.6 Simulator

The simulator generates a smooth trajectory through waypoints with a unicycle model at 10 Hz, ground-truth scans by exact grid traversal (a different algorithm from the filter's ray marching, so the filter is not tested against itself), Gaussian range noise, random short readings (clutter), dropped beams, and drifting odometry with noise proportional to motion. The test map is a 24 m x 16 m lab-warehouse-office layout with shelving aisles, pillars and repeated structures that create ambiguity.

### 4.7 Tools

Python 3, NumPy, Numba (CPU and CUDA targets), Matplotlib, pytest, CUDA C++, CMake, OpenMP, ROS 2 (rclpy), Google Colab for GPU runs, Git.

---

## Chapter 5: Testing and Verification

Twenty-three automated tests (`python -m pytest`) cover:

| Area | Tests |
|---|---|
| Maps | distance transform equals brute force; ROS map export and re-import round-trip; free-space sampling |
| Ray casting | ray marching vs exact traversal (mean error, 99th percentile); range limits |
| Numerics | compiled IR of the core contains no float64 |
| CUDA kernels (simulator) | ray casts equal CPU bit-for-bit; log-likelihoods, normalised weights, ESS, estimate equal CPU within tolerance; systematic and Metropolis resampling select the right particles; motion model statistics (real GPU only) |
| Filter | tracking from a known start (NumPy and Numba backends); global localization with 8,000 particles; kidnapped-robot recovery |

The CUDA kernels are tested with Numba's CUDA simulator, which executes kernels on the CPU with the same thread and block semantics. This catches indexing, synchronisation and typing errors, but not speed or GPU-specific numerical differences, so the same tests are re-run on a real GPU with `NURULOC_REAL_GPU=1` in the notebook **[GPU]**.

Result in the development environment: **22 passed, 1 skipped** (the skipped test needs a real GPU because the simulator is too slow for the sample size it needs).

---

## Chapter 6: Results and Discussion

All CPU results were measured in a cloud container with 4 CPU threads and no GPU.

### 6.1 Ray casting accuracy

Over the test map, ray marching on the distance field differs from exact traversal by a mean of 1.85 cm, 95th percentile 2.4 cm and 99th percentile 2.5 cm, with 0.15 % of rays off by more than 10 cm (rays that graze corners). This is below half the grid resolution and well below the sensor's noise (sigma_hit = 10 cm), so it has no measurable effect on localization.

### 6.2 Localization accuracy and robustness

From `python demo.py --particles 10000` (Numba CPU backend, seed fixed):

| Metric | Result |
|---|---|
| Global localization | converged after 103 steps (10.3 s of robot time) |
| Position error after convergence | mean 1.2 cm, maximum 10 cm |
| Heading error after convergence | mean 0.07 degrees |
| Kidnapped robot (teleported at step 600) | recovered after 23 steps (2.3 s) |
| Median update time | about 64 ms |

During the first 100 steps the particles cluster on wrong but similar-looking places (the shelving aisles are nearly identical) before the robot sees a distinctive structure. This illustrates why global localization needs many particles and good recovery.

Global localization success rate over 6 trials per particle count (Numba CPU, 200 steps, recovery injection off so that only the initial particle density matters):

| Particles | Success rate | Update time |
|---|---|---|
| 2,000 | 3 of 6 (50 %) | 12 ms |
| 5,000 | 2 of 6 (33 %) | 30 ms |
| 10,000 | 5 of 6 (83 %) | 61 ms |
| 20,000 | 4 of 6 (67 %) | 182 ms |
| 50,000 to 200,000 | **[GPU]** | **[GPU]** |

With only 6 trials per count, these rates are noisy and show **no clear trend between 2,000 and 20,000 particles**: even 20,000 particles fail a third of the time. The failures are not random scatter around the robot. Because the shelving aisles look almost identical, the filter commits to the wrong aisle and, with recovery injection switched off, has no way back. Two conclusions follow. First, in a map with repeated structure, particle density alone in this range does not guarantee global localization, which is why Augmented MCL's recovery matters (with it on, the demo run above recovered). Second, the honest test of the GPU's benefit is to repeat this experiment with many more trials (30 or more) and with 50,000 to 200,000 particles, which is only practical on the GPU **[GPU]**.

### 6.3 Speed

`python benchmarks/bench.py`, 90 beams per scan, median of 3 runs, time for one full update:

| Backend | 1k | 4k | 16k | 64k |
|---|---|---|---|---|
| NumPy (vectorised) | 37.0 ms | 131.6 ms | 607.4 ms | n/a |
| Numba CPU (4 threads) | 6.9 ms | 27.3 ms | 119.7 ms | 445.7 ms |
| CUDA C++ CPU reference (OpenMP, 4 threads) | n/a | n/a | 104.8 ms | 390.2 ms |
| Numba CUDA (GPU) | **[GPU]** | | | |
| CUDA C++ (GPU) | **[GPU]** | | | |

The CPU backends process about 13 to 15 million rays per second and scale linearly with particle count, so at 10 Hz they support about 16,000 particles. The Numba backend is about 5 times faster than vectorised NumPy because it avoids temporary arrays and uses all cores.

**Expected GPU result.** A ray march costs on the order of 20 to 40 memory reads and a few hundred arithmetic operations. A mid-range GPU such as the T4 should process several hundred million to over a billion such rays per second, which would put 100,000 particles x 90 beams (9 M rays) at roughly 10 to 30 ms. This is an estimate, to be replaced by the measured numbers from the notebook.

### 6.4 Discussion

- The beam model plus tempering gives centimetre-level tracking in simulation. Real environments add map errors, moving people and glass, so 3 to 10 cm is the realistic target on hardware.
- Most of the time per update is ray casting, which confirms it as the right target for acceleration.
- Systematic resampling's host-side prefix sum transfers N floats per scan; at 256k particles that is 1 MB, a fraction of a millisecond over PCIe. Metropolis resampling avoids it entirely; comparing their cost and accuracy on the GPU is part of the **[GPU]** experiments.
- Augmented MCL's injection helps recovery but slightly disturbs tracking; capping it at 5 % of particles and computing the estimate before resampling solved this.

---

## Chapter 7: Hardware Phase **[HW]**

### 7.1 Platform

A small differential-drive robot with:

- RPLIDAR A1 (360 degrees, 12 m range, about 5.5 Hz scan rate)
- DC gear motors with quadrature encoders, motor driver, ESP32 or Arduino for motor control and odometry (micro-ROS or serial bridge)
- Onboard computer: laptop with an NVIDIA GPU, or Jetson Nano / Orin Nano
- Battery and chassis

### 7.2 Procedure

1. Build the map of a lab or corridor with `slam_toolbox`, save with `map_saver`.
2. Run NuruLoc's ROS 2 node with the saved map; visualise pose and particles in RViz.
3. Mark reference points on the floor, measured with a tape measure; drive the robot to each and record the estimated pose.
4. Repeat with `nav2_amcl` for comparison.
5. Test global localization (start without an initial pose) and kidnapping (lift and move the robot).
6. Record CPU/GPU load and update rate at several particle counts.

### 7.3 Expected outcome

A demonstration video and a table of position errors at the reference points for NuruLoc and `nav2_amcl`.

---

## Chapter 8: Conclusions and Recommendations

### 8.1 Conclusions

1. A complete Monte Carlo Localization system was implemented with three interchangeable backends (NumPy, multi-core CPU, CUDA GPU) that share one numerical core.
2. All eight GPU kernels were verified against the CPU reference in the CUDA simulator, and an independent CUDA C++ implementation was built and run on the CPU.
3. In simulation, the filter localizes from an unknown start, tracks with about 1 cm error and recovers from kidnapping in about 2 seconds.
4. The CPU backends reach about 16,000 particles at 10 Hz. Up to 20,000 particles, global localization without recovery succeeded in only 33 to 83 % of trials on a map with repeated aisles; testing larger particle counts and more trials needs the GPU.

Objectives 1 and 3 are met for CPU results; objective 2 awaits GPU measurement and objective 4 the hardware phase.

### 8.2 Recommendations and future work

- Measure GPU performance on Colab and on a Jetson.
- KLD-sampling on the GPU, to use many particles only while lost.
- Use texture memory for the distance field to exploit the GPU's 2-D cache.
- A likelihood-field mode for comparison.
- Wrap the node as a proper ROS 2 package with launch files and a Nav2 plugin.
- Extend to 3-D LiDAR (ray marching in a 3-D distance field).

---

## References

1. Amanatides, J. and Woo, A. (1987). A fast voxel traversal algorithm for ray tracing. *Eurographics*.
2. Burgard, W., Fox, D., Hennig, D. and Schmidt, T. (1996). Estimating the absolute position of a mobile robot using position probability grids. *AAAI*.
3. Dellaert, F., Fox, D., Burgard, W. and Thrun, S. (1999). Monte Carlo localization for mobile robots. *IEEE ICRA*.
4. Felzenszwalb, P. F. and Huttenlocher, D. P. (2012). Distance transforms of sampled functions. *Theory of Computing*, 8, 415-428.
5. Fox, D. (2003). Adapting the sample size in particle filters through KLD-sampling. *International Journal of Robotics Research*, 22(12).
6. Fox, D., Burgard, W., Dellaert, F. and Thrun, S. (1999). Monte Carlo localization: Efficient position estimation for mobile robots. *AAAI*.
7. Hart, J. C. (1996). Sphere tracing: A geometric method for the antialiased ray tracing of implicit surfaces. *The Visual Computer*, 12(10).
8. Macenski, S., Martin, F., White, R. and Ginés Clavero, J. (2020). The Marathon 2: A navigation system. *IEEE/RSJ IROS*.
9. Murray, L. M., Lee, A. and Jacob, P. E. (2016). Parallel resampling in the particle filter. *Journal of Computational and Graphical Statistics*, 25(3).
10. Thrun, S., Burgard, W. and Fox, D. (2005). *Probabilistic Robotics*. MIT Press.
11. Walsh, C. H. and Karaman, S. (2018). CDDT: Fast approximate 2D ray casting for accelerated localization. *IEEE ICRA*.
12. Lam, S. K., Pitrou, A. and Seibert, S. (2015). Numba: A LLVM-based Python JIT compiler. *LLVM-HPC Workshop*.

_Check every reference against the original before submission and format to the department's style._

---

## Appendix A: Repository layout

See `README.md`, "What is in here".

## Appendix B: Reproducing the results

```bash
pip install -r requirements.txt
python -m pytest -q
python demo.py --particles 10000 --gif
python benchmarks/bench.py
python benchmarks/convergence.py --particles 2000 5000 10000 20000 --trials 6
```

GPU: open `notebooks/nuruloc_colab.ipynb` in Google Colab with a T4 GPU and run all cells.

## Appendix C: Parameters

| Parameter | Value |
|---|---|
| Map resolution | 0.05 m |
| Beams used | 90 of 360 (stride 4) |
| Max range | 12 m |
| z_hit, z_short, z_max, z_rand | 0.80, 0.05, 0.05, 0.10 |
| sigma_hit, lambda_short | 0.10 m, 0.10 |
| Likelihood temperature | 6 |
| Motion alphas | 0.05, 0.02, 0.05, 0.02 |
| Resample when ESS below | 0.5 N |
| alpha_slow, alpha_fast | 0.001, 0.1 |
| Max injected fraction | 0.05 |
| Update thresholds | 0.05 m or 0.05 rad |
