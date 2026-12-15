# Final Year Project Proposal

**Title:** GPU-Accelerated Monte Carlo Localization for a LiDAR-Equipped Mobile Robot

**Student:** Nicole Gesare Onyiego (E022-01-2170/2022)
**Programme:** BSc Mechatronic Engineering, Dedan Kimathi University of Technology
**Supervisor:** _(to be assigned)_
**Date:** _(fill in)_

---

## 1. Background

An autonomous mobile robot has to know where it is before it can plan a path. Indoor robots (warehouse AGVs, hospital delivery robots, lab platforms) usually carry a 2-D LiDAR and wheel encoders and use Monte Carlo Localization (MCL), a particle filter that keeps thousands of guesses ("particles") of the robot's pose and scores each one by comparing the real LiDAR scan with the scan that guess would produce on the map. MCL is the default localizer in ROS 2 Navigation (`nav2_amcl`).

Scoring a particle means simulating one ray per laser beam through the map. With 10,000 particles and 90 beams that is 900,000 ray casts per scan, ten times a second. On an embedded CPU this forces designers to use few particles, which makes the robot fragile: it localizes slowly from an unknown start, and it may never recover if it is moved by hand or slips ("kidnapped robot problem").

Each ray is independent of every other ray, which is exactly the kind of work Graphics Processing Units (GPUs) are built for. Low-cost embedded GPUs (NVIDIA Jetson) are now common on robots, but most open-source localizers still run on the CPU.

## 2. Problem statement

CPU-based MCL cannot use enough particles to localize a robot reliably from an unknown start or after a disturbance while also keeping up with the LiDAR scan rate. A localizer is needed that scales the particle count by one to two orders of magnitude at the same update rate, and that integrates with standard robot software (ROS 2).

## 3. Objectives

**Main objective:** To design, implement and evaluate a GPU-accelerated Monte Carlo Localization system for a mobile robot with a 2-D LiDAR.

**Specific objectives:**

1. To implement the full MCL pipeline (motion model, beam sensor model, resampling, recovery from kidnapping) with interchangeable CPU and GPU backends that share one verified numerical core.
2. To design CUDA kernels for ray casting and particle weighting that reach real-time rates (at least 10 Hz) with at least 100,000 particles on a commodity GPU.
3. To evaluate accuracy, robustness (global localization and kidnapped-robot recovery) and speed against CPU baselines in a controlled simulation.
4. To integrate the localizer with ROS 2 and validate it on a physical robot fitted with an RPLIDAR A1 _(hardware phase)_.

## 4. Justification

- **Technical:** demonstrates parallel computing, probabilistic robotics, embedded systems and software engineering in one system, the core of mechatronic engineering.
- **Practical:** more robust localization lowers the cost of service and logistics robots, an industry growing in Kenya's logistics, agriculture and health sectors.
- **Open:** the work is released as open-source software usable by other students and by the ROS community.

## 5. Scope

In scope: 2-D localization on a known occupancy-grid map; planar LiDAR; differential-drive odometry; NVIDIA GPUs (desktop, Colab, Jetson); ROS 2 integration.
Out of scope: building the map (SLAM; existing `slam_toolbox` is used), 3-D LiDAR, path planning.

## 6. Methodology (summary)

1. **Literature review** of MCL, beam and likelihood-field models, ray casting accelerations (distance transforms, CDDT) and parallel resampling.
2. **Simulation-first development** in Python with Numba: a robot simulator generates ground-truth poses, noisy odometry and LiDAR scans, so accuracy can be measured exactly.
3. **GPU design** with CUDA (Numba CUDA and CUDA C++), verified kernel-by-kernel against a CPU reference using automated tests.
4. **Experiments:** speed vs particle count; global-localization success rate vs particle count; tracking error; kidnapped-robot recovery time.
5. **Hardware validation:** ROS 2 node on a small differential-drive robot with RPLIDAR A1, on a laptop GPU or Jetson; accuracy measured against floor markers.

## 7. Expected outcomes

- Open-source localizer (`nuruloc`) with CPU and GPU backends and a ROS 2 node.
- Benchmarks showing the GPU speed-up and the gain in robustness from higher particle counts.
- A demonstration on a physical robot, and a final report.

## 8. Work plan

| Phase | Weeks | Deliverable | Status |
|---|---|---|---|
| Literature review, requirements | 1 to 3 | Chapter 2, requirements list | draft in `REPORT.md` |
| Simulator and CPU filter | 3 to 6 | Working CPU MCL, tests | done |
| GPU kernels and verification | 6 to 9 | CUDA backend, kernel tests | done (simulator-verified) |
| GPU benchmarking and experiments | 9 to 11 | Results chapter | run on Colab |
| ROS 2 integration | 11 to 13 | ROS 2 node in Gazebo or on robot | node written |
| Hardware build and field tests | 13 to 18 | Robot demo, measured accuracy | to do |
| Report and presentation | 18 to 20 | Final report, poster, defence | to do |

## 9. Resources and budget

| Item | Purpose | Notes |
|---|---|---|
| RPLIDAR A1 | 2-D laser scanner | possibly available from earlier lab work |
| Differential-drive base with wheel encoders | robot platform | department robot, kit, or built from DC gear motors with encoders |
| Laptop with NVIDIA GPU, or Jetson Nano / Orin Nano | onboard GPU computing | development can use free Google Colab GPUs |
| Microcontroller (e.g. ESP32 / Arduino) + motor driver | motor control and encoder reading | |
| Battery, chassis materials, fasteners | build | |

_(Add local quotes in KES before submission.)_

## 10. Key references

1. S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*. MIT Press, 2005.
2. D. Fox et al., "Monte Carlo Localization: Efficient Position Estimation for Mobile Robots," AAAI, 1999.
3. C. Walsh, S. Karaman, "CDDT: Fast Approximate 2D Ray Casting for Accelerated Localization," ICRA, 2018.
4. L. M. Murray, A. Lee, P. E. Jacob, "Parallel Resampling in the Particle Filter," JCGS, 2016.
5. S. Macenski et al., "The Marathon 2: A Navigation System," IROS, 2020 (ROS 2 Nav2).
