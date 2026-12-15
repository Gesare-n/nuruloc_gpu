# Presenting NuruLoc

A guide for the proposal defence, the final presentation, a CV and interviews.

## The one-minute explanation

> Robots that move around indoors find their position by comparing what their laser scanner sees with a map. The standard method keeps thousands of guesses of where the robot might be and checks each guess by simulating the laser from that spot. That is millions of simulated laser rays every tenth of a second, so on a normal processor robots are limited to a few thousand guesses, and they get lost when they start somewhere unknown or get bumped. My project moves the whole method onto a graphics card, which can simulate rays in parallel, so the robot can afford many more guesses at the same speed. I built it in Python and CUDA, tested every GPU function against a CPU version, measured accuracy and speed in a simulator, and wrote a ROS 2 node so it can run on a real robot.

## Suggested slide order (10 to 12 slides)

1. Title, name, supervisor.
2. The problem: where am I? (picture of a robot, a map and a LiDAR scan).
3. How Monte Carlo Localization works (the GIF: cloud of particles collapsing onto the robot).
4. Why it is slow on a CPU (particles x beams = millions of rays per scan).
5. Objectives.
6. Design: architecture diagram from the README; one core shared by CPU and GPU.
7. GPU kernels: fused ray cast + likelihood, block per particle.
8. Testing: 23 automated tests; CUDA simulator; ray casting error about 2 cm.
9. Results: accuracy table and kidnapping recovery (snapshot figure, error plot).
10. Results: speed table and chart; GPU numbers from Colab.
11. Hardware phase plan (robot, RPLIDAR A1, Jetson or laptop GPU).
12. Conclusions and future work.

## CV / LinkedIn bullets

Fill in the bracketed numbers after running the Colab notebook.

- Built NuruLoc, a GPU-accelerated Monte Carlo Localization system for LiDAR mobile robots in Python/Numba and CUDA C++; [X] times faster than a multi-core CPU, running [N] particles at 10 Hz on an NVIDIA T4.
- Designed 8 CUDA kernels covering motion sampling, fused ray marching and sensor likelihood with shared-memory reduction, and parallel (Metropolis) resampling; verified against a CPU reference with automated tests in the CUDA simulator.
- Achieved 1.2 cm mean tracking error and 2.3 s kidnapped-robot recovery in simulation; integrated with ROS 2 (AMCL-compatible topics and map format).

## Questions a supervisor or panel may ask

**Why a particle filter and not a Kalman filter?**
A Kalman filter keeps one Gaussian guess. It cannot represent "I am in aisle 2 or aisle 3", so it cannot localize from an unknown start or recover from kidnapping. A particle filter can.

**Why the beam model and not the likelihood field that AMCL uses by default?**
The likelihood field is cheaper because it skips ray casting, but it ignores walls between the robot and the beam endpoint. AMCL defaults to it mainly for speed. With ray casting on the GPU, the more physically faithful beam model becomes affordable.

**How do you know the GPU code is correct if you had no GPU?**
Numba's CUDA simulator runs the kernels on the CPU with the same threads, blocks and shared memory, and the tests compare every kernel's output with the CPU implementation. Ray casts match exactly. The same tests then run on a real GPU in the notebook.

**What is ray marching and why is it accurate enough?**
Each step jumps forward by the distance to the nearest obstacle, read from a precomputed distance map, so the ray never jumps through a wall. The measured error against exact cell-by-cell tracing is about 2 cm on a 5 cm grid, much smaller than the LiDAR noise.

**Why is resampling hard on a GPU?**
Standard resampling needs a running total of all weights, which forces threads to wait for each other. I implemented both the standard method (running total over a small array) and Metropolis resampling, which needs no running total.

**What is "tempering" and why did you need it?**
The beams are treated as independent, but they are not. Multiplying 90 likelihoods makes the filter overconfident: one particle takes all the weight. Dividing the log-likelihood by a constant softens that. AMCL has similar tricks.

**Why didn't more particles always help in your success-rate experiment?**
With 6 trials per setting the sample is small, and the map has near-identical aisles. Without recovery, the filter can commit to the wrong aisle whatever the count in that range. It shows why recovery (Augmented MCL) matters, and the GPU makes it practical to test far larger counts with many more trials.

**How is this different from existing work?**
`nav2_amcl` runs on the CPU. `range_libc` (MIT RACECAR) accelerates ray casting on the GPU but keeps the rest of the filter on the CPU. NuruLoc runs the full filter, including resampling and recovery, on the GPU, with one shared core for CPU and GPU and automated GPU tests.

**What would you do with more time?**
Measure on a Jetson, adaptive particle count (KLD-sampling) on the GPU, texture memory for the distance map, a Nav2 plugin, and 3-D LiDAR.

## Is a website or custom domain needed?

No. A supervisor or recruiter expects a GitHub repository with a good README, which this already has. If a project page is wanted, GitHub Pages can show the README for free at `https://<username>.github.io/nuruloc_gpu/` (Settings > Pages > Deploy from branch > main, root). On a free account this needs the repository to be public, or GitHub Pro, which is free for students through the GitHub Student Developer Pack.
