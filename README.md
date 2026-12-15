# NuruLoc: GPU-accelerated LiDAR localization for mobile robots

**NuruLoc** works out where a robot is on a map, from a 2-D LiDAR scan and wheel odometry, by running a particle filter (Monte Carlo Localization) whose heavy part, millions of simulated laser rays per scan, runs as CUDA kernels on an NVIDIA GPU. *Nuru* is Swahili for "light".

![NuruLoc demo: the particle cloud finds the robot, loses it when the robot is kidnapped, and finds it again](results/demo_numba-cpu.gif)

*The robot (blue ring) starts with no idea where it is: the orange particles cover the whole map. After a few scans they collapse onto the true pose. At 60 s the robot is "kidnapped" (teleported); the filter notices, re-searches and recovers within about 2 seconds of robot time.*

| Global localization and kidnapping | Error over time |
|---|---|
| ![snapshots](results/demo_snapshots_numba-cpu.png) | ![error](results/demo_error_numba-cpu.png) |

---

## Why this project

Particle-filter localization (AMCL in ROS 2 Nav2) is how most indoor robots know where they are. Its accuracy and robustness grow with the number of particles, but every particle needs a full simulated LiDAR scan against the map, so on a CPU the particle count is capped at a few thousand to stay real-time. That cap is what makes "global localization" (starting lost) and "kidnapped robot" recovery unreliable.

Ray casting is embarrassingly parallel: each (particle, beam) pair is independent. NuruLoc moves the whole filter onto the GPU so a robot can afford 10 to 100 times more particles at the same scan rate.

## What is in here

| Part | What it does |
|---|---|
| `nuruloc/core.py` | Ray marching on a distance field + beam sensor model. Written **once** and compiled for CPU (`numba.njit`) and GPU (`numba.cuda.jit`), so both can never drift apart. Kept strictly in float32 (checked by a test) because GPUs run float64 up to 32x slower. |
| `nuruloc/backends.py` | Three interchangeable backends: `numpy` (reference), `numba-cpu` (all cores), `cuda` (8 GPU kernels: motion model, fused ray-cast + likelihood, reductions, systematic and Metropolis resampling, random-particle injection, weighted pose estimate). |
| `nuruloc/filter.py` | Augmented MCL: odometry motion model, beam model with likelihood tempering, adaptive resampling (ESS), kidnapped-robot recovery (w_slow / w_fast). |
| `nuruloc/maps.py` | Occupancy grids, exact Euclidean distance transform, ROS `map_server` YAML/PGM import and export (works with maps from `slam_toolbox`). |
| `nuruloc/sim.py` | Robot simulator: exact grid ray tracing, RPLIDAR-A1-like noisy scans, drifting wheel odometry. |
| `cpp/nuruloc_bench.cu` | The same algorithm in **CUDA C++** (shared `__host__ __device__` core, shared-memory reduction, cudaEvent timing), cross-checked against an OpenMP CPU version. Builds with `nvcc` or plain `g++`. |
| `ros2/nuruloc_node.py` | ROS 2 node with AMCL-style topics (`/scan`, `/odom`, `/map` in; pose, particle cloud and `map -> odom` TF out). |
| `benchmarks/` | `bench.py` (speed, all backends) and `convergence.py` (success rate vs particle count). |
| `tests/` | 23 pytest tests, including the CUDA kernels, which run in Numba's CUDA simulator when no GPU is present. |
| `notebooks/nuruloc_colab.ipynb` | One-click GPU run on free Google Colab: tests, benchmarks, demo, CUDA C++ build. |
| `docs/` | Senior-project write-up: proposal, full report, and a guide to presenting the project. |

## Architecture

```
 LaserScan (360 beams) ─┐                    ┌───────────── GPU (one launch each) ─────────────┐
 Odometry ──────────────┼─> ParticleFilter ─>│ k_motion     sample odometry motion model       │
 Occupancy map ─> EDT ──┘     (filter.py)    │ k_loglik     1 block per particle: ray-march    │
   (distance field,                          │              beams in parallel, beam model,     │
    uploaded once)                           │              shared-memory sum -> log weight    │
                                             │ k_max / k_exp_sum / k_scale   normalise, ESS    │
                                             │ k_gather (+inject)  resample, kidnap recovery   │
                                             │ k_estimate   weighted mean pose + spread        │
                                             └─────────────────────────────────────────────────┘
   Pose estimate + covariance  <─ only 3 to 6 numbers come back to the CPU per scan
```

Design decisions worth asking about in an interview:

1. **Ray marching on a distance field** instead of cell-by-cell traversal: each step jumps by the distance to the nearest obstacle, so a 10 m ray in open space takes a handful of steps instead of 200. Mean error against exact traversal is about 2 cm on a 5 cm grid (tested).
2. **Fused kernel**: ray casting and the sensor model run in one kernel, so the particles x beams matrix of expected ranges (23 M floats at 256k particles) is never written to GPU memory.
3. **Block per particle**: the beams of one particle share a thread block and reduce their log-likelihoods in shared memory, which keeps memory access to the particle coalesced and avoids atomics in the hot loop.
4. **float32 discipline**: one Python `0.5` literal silently promotes GPU math to float64. A test inspects the compiled IR to catch it.
5. **Two resamplers**: exact systematic resampling (needs one prefix sum, done on the host over P floats) and Metropolis resampling (Murray et al., 2016), which needs no collective operation and stays fully on the GPU.

## Results

### Accuracy (simulation, measured)

From `python demo.py --particles 10000` (numba-cpu backend, 24 m x 16 m map, RPLIDAR-A1-like noise):

| Metric | Result |
|---|---|
| Global localization (start lost) | converged after 103 steps (10.3 s of robot time) |
| Position error once converged | mean **1.2 cm**, max 10 cm |
| Heading error once converged | mean 0.07 degrees |
| Kidnapped robot recovery | **23 steps** (2.3 s) |

Simulation is kinder than reality (perfect map, no wheel slip on carpet); real-robot accuracy of 3 to 10 cm is the realistic target for the hardware phase.

### Speed (measured in a 4-thread cloud CPU container)

`python benchmarks/bench.py` (90 beams per scan, median of runs):

| Backend | 1k particles | 4k | 16k | 64k |
|---|---|---|---|---|
| NumPy (vectorised, 1 core) | 37 ms | 132 ms | 607 ms | too slow |
| Numba CPU (4 threads) | 6.9 ms | 27 ms | 120 ms | 446 ms |
| CUDA C++ CPU reference (4 threads, OpenMP) | | | 105 ms | 390 ms |
| **GPU (Numba CUDA / CUDA C++)** | *run the Colab notebook* | | | |

The multi-core CPU tops out around 13 to 15 million rays per second, so it stays above 10 Hz (a typical LiDAR scan rate) only up to about 16k particles.

> **GPU numbers are not in this table yet.** The build environment had no GPU. The CUDA kernels were verified for correctness in Numba's CUDA simulator, but their *speed* has to be measured on real hardware: open `notebooks/nuruloc_colab.ipynb` on a free Colab T4 and paste the output of `bench.py` here.

![CPU benchmark](results/benchmark_cpu.png)

### How many particles are needed? (measured, CPU, 6 trials each, recovery off)

| Particles | 2,000 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|
| Global localization success | 3 of 6 | 2 of 6 | 5 of 6 | 4 of 6 |
| Update time (Numba CPU) | 12 ms | 30 ms | 61 ms | 182 ms |

Six trials is a small sample, and in this range there is no clear trend: the near-identical shelving aisles trap the filter in the wrong aisle, and with recovery switched off it cannot escape. The GPU run in the notebook repeats this with 50k to 200k particles. See `docs/REPORT.md`, Section 6.2.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                     # 23 tests; CUDA kernels run in the simulator
python demo.py --particles 10000 --gif  # writes figures + GIF to results/
python benchmarks/bench.py              # speed of every available backend
```

### On a GPU (free Google Colab)

1. Open `notebooks/nuruloc_colab.ipynb` in Colab and choose **Runtime > Change runtime type > T4 GPU**.
2. Put `nuruloc-gpu.zip` in a Google Drive folder called `NuruLoc` (or upload it when the first cell asks), then run the cells in order.
3. Step 9 of the notebook pushes the project to a private GitHub repository using a token you create on github.com.

Or on any NVIDIA machine:

```bash
NURULOC_REAL_GPU=1 python -m pytest -q          # kernels compiled for the real GPU
python benchmarks/bench.py --particles 1000 16000 64000 256000
python demo.py --backend cuda --particles 100000 --gif
cd cpp && make gpu ARCH=sm_75 && ./nuruloc_bench 262144 90
```

If `numba.cuda` cannot find the GPU on a recent Numba, `pip install -r requirements-gpu.txt`.

### Use it in your own code

```python
from nuruloc import ParticleFilter, LidarSpec, load_ros_map

omap = load_ros_map("maps/warehouse.yaml")       # or your slam_toolbox map
pf = ParticleFilter(omap, LidarSpec(), n_particles=100_000, backend="cuda")
pf.init_global()
x, y, theta, sx, sy, _ = pf.step(odom_prev, odom_now, scan_ranges)
```

### On a ROS 2 robot

```bash
source /opt/ros/humble/setup.bash
pip install -e .
python3 ros2/nuruloc_node.py --ros-args -p particles:=50000 -p backend:=cuda
```

The node has been written but **not yet run on a robot**; that is the hardware phase described in `docs/REPORT.md`.

## Verification status

| Item | Status |
|---|---|
| Core math, maps, distance transform, simulator | tested (pytest) |
| CPU backends: tracking, global localization, kidnapping | tested (pytest) |
| CUDA kernels: correctness vs CPU | tested in Numba's CUDA simulator |
| CUDA kernels: speed and correctness on real GPU | **to run** (Colab notebook, step 3 and 4) |
| CUDA C++: CPU path | built and run with g++ / CMake |
| CUDA C++: GPU path | **to run** (Colab notebook, step 7) |
| ROS 2 node | syntax-checked only; **to run** on a robot or in Gazebo |

## Prior work and credits

All code here is original. It builds on these ideas and projects:

- S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*, MIT Press, 2005: odometry motion model (Table 5.6), beam model (Ch. 6.3), Augmented MCL (Table 8.3).
- D. Fox, W. Burgard, F. Dellaert, S. Thrun, "Monte Carlo Localization: Efficient Position Estimation for Mobile Robots", AAAI 1999.
- ROS 2 Navigation, `nav2_amcl`: parameter names (`z_hit`, `recovery_alpha_slow`, ...) and topic layout. https://github.com/ros-navigation/navigation2
- C. Walsh and S. Karaman, "CDDT: Fast Approximate 2D Ray Casting for Accelerated Localization", ICRA 2018, and the `range_libc` library from the MIT RACECAR project, which showed that ray marching on a distance transform, and on the GPU, makes particle filters much faster. https://github.com/kctess5/range_libc
- P. Felzenszwalb and D. Huttenlocher, "Distance Transforms of Sampled Functions", Theory of Computing, 2012 (exact EDT).
- J. Amanatides and A. Woo, "A Fast Voxel Traversal Algorithm for Ray Tracing", Eurographics 1987 (exact ray tracing used as ground truth).
- J. C. Hart, "Sphere Tracing", The Visual Computer, 1996 (ray marching).
- L. M. Murray, A. Lee, P. E. Jacob, "Parallel Resampling in the Particle Filter", Journal of Computational and Graphical Statistics, 2016 (Metropolis resampling).
- Numba and its CUDA target, including the xoroshiro128+ GPU random number generator.

## License

MIT, see `LICENSE`. Author: Nicole Gesare Onyiego, Mechatronic Engineering, Dedan Kimathi University of Technology.

## Project page (optional)

No website or custom domain is needed: this README is the project page. To also show it as a web page with GitHub Pages, go to the repository's Settings > Pages, choose "Deploy from a branch", branch `main`, folder `/ (root)`. The included `_config.yml` styles it. Pages on a private repository needs GitHub Pro, which is free for students with the GitHub Student Developer Pack; otherwise the repository has to be public.
