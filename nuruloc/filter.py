"""Augmented Monte Carlo Localization (particle filter) on any backend."""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .backends import get_backend
from .maps import OccupancyMap
from .sensor import BeamModel, LidarSpec


@dataclass
class MCLParams:
    alphas: tuple = (0.05, 0.02, 0.05, 0.02)  # odometry noise a1..a4 (Thrun Table 5.6)
    beam_stride: int = 4            # use every 4th beam (90 of 360), like AMCL max_beams
    model: BeamModel = field(default_factory=BeamModel)
    temperature: float = 6.0        # likelihood tempering: weights ~ p(z|x)^(1/T)
    resample_ess_frac: float = 0.5  # resample when ESS < frac * N
    resample_method: str = "systematic"  # or "metropolis" (no prefix sum, GPU friendly)
    augment: bool = True            # random-particle injection for kidnapping recovery
    alpha_slow: float = 0.001       # nav2_amcl recovery_alpha_slow
    alpha_fast: float = 0.1         # nav2_amcl recovery_alpha_fast
    max_inject: float = 0.05        # cap on the random-particle fraction per resample
    update_min_d: float = 0.05      # metres moved before a sensor update
    update_min_a: float = 0.05      # radians turned before a sensor update
    max_iters: int = 256            # ray-marching step cap


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class ParticleFilter:
    def __init__(self, omap: OccupancyMap, lidar: LidarSpec, n_particles=10000,
                 backend="auto", params: MCLParams = None, seed=0):
        self.omap = omap
        self.lidar = lidar
        self.params = params or MCLParams()
        self.rng = np.random.default_rng(seed)
        self.backend = get_backend(backend, omap, n_particles, seed=seed,
                                   max_iters=self.params.max_iters)
        self.beam_idx = np.arange(0, lidar.n_beams, self.params.beam_stride)
        self.beam_angles = lidar.angles[self.beam_idx]
        self.log_w_slow = None
        self.log_w_fast = None
        self._moved_d = 0.0
        self._moved_a = 0.0
        self._first_update = True
        self.last_ess = float(n_particles)
        self.last_inject = 0.0
        self._est = None
        self.timings = {"predict": [], "update": [], "resample": []}

    @property
    def n_particles(self):
        return self.backend.n

    # -- initialisation ----------------------------------------------------
    def init_global(self):
        """Global localization: particles spread over all free space."""
        self.backend.set_particles(self.omap.sample_free(self.backend.n, self.rng))
        self._first_update = True
        self._est = None

    def init_pose(self, pose, std=(0.3, 0.3, 0.2)):
        n = self.backend.n
        p = np.column_stack([self.rng.normal(pose[i], std[i], n) for i in range(3)])
        p[:, 2] = _wrap(p[:, 2])
        self.backend.set_particles(p.astype(np.float32))
        self._first_update = True
        self._est = None

    # -- filter steps ------------------------------------------------------
    def predict(self, odom_prev, odom_cur):
        dx, dy = odom_cur[0] - odom_prev[0], odom_cur[1] - odom_prev[1]
        trans = math.hypot(dx, dy)
        rot1 = 0.0 if trans < 0.01 else _wrap(math.atan2(dy, dx) - odom_prev[2])
        rot2 = _wrap(odom_cur[2] - odom_prev[2] - rot1)
        t0 = time.perf_counter()
        self.backend.predict(rot1, trans, rot2, self.params.alphas)
        self.backend.synchronize()
        self.timings["predict"].append(time.perf_counter() - t0)
        self._moved_d += trans
        self._moved_a += abs(_wrap(odom_cur[2] - odom_prev[2]))
        if self._est is not None:  # dead-reckon the cached estimate between updates
            x, y, th = self._est[:3]
            h = th + rot1
            self._est = (x + trans * math.cos(h), y + trans * math.sin(h),
                         _wrap(th + rot1 + rot2)) + tuple(self._est[3:])

    def update(self, ranges):
        p = self.params
        obs = np.asarray(ranges, dtype=np.float32)[self.beam_idx]
        t0 = time.perf_counter()
        log_mean, ess = self.backend.update(obs, self.beam_angles, self.lidar, p.model,
                                            1.0 / p.temperature)
        self.timings["update"].append(time.perf_counter() - t0)
        self.last_ess = ess
        inject = 0.0
        if p.augment:
            if self.log_w_slow is None:
                self.log_w_slow = self.log_w_fast = log_mean
            else:
                self.log_w_slow = np.logaddexp(math.log1p(-p.alpha_slow) + self.log_w_slow,
                                               math.log(p.alpha_slow) + log_mean)
                self.log_w_fast = np.logaddexp(math.log1p(-p.alpha_fast) + self.log_w_fast,
                                               math.log(p.alpha_fast) + log_mean)
            inject = max(0.0, 1.0 - math.exp(min(0.0, self.log_w_fast - self.log_w_slow)))
            inject = min(inject, p.max_inject)
        self.last_inject = inject
        # Estimate from the freshly weighted cloud, *before* resampling resets
        # the weights (otherwise injected random particles would drag the mean).
        self._est = self.backend.estimate()
        if ess < p.resample_ess_frac * self.backend.n or inject > 0.0:
            t0 = time.perf_counter()
            self.backend.resample(p.resample_method, inject)
            self.backend.synchronize()
            self.timings["resample"].append(time.perf_counter() - t0)
        self._moved_d = self._moved_a = 0.0
        self._first_update = False
        return inject

    def step(self, odom_prev, odom_cur, ranges):
        """Predict with odometry; update only after enough motion (like AMCL)."""
        self.predict(odom_prev, odom_cur)
        if (self._first_update or self._moved_d >= self.params.update_min_d
                or self._moved_a >= self.params.update_min_a):
            self.update(ranges)
        return self.estimate()

    def estimate(self):
        """(x, y, theta, std_x, std_y, heading_concentration).

        Taken at the last sensor update and carried forward with odometry
        in between, as AMCL does.
        """
        if self._est is None:
            self._est = self.backend.estimate()
        return self._est

    def particles(self):
        return self.backend.get_particles()
