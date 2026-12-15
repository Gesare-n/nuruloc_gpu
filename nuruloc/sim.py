"""A small 2-D robot simulator: ground-truth LiDAR, trajectories, odometry."""
import math

import numpy as np
from numba import njit, prange

from .maps import OCCUPIED


@njit(cache=True)
def raycast_exact(grid, res, ox, oy, x, y, ang, max_range):
    """Exact grid traversal (Amanatides & Woo, 1987). Ground truth for tests
    and for the simulated sensor; much slower than ray marching in open space."""
    h, w = grid.shape
    dx, dy = math.cos(ang), math.sin(ang)
    ix = int(math.floor((x - ox) / res))
    iy = int(math.floor((y - oy) / res))
    if ix < 0 or iy < 0 or ix >= w or iy >= h:
        return max_range
    if grid[iy, ix] == OCCUPIED:
        return 0.0
    inf = 1e30
    if dx > 0:
        step_x, t_max_x, t_dx = 1, (ox + (ix + 1) * res - x) / dx, res / dx
    elif dx < 0:
        step_x, t_max_x, t_dx = -1, (ox + ix * res - x) / dx, -res / dx
    else:
        step_x, t_max_x, t_dx = 0, inf, inf
    if dy > 0:
        step_y, t_max_y, t_dy = 1, (oy + (iy + 1) * res - y) / dy, res / dy
    elif dy < 0:
        step_y, t_max_y, t_dy = -1, (oy + iy * res - y) / dy, -res / dy
    else:
        step_y, t_max_y, t_dy = 0, inf, inf
    while True:
        if t_max_x < t_max_y:
            t = t_max_x
            t_max_x += t_dx
            ix += step_x
        else:
            t = t_max_y
            t_max_y += t_dy
            iy += step_y
        if t >= max_range:
            return max_range
        if ix < 0 or iy < 0 or ix >= w or iy >= h:
            return max_range
        if grid[iy, ix] == OCCUPIED:
            return t


@njit(parallel=True, cache=True)
def _scan_exact(grid, res, ox, oy, x, y, th, angles, max_range):
    out = np.empty(angles.shape[0], dtype=np.float64)
    for i in prange(angles.shape[0]):
        out[i] = raycast_exact(grid, res, ox, oy, x, y, th + angles[i], max_range)
    return out


def scan_exact(omap, pose, angles, max_range):
    return _scan_exact(omap.grid, omap.resolution, omap.origin[0], omap.origin[1],
                       float(pose[0]), float(pose[1]), float(pose[2]),
                       np.asarray(angles, dtype=np.float64), float(max_range))


def simulate_scan(omap, pose, spec, rng):
    """A realistic noisy scan: Gaussian noise, dropouts and clutter."""
    r = scan_exact(omap, pose, spec.angles, spec.max_range)
    noisy = r + rng.normal(0.0, spec.noise_std, r.shape)
    clutter = rng.random(r.shape) < spec.clutter_prob
    noisy[clutter] = rng.uniform(spec.min_range, np.maximum(r[clutter], spec.min_range + 1e-3))
    noisy = np.clip(noisy, spec.min_range, spec.max_range)
    noisy[r >= spec.max_range] = spec.max_range
    noisy[rng.random(r.shape) < spec.dropout_prob] = spec.max_range
    return noisy.astype(np.float32)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def make_trajectory(waypoints, v=0.6, w_max=1.5, dt=0.1, start_heading=None, tol=0.15):
    """Unicycle robot driving through waypoints; returns (T, 3) true poses."""
    wp = np.asarray(waypoints, dtype=np.float64)
    x, y = wp[0]
    th = math.atan2(wp[1, 1] - y, wp[1, 0] - x) if start_heading is None else start_heading
    poses = [(x, y, th)]
    for gx, gy in wp[1:]:
        for _ in range(100000):
            dx, dy = gx - x, gy - y
            if math.hypot(dx, dy) < tol:
                break
            err = wrap(math.atan2(dy, dx) - th)
            w = float(np.clip(3.0 * err, -w_max, w_max))
            vel = v * max(0.0, math.cos(err)) ** 2
            x += vel * math.cos(th) * dt
            y += vel * math.sin(th) * dt
            th = wrap(th + w * dt)
            poses.append((x, y, th))
    return np.array(poses)


def noisy_odometry(poses, rng, trans_noise=0.03, rot_noise=0.02, rot_per_trans=0.02):
    """Integrate noisy body-frame increments, like wheel odometry does.

    The returned odometry drifts away from the truth over time; the filter
    only ever sees *differences* between consecutive odometry poses.
    """
    odom = np.zeros_like(poses)
    odom[0] = (0.0, 0.0, 0.0)  # odometry frame is not the map frame
    for k in range(1, len(poses)):
        p0, p1 = poses[k - 1], poses[k]
        c, s = math.cos(p0[2]), math.sin(p0[2])
        dxw, dyw = p1[0] - p0[0], p1[1] - p0[1]
        bx, by = c * dxw + s * dyw, -s * dxw + c * dyw
        dth = wrap(p1[2] - p0[2])
        d = math.hypot(bx, by)
        bx += rng.normal(0, trans_noise * d + 1e-4)
        by += rng.normal(0, trans_noise * d + 1e-4)
        dth += rng.normal(0, rot_noise * abs(dth) + rot_per_trans * d + 1e-4)
        o = odom[k - 1]
        co, so = math.cos(o[2]), math.sin(o[2])
        odom[k] = (o[0] + co * bx - so * by, o[1] + so * bx + co * by, wrap(o[2] + dth))
    return odom
